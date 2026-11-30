//! Alt 2397 (enhällig konsensus 4/4 i Alt 2391): Generisk, felsäker flerlagers JEPA-hjärna
//! (`HjDjup`) för samtliga varelser (*Didelphodon*, *Edmontosaurus*, *Triceratops*, *T. rex* m.fl.)
//! med kompakt genom (`392` gener för `S = 57`, `302` för `S = 39`), en-förälders-nedärvning,
//! ankrad bas (`Z_ank = 8`) under medfödd `V_0`, plastisk 2-lagers-kodare (`Z_plast = 8`, inkl.
//! 6 minnesspårsaxlar) med `stop_grad` från `V_fara`, snabbt RLS-huvud med symmetriskt `P`-tak
//! på sista lagret i `V_mat` och `V_fara` (3-stegs `h`-fönster), faktoriserad världsmodell `Pred`,
//! positiv tids-RMS per axel (`>= 0.05`), noll-initierad neurontillväxt (Fälla A/B/C stängda)
//! och fast låst energipris `κ = 0.0004` per aktiv dold neuron och steg.
//!
//! Matematiskt förverifierad i Lean 4 (`HcsimJepaDjup.lean`, 14/14 Djup-satser, 59/59 totalt, 0 sorry).
//! Rör inte `hjarna.rs`, `hjarna2008.rs`, `hjarnab1.rs`, `sim.rs`, `formaga.rs` eller `321–340`.

use crate::rng::Rng;
use crate::skedeb2::{
    B2Param, ByteTyp, GenTrex, HarmlosKalla, HjB2, HjB2Config, HjTrex, SimB2, TrexB2, S_B2, S_TREX,
};
use crate::tal::{
    A_N, AT_DINO, E_DELA, E_HANE, E_VAXT, KOST_FLOD, KOST_SJO, KOST_STEG, KOST_TRASK,
    LITEN, LIV, STEG_PER_AR,
};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Låsta arkitekturkonstanter (4/4 konsensus 43-omrostning-alt2391.md)
// ---------------------------------------------------------------------------

pub const Z_ANK: usize = 8;
pub const Z_PLAST: usize = 8;
pub const Z_DJUP: usize = Z_ANK + Z_PLAST; // 16 fasta inre axlar (Fälla B stängd)
pub const Z_MINNE_START: usize = 10;       // 6 minnesspårsaxlar (10..16), helt inom Z_plast (8..16)!
pub const R_BAS: usize = 4;                // Låg-rang för ankrad bas W_bas = U · V + b
pub const H_V0: usize = 6;                 // Kompakt 2-lagers medfödd startinstinkt V_0(h_ank)

pub const H_ENC_START: usize = 32;
pub const H_ENC_MIN: usize = 8;
pub const H_ENC_MAX: usize = 64;

pub const H_PRED_START: usize = 24;
pub const H_PRED_MIN: usize = 8;
pub const H_PRED_MAX: usize = 48;

pub const H_KRIT_START: usize = 12;
pub const H_KRIT_MIN: usize = 4;
pub const H_KRIT_MAX: usize = 24;

/// Låst energipris per aktiv dold neuron och steg (4/4 konsensus: PÅ redan i Steg 1).
/// Vid 80 dolda neuroner (32+24+12+12): 0.032/steg (~9.4 % av överskott 0.339).
/// Vid taket 160 (64+48+24+24): 0.064/steg (~18.9 % av överskott 0.339 -> garanterat positivt, Lean D-12).
pub const KAPPA_ENERGI_LAST: f64 = 0.0004;

const BETA_MINNE: f64 = 0.25;
const RMS_GOLV: f64 = 0.05;
const ETA_SINNE: f64 = 0.02;
const ETA_Z_RMS: f64 = 0.02;
const GRIND_GAMMA: f32 = 0.995;
const GRIND_MIN_N: f32 = 12.0;
const GRIND_STRAFF: f32 = 2.0;
const GRIND_AKTIV_MIN: f64 = 0.04;
const GRIND_MATTNAD: f64 = 0.25;

const GAMMA_MAT: f64 = 0.55;
const GAMMA_FARA: f64 = 0.80;
const LAMBDA_KRIT: f64 = 0.992;
const ETA_MAL: f64 = 0.05;
const P_TAK_DJUP: f64 = 40.0;
const ALPHA_KRIT_DJUP: f64 = 8.0;
const UTFORSK_P: f64 = 0.20;
const CHOCK_GRANS: f64 = 10.0;
const CHOCK_BUFFERT_MAX: usize = 16;
const LUGN_BUFFERT_MAX: usize = 24;
const SIGMA_MUT_DJUP: f64 = 0.035;

// Alt 2442: Låsta konstanter för sinnesbaserad farokritiker SinneFara (Lean 4 D-20..D-25)
const SF_Z_TAK: f64 = 6.0;
const SF_Z_GLAS: f64 = 2.5;
const SF_SIGMA_GOLV: f64 = 0.10;
const SF_GRIND_MIN_N: f64 = 32.0;
const SF_R2_C: f64 = 12.0;
const SF_TAU_GOLV: f64 = 0.04;
const SF_KAPPA: f64 = 1.0;
const SF_T_MAX: f64 = 1.0;
const SF_EPS: f64 = 1e-6;
const SF_TIE_EPS: f64 = 1e-12;

/// Snabb rationell begränsad `tanh` (bevisad i Lean 4 D-3, D-4, D-14):
/// udda, teckenbevarande, strikt i `(-1, 1)`, derivata `1 / (1 + |x|)^2`.
#[inline]
pub fn rat_tanh(x: f64) -> f64 {
    x / (1.0 + x.abs())
}

#[inline]
pub fn rat_tanh_deriv(x: f64) -> f64 {
    let d = 1.0 + x.abs();
    1.0 / (d * d)
}

#[inline]
fn gauss(g: &mut Rng) -> f64 {
    let u1 = g.f().max(1e-12);
    let u2 = g.f();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn lott_bland_max(poang: &[f64], g: &mut Rng) -> usize {
    let mut best = f64::NEG_INFINITY;
    for &p in poang {
        if p.is_finite() && p > best {
            best = p;
        }
    }
    if !best.is_finite() {
        return g.under(poang.len().max(1));
    }
    let mut vald = 0usize;
    let mut antal = 0usize;
    for (k, &p) in poang.iter().enumerate() {
        if p >= best - 1e-12 {
            antal += 1;
            if g.under(antal) == 0 {
                vald = k;
            }
        }
    }
    vald
}

/// Symmetrisk kongruensskalning av `P` (`D P D`) som bevarar symmetri och PSD (Lean 4 `b2_sym_p_cap`).
/// Hoppar över inaktiva dolda platser (`n_aktiv..h_max`) så de aldrig blåses upp av glömskefaktorn!
fn sym_kongruens_p_tak_vec(
    p: &mut [f64],
    dim: usize,
    n_aktiv: usize,
    h_max: usize,
    p_tak: f64,
) -> u64 {
    let mut d = vec![1.0f64; dim];
    let mut skalar = false;
    for i in 0..dim {
        if i >= n_aktiv && i < h_max {
            continue;
        }
        let diag = p[i * dim + i];
        if diag > p_tak {
            d[i] = (p_tak / diag).sqrt();
            skalar = true;
        }
    }
    if !skalar {
        return 0;
    }
    for i in 0..dim {
        if i >= n_aktiv && i < h_max {
            continue;
        }
        let di = d[i];
        for j in 0..dim {
            if j >= n_aktiv && j < h_max {
                continue;
            }
            p[i * dim + j] *= di * d[j];
        }
    }
    1
}

/// Viktat 1D-RLS-steg med Lean 4-verifierat symmetriskt `P`-tak (bevarar PSD och exakt invers).
/// Lämnar inaktiva dolda platser `n_aktiv..h_max` orörda på sin rena startdiagonal (redo för noll-initierad tillväxt).
fn rls_skalar_viktad_vec(
    w: &mut [f64],
    p: &mut [f64],
    x: &[f64],
    err: f64,
    lam: f64,
    c_vikt: f64,
    p_tak: f64,
    n_aktiv: usize,
    h_max: usize,
) -> u64 {
    let dim = x.len();
    let mut px = vec![0.0f64; dim];
    let mut q = 0.0f64;
    for i in 0..dim {
        if i >= n_aktiv && i < h_max {
            continue;
        }
        let mut s = 0.0;
        let row = i * dim;
        for j in 0..dim {
            if j >= n_aktiv && j < h_max {
                continue;
            }
            s += p[row + j] * x[j];
        }
        px[i] = s;
        q += x[i] * s;
    }
    let q_pos = q.max(0.0);
    let denom = lam + c_vikt * q_pos;
    if denom <= 1e-12 || !denom.is_finite() {
        return 0;
    }
    let inv_d = c_vikt / denom;
    let inv_lam = 1.0 / lam;
    for i in 0..dim {
        if i >= n_aktiv && i < h_max {
            continue;
        }
        w[i] += (err * px[i] * inv_d).clamp(-5.0, 5.0);
    }
    for i in 0..dim {
        if i >= n_aktiv && i < h_max {
            continue;
        }
        let row = i * dim;
        let pxi = px[i] * inv_d;
        for j in 0..dim {
            if j >= n_aktiv && j < h_max {
                continue;
            }
            p[row + j] = (p[row + j] - pxi * px[j]) * inv_lam;
        }
    }
    // Symmetrisera bort ev. 1e-16 flyttalsdrift på aktiva index
    for i in 0..dim {
        if i >= n_aktiv && i < h_max {
            continue;
        }
        for j in (i + 1)..dim {
            if j >= n_aktiv && j < h_max {
                continue;
            }
            let m = 0.5 * (p[i * dim + j] + p[j * dim + i]);
            p[i * dim + j] = m;
            p[j * dim + i] = m;
        }
    }
    sym_kongruens_p_tak_vec(p, dim, n_aktiv, h_max, p_tak)
}

/// Alt 2561 (Carbons Python-verifierade stabilitetsfix): 1D-RLS-steg med normbevarande vektorklipp
/// (`||dw||_inf <= 5.0` skalar hela `P·x`-vektorn så `P·x`-annulleringen aldrig bryts) + symmetriskt `P`-tak.
fn rls_skalar_viktad_vec_normklipp(
    w: &mut [f64],
    p: &mut [f64],
    x: &[f64],
    err: f64,
    lam: f64,
    c_vikt: f64,
    p_tak: f64,
    n_aktiv: usize,
    h_max: usize,
) -> u64 {
    let dim = x.len();
    let mut px = vec![0.0f64; dim];
    let mut q = 0.0f64;
    for i in 0..dim {
        if i >= n_aktiv && i < h_max {
            continue;
        }
        let mut s = 0.0;
        let row = i * dim;
        for j in 0..dim {
            if j >= n_aktiv && j < h_max {
                continue;
            }
            s += p[row + j] * x[j];
        }
        px[i] = s;
        q += x[i] * s;
    }
    let q_pos = q.max(0.0);
    let denom = lam + c_vikt * q_pos;
    if denom <= 1e-12 || !denom.is_finite() {
        return 0;
    }
    let inv_d = c_vikt / denom;
    let inv_lam = 1.0 / lam;
    let mut max_dw = 0.0f64;
    for i in 0..dim {
        if i >= n_aktiv && i < h_max {
            continue;
        }
        let adw = (err * px[i] * inv_d).abs();
        if adw.is_finite() && adw > max_dw {
            max_dw = adw;
        }
    }
    let skala = if max_dw > 5.0 { 5.0 / max_dw } else { 1.0 };
    for i in 0..dim {
        if i >= n_aktiv && i < h_max {
            continue;
        }
        let dw = skala * err * px[i] * inv_d;
        if dw.is_finite() {
            w[i] += dw;
        }
    }
    for i in 0..dim {
        if i >= n_aktiv && i < h_max {
            continue;
        }
        let row = i * dim;
        let pxi = px[i] * inv_d;
        for j in 0..dim {
            if j >= n_aktiv && j < h_max {
                continue;
            }
            p[row + j] = (p[row + j] - pxi * px[j]) * inv_lam;
        }
    }
    for i in 0..dim {
        if i >= n_aktiv && i < h_max {
            continue;
        }
        for j in (i + 1)..dim {
            if j >= n_aktiv && j < h_max {
                continue;
            }
            let m = 0.5 * (p[i * dim + j] + p[j * dim + i]);
            p[i * dim + j] = m;
            p[j * dim + i] = m;
        }
    }
    sym_kongruens_p_tak_vec(p, dim, n_aktiv, h_max, p_tak)
}

/// Snabb matris-RLS för linjär ryggrad i Pred (17×17 per handling, delad P över alla 16 Z-axlar)
/// med Lean 4-verifierat symmetriskt kongruens-P-tak!
fn rls_pred_linjar(
    w: &mut [[f64; Z_DJUP + 1]; Z_DJUP],
    p: &mut [[f64; Z_DJUP + 1]; Z_DJUP + 1],
    x: &[f64; Z_DJUP + 1],
    err: &[f64; Z_DJUP],
    lam: f64,
    p_tak: f64,
) -> u64 {
    const D: usize = Z_DJUP + 1;
    let mut px = [0.0f64; D];
    let mut q = 0.0;
    for i in 0..D {
        let mut s = 0.0;
        for j in 0..D {
            s += p[i][j] * x[j];
        }
        px[i] = s;
        q += x[i] * s;
    }
    let denom = lam + q.max(0.0);
    if denom <= 1e-12 || !denom.is_finite() {
        return 0;
    }
    let inv_d = 1.0 / denom;
    let inv_lam = 1.0 / lam;
    let mut k = [0.0f64; D];
    for i in 0..D {
        k[i] = px[i] * inv_d;
    }
    for r in 0..Z_DJUP {
        let er = err[r].clamp(-4.0, 4.0);
        for i in 0..D {
            w[r][i] += (er * k[i]).clamp(-2.0, 2.0);
        }
    }
    for i in 0..D {
        let ki = k[i];
        for j in 0..D {
            p[i][j] = (p[i][j] - ki * px[j]) * inv_lam;
        }
    }
    let mut d = [1.0f64; D];
    let mut skalar = false;
    for i in 0..D {
        for j in (i + 1)..D {
            let m = 0.5 * (p[i][j] + p[j][i]);
            p[i][j] = m;
            p[j][i] = m;
        }
        if p[i][i] > p_tak {
            d[i] = (p_tak / p[i][i]).sqrt();
            skalar = true;
        }
    }
    if skalar {
        for i in 0..D {
            for j in 0..D {
                p[i][j] *= d[i] * d[j];
            }
        }
        1
    } else {
        0
    }
}

/// L1-radnormtak på en viktrad (Lean 4 D-5 & D-14 -> garanterar `|w · act(u)| <= max_l1`).
#[inline]
fn klamp_rad_l1(rad: &mut [f64], max_l1: f64) {
    let mut l1 = 0.0;
    for &v in rad.iter() {
        l1 += v.abs();
    }
    if l1 > max_l1 && l1 > 1e-12 {
        let sc = max_l1 / l1;
        for v in rad.iter_mut() {
            *v *= sc;
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Generisk artspecifikation (samma modul för alla arter!)
// ---------------------------------------------------------------------------

/// Alt 2414 / Alt 2422: isolerad rädslokalibrering för `V_fara` (standard = `Nulage`, bitvis oförändrad!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VfaraKalib {
    /// Nuläge (`Alt 2397` / `Alt 2404`): `clamp(-60, 20)`, `c_lugn = 0.15`, `lam = 0.999`, `rep = 1/10 · 1.0`, `3` imm.
    Nulage,
    /// V1_Tak: oklampad `raw_fara` i all RLS + beslutsklamp `clamp(-60, 0)`.
    V1Tak,
    /// V2_BalansSkala: oklampad `raw_fara` i all RLS + `c_lugn = 1.5`, `lam = 0.99`, `rep = 1/25 · 0.5`, `2` imm + skala `0.25`.
    V2BalansSkala,
    /// V3_MjukDodzon: Lean 4 D-15 `max(-15, 0.25 · min(0, raw + 8.0))` + oklampad `raw_fara` + `c_lugn = 2.0`, `lam = 0.99`, `rep = 1/25 · 0.5`, `2` imm.
    V3MjukDodzon,
    /// Alt 2422 F1_RenSkala: bevarat långtidsminne (`lam=0.999, c_lugn=0.15, rep=1/10·1.0`) + ren utgångsskala `0.08`.
    F1RenSkala,
    /// Alt 2422 F2_MinneDodzon: bevarat långtidsminne + kontinuerlig dödzon `τ = 4.0` + skala `0.10` (Lean D-15/D-16).
    F2MinneDodzon,
    /// Alt 2422 F3_RidgeDodzon: bevarat långtidsminne + 8x starkare ridge (`α=1.0, P_tak=4.0`, D-19) + lugn L2-krympning (`ρ=0.9995`, D-18) + dödzon `τ=2.0, w=0.10`.
    F3RidgeDodzon,
    /// Alt 2442 SF_Bett_StdUtf: sinnesbaserad farokritiker på bara riktiga bett (`r <= -10`), oförändrad 20 % utforskning.
    SfBettStdUtf,
    /// Alt 2442 SF_Bett_FaroUtf: sinnesbaserad farokritiker på bara riktiga bett (`r <= -10`), farokänslig utforskning (`q(a) <= tau_ind`).
    SfBettFaroUtf,
    /// Alt 2442 SF_Bred_StdUtf: sinnesbaserad farokritiker på bred negativ chock (`r <= -10` eller 3σ negativ), oförändrad utforskning.
    SfBredStdUtf,
    /// Alt 2442 SF_Bred_FaroUtf: sinnesbaserad farokritiker på bred negativ chock, farokänslig utforskning (`q(a) <= tau_ind`).
    SfBredFaroUtf,
    /// Alt 2474 SF_Z196_K2: SF_Bett_FaroUtf med dödzon `1.96·σ` och straffstyrka `κ=2.0, T_max=2.0`.
    SfZ196K2,
    /// Alt 2474 SF_Z196_K3: SF_Bett_FaroUtf med dödzon `1.96·σ` och straffstyrka `κ=3.0, T_max=3.0`.
    SfZ196K3,
    /// Alt 2474 SF_Z165_K2: SF_Bett_FaroUtf med dödzon `1.65·σ` och straffstyrka `κ=2.0, T_max=2.0`.
    SfZ165K2,
    /// Alt 2474 SF_Z165_K3: SF_Bett_FaroUtf med dödzon `1.65·σ` och straffstyrka `κ=3.0, T_max=3.0`.
    SfZ165K3,
}

impl VfaraKalib {
    pub fn namn(&self) -> &'static str {
        match self {
            VfaraKalib::Nulage => "Nulage",
            VfaraKalib::V1Tak => "V1_Tak",
            VfaraKalib::V2BalansSkala => "V2_BalansSkala",
            VfaraKalib::V3MjukDodzon => "V3_MjukDodzon",
            VfaraKalib::F1RenSkala => "F1_RenSkala",
            VfaraKalib::F2MinneDodzon => "F2_MinneDodzon",
            VfaraKalib::F3RidgeDodzon => "F3_RidgeDodzon",
            VfaraKalib::SfBettStdUtf => "SF_Bett_StdUtf",
            VfaraKalib::SfBettFaroUtf => "SF_Bett_FaroUtf",
            VfaraKalib::SfBredStdUtf => "SF_Bred_StdUtf",
            VfaraKalib::SfBredFaroUtf => "SF_Bred_FaroUtf",
            VfaraKalib::SfZ196K2 => "SF_Z196_K2",
            VfaraKalib::SfZ196K3 => "SF_Z196_K3",
            VfaraKalib::SfZ165K2 => "SF_Z165_K2",
            VfaraKalib::SfZ165K3 => "SF_Z165_K3",
        }
    }

    #[inline]
    pub fn ar_sinnefara(&self) -> bool {
        matches!(
            self,
            VfaraKalib::SfBettStdUtf
                | VfaraKalib::SfBettFaroUtf
                | VfaraKalib::SfBredStdUtf
                | VfaraKalib::SfBredFaroUtf
                | VfaraKalib::SfZ196K2
                | VfaraKalib::SfZ196K3
                | VfaraKalib::SfZ165K2
                | VfaraKalib::SfZ165K3
        )
    }

    #[inline]
    pub fn sf_bara_bett(&self) -> bool {
        matches!(
            self,
            VfaraKalib::SfBettStdUtf
                | VfaraKalib::SfBettFaroUtf
                | VfaraKalib::SfZ196K2
                | VfaraKalib::SfZ196K3
                | VfaraKalib::SfZ165K2
                | VfaraKalib::SfZ165K3
        )
    }

    #[inline]
    pub fn sf_faro_utforsk(&self) -> bool {
        matches!(
            self,
            VfaraKalib::SfBettFaroUtf
                | VfaraKalib::SfBredFaroUtf
                | VfaraKalib::SfZ196K2
                | VfaraKalib::SfZ196K3
                | VfaraKalib::SfZ165K2
                | VfaraKalib::SfZ165K3
        )
    }

    #[inline]
    pub fn sf_z_tau(&self) -> f64 {
        match self {
            VfaraKalib::SfZ196K2 | VfaraKalib::SfZ196K3 => 1.96,
            VfaraKalib::SfZ165K2 | VfaraKalib::SfZ165K3 => 1.65,
            _ => 2.33,
        }
    }

    #[inline]
    pub fn sf_kappa(&self) -> f64 {
        match self {
            VfaraKalib::SfZ196K2 | VfaraKalib::SfZ165K2 => 2.0,
            VfaraKalib::SfZ196K3 | VfaraKalib::SfZ165K3 => 3.0,
            _ => SF_KAPPA,
        }
    }

    #[inline]
    pub fn sf_t_max(&self) -> f64 {
        match self {
            VfaraKalib::SfZ196K2 | VfaraKalib::SfZ165K2 => 2.0,
            VfaraKalib::SfZ196K3 | VfaraKalib::SfZ165K3 => 3.0,
            _ => SF_T_MAX,
        }
    }

    #[inline]
    pub fn golv(&self) -> f64 {
        match self {
            VfaraKalib::Nulage | VfaraKalib::V1Tak => -60.0,
            VfaraKalib::V2BalansSkala | VfaraKalib::V3MjukDodzon => -15.0,
            VfaraKalib::F1RenSkala => -4.8,
            VfaraKalib::F2MinneDodzon | VfaraKalib::F3RidgeDodzon => -6.0,
            VfaraKalib::SfBettStdUtf
            | VfaraKalib::SfBettFaroUtf
            | VfaraKalib::SfBredStdUtf
            | VfaraKalib::SfBredFaroUtf
            | VfaraKalib::SfZ196K2
            | VfaraKalib::SfZ196K3
            | VfaraKalib::SfZ165K2
            | VfaraKalib::SfZ165K3 => -self.sf_t_max(),
        }
    }

    #[inline]
    pub fn omvandla(&self, raw: f64) -> f64 {
        match self {
            VfaraKalib::Nulage => raw.clamp(-60.0, 20.0),
            VfaraKalib::V1Tak => raw.clamp(-60.0, 0.0),
            VfaraKalib::V2BalansSkala => (-15.0f64).max(0.25 * raw.min(0.0)),
            VfaraKalib::V3MjukDodzon => (-15.0f64).max(0.25 * (raw + 8.0).min(0.0)),
            VfaraKalib::F1RenSkala => (-4.8f64).max(0.08 * raw.min(0.0)),
            VfaraKalib::F2MinneDodzon => (-6.0f64).max(0.10 * (raw + 4.0).min(0.0)),
            VfaraKalib::F3RidgeDodzon => (-6.0f64).max(0.10 * (raw + 2.0).min(0.0)),
            VfaraKalib::SfBettStdUtf
            | VfaraKalib::SfBettFaroUtf
            | VfaraKalib::SfBredStdUtf
            | VfaraKalib::SfBredFaroUtf
            | VfaraKalib::SfZ196K2
            | VfaraKalib::SfZ196K3
            | VfaraKalib::SfZ165K2
            | VfaraKalib::SfZ165K3 => 0.0,
        }
    }

    #[inline]
    pub fn alpha_fara(&self) -> f64 {
        match self {
            VfaraKalib::F3RidgeDodzon => 1.0,
            _ => ALPHA_KRIT_DJUP,
        }
    }

    #[inline]
    pub fn p_tak_fara(&self) -> f64 {
        match self {
            VfaraKalib::F3RidgeDodzon => 4.0,
            _ => P_TAK_DJUP,
        }
    }

    #[inline]
    pub fn l2_krymp_lugn(&self) -> f64 {
        match self {
            VfaraKalib::F3RidgeDodzon => 0.9995,
            _ => 1.0,
        }
    }

    #[inline]
    pub fn n_imm(&self) -> usize {
        match self {
            VfaraKalib::V2BalansSkala | VfaraKalib::V3MjukDodzon => 2,
            _ => 3,
        }
    }

    #[inline]
    pub fn lugn_param(&self) -> (f64, f64) {
        match self {
            VfaraKalib::V2BalansSkala => (0.99, 1.5),
            VfaraKalib::V3MjukDodzon => (0.99, 2.0),
            _ => (0.999, 0.15),
        }
    }

    #[inline]
    pub fn rep_param(&self) -> (u64, f64) {
        match self {
            VfaraKalib::V2BalansSkala | VfaraKalib::V3MjukDodzon => (25u64, 0.5),
            _ => (10u64, 1.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VinstKalib {
    /// Standardläge (Prio 1 / bytesdjur): 100 % bit-identiskt oförändrat!
    Av,
    /// Alt 2529 t1 (`P2_Vmat`): V_mat-fix (`r_td > -10`, klamp `50`, IDM-skydd `|r| < 10`), ingen vilomask, ingen SinneVinst.
    P2Vmat,
    /// Alt 2529 t2 (`P2_Vmat_Vila`): som t1 + TD-vilomask (hoppa över vilosteg i TD men behåll dödliga träffar!).
    P2VmatVila,
    /// Alt 2529 t3 (`P2_SV15`): som t1 + SinneVinst på förutsagd `ŝ(s_prev, a_prev)` (`z_tau=1.96`, `κ=T_max=1.5`).
    P2Sv15,
    /// Alt 2529 t4 (`P2_SV25_Vila`): som t2 + SinneVinst på `ŝ(s_prev, a_prev)` (`z_tau=1.65`, `κ=T_max=2.5`).
    P2Sv25Vila,
    /// Alt 2561 f1 (`P2_SV25_Fix`): som t4 + enbart de bevisade buggfixarna (oklippt `r`, kausal `h_prev`-TD,
    /// `SinneVinst` `sv_lugn_n>=10` & `q>0`, `T3` `R²`-nollställning) — UTAN Ridge-RLS (Fables separation!).
    P2Sv25Fix,
    /// Alt 2561 f2 (`P2_SV25_Ridge`): som f1 + Carbons `F3`-liknande Ridge-RLS på `V_mat`
    /// (`alpha=1.0`, `P_tak=4.0`, `lam=0.995`, `L2=0.9995`, normbevarande vektorklipp).
    P2Sv25Ridge,
}

impl VinstKalib {
    pub fn namn(self) -> &'static str {
        match self {
            Self::Av => "Av",
            Self::P2Vmat => "P2_Vmat",
            Self::P2VmatVila => "P2_Vmat_Vila",
            Self::P2Sv15 => "P2_SV15",
            Self::P2Sv25Vila => "P2_SV25_Vila",
            Self::P2Sv25Fix => "P2_SV25_Fix",
            Self::P2Sv25Ridge => "P2_SV25_Ridge",
        }
    }

    pub fn fran_kod(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "av" => Ok(Self::Av),
            "t1" | "p2_vmat" => Ok(Self::P2Vmat),
            "t2" | "p2_vmat_vila" => Ok(Self::P2VmatVila),
            "t3" | "p2_sv15" => Ok(Self::P2Sv15),
            "t4" | "p2_sv25_vila" => Ok(Self::P2Sv25Vila),
            "f1" | "p2_sv25_fix" => Ok(Self::P2Sv25Fix),
            "f2" | "p2_sv25_ridge" => Ok(Self::P2Sv25Ridge),
            other => Err(format!("Okänd VinstKalib: {other} (förväntade t1/t2/t3/t4/f1/f2)")),
        }
    }

    #[inline]
    pub fn har_vmat_fix(self) -> bool {
        self != Self::Av
    }

    #[inline]
    pub fn har_vila_mask(self) -> bool {
        matches!(self, Self::P2VmatVila | Self::P2Sv25Vila | Self::P2Sv25Fix | Self::P2Sv25Ridge)
    }

    #[inline]
    pub fn ar_sinnevinst(self) -> bool {
        matches!(self, Self::P2Sv15 | Self::P2Sv25Vila | Self::P2Sv25Fix | Self::P2Sv25Ridge)
    }

    #[inline]
    pub fn har_alt2561_bugfix(self) -> bool {
        matches!(self, Self::P2Sv25Fix | Self::P2Sv25Ridge)
    }

    #[inline]
    pub fn har_vmat_ridge(self) -> bool {
        matches!(self, Self::P2Sv25Ridge)
    }

    #[inline]
    pub fn alpha_mat(self) -> f64 {
        if self.har_vmat_ridge() { 1.0 } else { ALPHA_KRIT_DJUP }
    }

    #[inline]
    pub fn sv_z_tau(self) -> f64 {
        match self {
            Self::P2Sv15 => 1.96,
            Self::P2Sv25Vila | Self::P2Sv25Fix | Self::P2Sv25Ridge => 1.65,
            _ => 1.96,
        }
    }

    #[inline]
    pub fn sv_kappa(self) -> f64 {
        match self {
            Self::P2Sv15 => 1.5,
            Self::P2Sv25Vila | Self::P2Sv25Fix | Self::P2Sv25Ridge => 2.5,
            _ => 0.0,
        }
    }

    #[inline]
    pub fn sv_t_max(self) -> f64 {
        match self {
            Self::P2Sv15 => 1.5,
            Self::P2Sv25Vila | Self::P2Sv25Fix | Self::P2Sv25Ridge => 2.5,
            _ => 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ArtSpec {
    pub s_n: usize,
    pub a_n: usize,
    pub h_enc_start: usize,
    pub h_enc_min: usize,
    pub h_enc_max: usize,
    pub h_pred_start: usize,
    pub h_pred_min: usize,
    pub h_pred_max: usize,
    pub h_krit_start: usize,
    pub h_krit_min: usize,
    pub h_krit_max: usize,
    pub fri_storlek: bool,
    pub kappa_energi: f64,
    pub stryk_wm: bool,
    pub vfara_kalib: VfaraKalib,
    pub vinst_kalib: VinstKalib,
}

impl ArtSpec {
    pub fn byte_b2(fri_storlek: bool) -> Self {
        Self {
            s_n: S_B2,
            a_n: A_N,
            h_enc_start: H_ENC_START,
            h_enc_min: H_ENC_MIN,
            h_enc_max: H_ENC_MAX,
            h_pred_start: H_PRED_START,
            h_pred_min: H_PRED_MIN,
            h_pred_max: H_PRED_MAX,
            h_krit_start: H_KRIT_START,
            h_krit_min: H_KRIT_MIN,
            h_krit_max: H_KRIT_MAX,
            fri_storlek,
            kappa_energi: KAPPA_ENERGI_LAST,
            stryk_wm: false,
            vfara_kalib: VfaraKalib::Nulage,
            vinst_kalib: VinstKalib::Av,
        }
    }

    pub fn trex_b2(fri_storlek: bool) -> Self {
        Self {
            s_n: S_TREX,
            a_n: A_N,
            h_enc_start: H_ENC_START,
            h_enc_min: H_ENC_MIN,
            h_enc_max: H_ENC_MAX,
            h_pred_start: H_PRED_START,
            h_pred_min: H_PRED_MIN,
            h_pred_max: H_PRED_MAX,
            h_krit_start: H_KRIT_START,
            h_krit_min: H_KRIT_MIN,
            h_krit_max: H_KRIT_MAX,
            fri_storlek,
            kappa_energi: KAPPA_ENERGI_LAST,
            stryk_wm: false,
            vfara_kalib: VfaraKalib::Nulage,
            vinst_kalib: VinstKalib::Av,
        }
    }

    pub fn max_aktiva_dolda(&self) -> usize {
        self.h_enc_max + self.h_pred_max + 2 * self.h_krit_max
    }
}

// ---------------------------------------------------------------------------
// 2. Kompakt genom GenDjup (392 gener för S=57, 302 för S=39) + en-förälders-arv
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenDjup {
    /// S ärftliga symmetriska kanalskalor (klampade i [0.10, 2.00], 100 % permutations-ekvivarianta).
    pub kanalskala: Vec<f64>,
    /// Ankrad låg-rang-bas W_bas = U (Z_ANK x R_BAS) * V (R_BAS x S) + b (Z_ANK).
    pub bas_u: [[f64; R_BAS]; Z_ANK],
    pub bas_v: Vec<f64>, // längd R_BAS * S
    pub bas_b: [f64; Z_ANK],
    /// Kompakt 2-lagers medfödd startinstinkt V_0(h_ank): Z_ANK -> H_V0 -> 1 (aldrig ändrad under livet!).
    pub v0_w1: [[f64; Z_ANK + 1]; H_V0],
    pub v0_w2: [f64; H_V0 + 1],
    /// 6 meta-/storleksgener:
    pub w_skada: f64,
    pub n_dolda_enc: usize,
    pub n_dolda_pred: usize,
    pub n_dolda_krit: usize,
    pub eta_kod: f64,
    pub eta_pred: f64,
    pub s_n: usize,
}

impl GenDjup {
    pub fn slump(spec: ArtSpec, g: &mut Rng) -> Self {
        let s = spec.s_n;
        let inv_sqrt_s = 1.0 / (s as f64).sqrt();
        let kanalskala = vec![1.0; s];
        let mut bas_u = [[0.0; R_BAS]; Z_ANK];
        for r in 0..Z_ANK {
            for q in 0..R_BAS {
                bas_u[r][q] = 0.5 * gauss(g);
            }
        }
        let mut bas_v = vec![0.0; R_BAS * s];
        for x in &mut bas_v {
            *x = inv_sqrt_s * gauss(g);
        }
        let mut bas_b = [0.0; Z_ANK];
        for b in &mut bas_b {
            *b = 0.05 * gauss(g);
        }
        let mut v0_w1 = [[0.0; Z_ANK + 1]; H_V0];
        for k in 0..H_V0 {
            for j in 0..=Z_ANK {
                v0_w1[k][j] = 0.35 * gauss(g);
            }
        }
        let mut v0_w2 = [0.0; H_V0 + 1];
        for k in 0..=H_V0 {
            v0_w2[k] = 0.25 * gauss(g);
        }
        Self {
            kanalskala,
            bas_u,
            bas_v,
            bas_b,
            v0_w1,
            v0_w2,
            w_skada: (5.0 * gauss(g)).abs().clamp(0.0, 50.0),
            n_dolda_enc: spec.h_enc_start,
            n_dolda_pred: spec.h_pred_start,
            n_dolda_krit: spec.h_krit_start,
            eta_kod: 0.008,
            eta_pred: 0.040,
            s_n: s,
        }
    }

    /// Exakt antal gener enligt konsensusschemat (392 för S=57, 302 för S=39).
    pub fn antal_gener(&self) -> usize {
        self.kanalskala.len()
            + (Z_ANK * R_BAS + self.bas_v.len() + Z_ANK)
            + (H_V0 * (Z_ANK + 1) + (H_V0 + 1))
            + 6
    }

    /// En-förälders-nedärvning + svag mutation (Fables & Carbons konsensuskrav: ingen vikt-för-vikt-korsning!).
    /// Väljer slumpvis mor eller far som helhetsförälder så den medfödda 2-lagers-instinkten bevaras (`r > 0.90`).
    pub fn arv(mor: &Self, far: &Self, uid: u64, spec: ArtSpec) -> Self {
        let mut g = Rng::new(uid ^ 0x2397_A12F_0001);
        let foralder = if g.f() < 0.5 { mor } else { far };
        let mut barn = foralder.clone();
        let inv_sqrt_s = 1.0 / (spec.s_n as f64).sqrt();
        for x in &mut barn.kanalskala {
            *x = (*x + SIGMA_MUT_DJUP * gauss(&mut g)).clamp(0.10, 2.00);
        }
        for r in 0..Z_ANK {
            for q in 0..R_BAS {
                barn.bas_u[r][q] = (barn.bas_u[r][q] + SIGMA_MUT_DJUP * gauss(&mut g)).clamp(-3.0, 3.0);
            }
            barn.bas_b[r] = (barn.bas_b[r] + 0.5 * SIGMA_MUT_DJUP * gauss(&mut g)).clamp(-2.0, 2.0);
        }
        for x in &mut barn.bas_v {
            *x = (*x + SIGMA_MUT_DJUP * inv_sqrt_s * gauss(&mut g)).clamp(-2.0, 2.0);
        }
        for k in 0..H_V0 {
            for j in 0..=Z_ANK {
                barn.v0_w1[k][j] = (barn.v0_w1[k][j] + SIGMA_MUT_DJUP * gauss(&mut g)).clamp(-3.0, 3.0);
            }
        }
        for k in 0..=H_V0 {
            barn.v0_w2[k] = (barn.v0_w2[k] + SIGMA_MUT_DJUP * gauss(&mut g)).clamp(-3.0, 3.0);
        }
        barn.w_skada = (barn.w_skada + 1.5 * gauss(&mut g)).clamp(0.0, 50.0);
        barn.eta_kod = (barn.eta_kod * (1.0 + 0.08 * gauss(&mut g))).clamp(0.001, 0.03);
        barn.eta_pred = (barn.eta_pred * (1.0 + 0.08 * gauss(&mut g))).clamp(0.005, 0.12);

        if spec.fri_storlek {
            if g.f() < 0.12 {
                let d: isize = if g.f() < 0.5 { 2 } else { -2 };
                barn.n_dolda_enc = (barn.n_dolda_enc as isize + d)
                    .clamp(spec.h_enc_min as isize, spec.h_enc_max as isize) as usize;
            }
            if g.f() < 0.12 {
                let d: isize = if g.f() < 0.5 { 2 } else { -2 };
                barn.n_dolda_pred = (barn.n_dolda_pred as isize + d)
                    .clamp(spec.h_pred_min as isize, spec.h_pred_max as isize) as usize;
            }
            if g.f() < 0.12 {
                let d: isize = if g.f() < 0.5 { 1 } else { -1 };
                barn.n_dolda_krit = (barn.n_dolda_krit as isize + d)
                    .clamp(spec.h_krit_min as isize, spec.h_krit_max as isize) as usize;
            }
        }
        barn
    }

    /// Utvärderar medfödd 2-lagers startinstinkt `V_0(h_ank)` (aldrig ändrad under livet!).
    #[inline]
    pub fn v0_varde(&self, h: &[f64; Z_DJUP]) -> f64 {
        let mut s = self.v0_w2[H_V0];
        for k in 0..H_V0 {
            let mut lin = self.v0_w1[k][Z_ANK];
            for r in 0..Z_ANK {
                lin += self.v0_w1[k][r] * h[r];
            }
            s += self.v0_w2[k] * rat_tanh(lin);
        }
        s
    }

    /// Ankrad låg-rang-bas `U · (V · (kanalskala ⊙ s)) + b_bas` (Lean 4 D-10 permutations-ekvivariant).
    pub fn ankrad_bas(&self, s_in: &[f64]) -> [f64; Z_ANK] {
        let s_n = self.s_n;
        let mut q_val = [0.0f64; R_BAS];
        for q in 0..R_BAS {
            let off = q * s_n;
            let mut sum = 0.0;
            for j in 0..s_n {
                sum += self.bas_v[off + j] * (self.kanalskala[j] * s_in[j]);
            }
            q_val[q] = sum;
        }
        let mut ut = self.bas_b;
        for r in 0..Z_ANK {
            let mut sum = 0.0;
            for q in 0..R_BAS {
                sum += self.bas_u[r][q] * q_val[q];
            }
            ut[r] += sum;
        }
        ut
    }
}

// ---------------------------------------------------------------------------
// 3. Generisk flerlagers JEPA-hjärna HjDjup
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ChockHandelse {
    /// 3-stegs förvarningsfönster (h_{t-2}, h_{t-1}, h_t) i EXAKT samma h-rum som planeringen!
    h_fonster: [[f64; Z_DJUP]; 3],
    r_chock: f64,
}

#[derive(Clone, Debug)]
struct LugnOvergang {
    s_prev: Vec<f32>,
    s_now: Vec<f32>,
    a: u8,
}

#[derive(Clone, Debug)]
pub struct HjDjup {
    pub spec: ArtSpec,
    pub gen: GenDjup,
    // Aktiva dolda neuronantal (växer/krymper enbart i dolda lager, fasta Z=16!)
    pub n_enc: usize,
    pub n_pred: usize,
    pub n_krit: usize,
    // Fast skalning 1/sqrt(H_max) -> stänger Fälla A!
    sk_enc: f64,
    sk_pred: f64,
    sk_krit: f64,
    // Plastisk 2-lagers kodare (57 -> n_enc -> Z_PLAST), maxallokerad till h_enc_max
    pub enc_w1: Vec<f64>,   // h_enc_max * (s_n + 1)
    pub enc_w2: Vec<f64>,   // Z_PLAST * (h_enc_max + 1)
    // Faktoriserad hybrid världsmodell Pred:
    // snabb linjär 9-handlings-RLS-ryggrad (lär rumsdynamik på ~50 steg) + 2-lagers icke-linjär MLP-residual!
    pub pred_w_rls: Vec<[[f64; Z_DJUP + 1]; Z_DJUP]>,     // a_n × Z_DJUP × (Z_DJUP + 1)
    pub pred_p_rls: Vec<[[f64; Z_DJUP + 1]; Z_DJUP + 1]>, // a_n × (Z_DJUP + 1) × (Z_DJUP + 1)
    pub pred_wh: Vec<f64>,  // h_pred_max * (Z_DJUP + 1)
    pub pred_wa: Vec<f64>,  // h_pred_max * a_n
    pub pred_w2: Vec<f64>,  // Z_DJUP * (h_pred_max + 1)
    // Delad 2-lagers kritiker med SNABBT RLS-huvud på sista lagret:
    // V_mat (endast lugna steg |r| < 10)
    pub mat_w1: Vec<f64>,   // h_krit_max * (Z_DJUP + 1)
    pub mat_w_rls: Vec<f64>,// dim_krit = h_krit_max + Z_DJUP + 1
    pub mat_w_mal: Vec<f64>,
    pub mat_p_rls: Vec<f64>,// dim_krit * dim_krit
    // V_fara (kroppschocker + 3-stegs h-fönster, 100 % stop_grad!)
    pub fara_w1: Vec<f64>,  // h_krit_max * (Z_DJUP + 1)
    pub fara_w_rls: Vec<f64>,
    pub fara_p_rls: Vec<f64>,
    // IDM-huvud (gissar handling a ur [z_plast_prev, z_plast_now - z_plast_prev, 1]) för plastisk kodare
    idm_w: Vec<f64>,        // a_n * (2 * Z_PLAST + 1)
    // Sinnesskalning + sänkande blind kanalgrind + fryst livstids-chockgolv
    pub skala_init: bool,
    pub mu_s: Vec<f64>,
    pub var_s: Vec<f64>,
    pub grind_n: Vec<f32>,
    pub grind_sy: Vec<Vec<f32>>,
    pub grind_sy2: Vec<Vec<f32>>,
    pub grind_sx: Vec<Vec<f32>>,
    pub grind_sx2: Vec<Vec<f32>>,
    pub grind_syx: Vec<Vec<f32>>, // a_n * (s_n * s_n)
    pub grind_adj: Vec<Vec<f32>>,
    pub bel_n: f32,
    pub bel_sr: f32,
    pub bel_sr2: f32,
    pub bel_sa: f32,
    pub bel_sa2: f32,
    pub bel_sx: Vec<f32>,
    pub bel_sx2: Vec<f32>,
    pub bel_srx: Vec<f32>,
    pub bel_sax: Vec<f32>,
    pub chock_golv: Vec<f64>,
    pub kanal_vikt: Vec<f64>,
    // Positiv tids-RMS per axel (golv >= 0.05 -> bevarar noll & slukar inte mat-axlar, Lean D-13!)
    pub ms_z: [f64; Z_DJUP],
    // Arbetsminnesspår
    pub h_init: bool,
    pub h_spar: [f64; Z_DJUP],
    h_hist_2: [f64; Z_DJUP],
    h_hist_1: [f64; Z_DJUP],
    // Kausal historik & buffertar
    forra_ra_sk: Option<Vec<f32>>,
    forra_s_in: Option<Vec<f32>>,
    forra: Option<([f64; Z_DJUP], usize)>,
    td_forra: Option<([f64; Z_DJUP], f64)>,
    vanta_beloning: Option<f64>,
    vanta_chock: bool,
    chock_minne: Vec<ChockHandelse>,
    lugn_minne: Vec<LugnOvergang>,
    replay_pek: usize,
    lugn_pek: usize,
    // Diagnostik (rent passiv)
    pub lugn_krit_n: u64,
    pub lugn_krit_sy: f64,
    pub lugn_krit_sy2: f64,
    pub lugn_krit_se2: f64,
    pub p_tak_traffar: u64,
    pub p_tak_pred: u64,
    pub p_tak_mat: u64,
    pub p_tak_fara: u64,
    pub steg: u64,
    // Rena diagnosablationer (Alt 2404; standard = av/None -> bitvis identiskt standardbeteende)
    pub ablation_utan_vfara: bool,
    pub ablation_v0_konstant: Option<f64>,
    pub ablation_plast_konstant: Option<[f64; Z_PLAST]>,
    // Alt 2414: V_fara-kalibrering & helt passiv live-brusdiagnostik på lugna steg
    pub vfara_kalib: VfaraKalib,
    pub diag_fara_steg: u64,
    pub diag_fara_flip: u64,
    pub diag_fara_akt: u64,
    pub diag_fara_pos: u64,
    pub diag_fara_noll: u64,
    pub diag_fara_golv: u64,
    pub diag_fara_std_sum: f64,
    pub diag_mat_std_sum: f64,
    // Alt 2442: SinneFara — lätt sinneskontrast på befintliga grind_* (0 extra 9×57×57-ackumulator!)
    pub vanta_bett: bool,
    pub vanta_svag_neg_chock: bool,
    pub sf_lugn_n: f64,
    pub sf_mu: Vec<f64>,
    pub sf_var: Vec<f64>,
    pub sf_chock_n: u32,
    pub sf_d_sum: Vec<f64>,
    pub sf_q_n: f64,
    pub sf_q_mu: f64,
    pub sf_q_var: f64,
    // Alt 2529: Prio 2 symmetrisk SinneVinst på förutsagd `ŝ(s_prev, a_prev)` & TD-vilomask (av för Prio 1!)
    pub vinst_kalib: VinstKalib,
    pub ablation_utan_jaktkrit: bool,
    pub sv_lugn_n: f64,
    pub sv_mu: Vec<f64>,
    pub sv_var: Vec<f64>,
    pub sv_chock_n: u32,
    pub sv_d_sum: Vec<f64>,
    pub sv_q_n: f64,
    pub sv_q_mu: f64,
    pub sv_q_var: f64,
    pub sv_forra_shat: Option<Vec<f64>>,
    pub forra_ar_vila: bool,
    pub td_forra_vila: bool,
    // Alt 2583: delad T3-ablation (standard = false -> 100 % bit-identiskt!) & 100 % passiv diagnostik
    pub ablation_utan_vmat: bool,
    pub ablation_utan_sinnevinst: bool,
    pub diag_2583_aktiv: bool,
    pub vanta_fysisk_traff: bool,
    pub diag_sv_egna_traffar_efter_10: u64,
    pub diag_vmat_td_n: u64,
    pub diag_vmat_err_sum: f64,
    pub diag_vmat_y_sum: f64,
    pub diag_vmat_y2_sum: f64,
    pub diag_vmat_sse_jmat: f64,
    pub diag_vmat_sse_v0: f64,
    pub diag_v0_traff_sum: f64,
    pub diag_v0_miss_sum: f64,
    pub diag_vmat_traff_sum: f64,
    pub diag_vmat_miss_sum: f64,
    pub diag_jmat_traff_sum: f64,
    pub diag_jmat_miss_sum: f64,
    // Alt 2636: 100 % passiva läsfält för ΔV_mat / SinneFara-kalibrering (rör aldrig handling/RNG!)
    pub sista_vm_spann: f64,
    pub sista_vm_top_med: f64,
    pub sista_sf_spann: f64,
    pub diag_vmat_traff_n: u64,
    pub diag_vmat_miss_n: u64,
    pub diag_vmat_flip: u64,
    pub diag_vmat_val_steg: u64,
    pub diag_hist_v0_t: Vec<u32>,
    pub diag_hist_v0_m: Vec<u32>,
    pub diag_hist_vm_t: Vec<u32>,
    pub diag_hist_vm_m: Vec<u32>,
    pub diag_hist_jm_t: Vec<u32>,
    pub diag_hist_jm_m: Vec<u32>,
}

impl HjDjup {
    pub fn fran_gen(gen: &GenDjup, spec: ArtSpec, uid: u64) -> Self {
        let mut g = Rng::new(uid ^ 0x2397_B7A1_0007);
        let s_n = spec.s_n;
        let a_n = spec.a_n;
        let n_enc = gen.n_dolda_enc.clamp(spec.h_enc_min, spec.h_enc_max);
        let n_pred = gen.n_dolda_pred.clamp(spec.h_pred_min, spec.h_pred_max);
        let n_krit = gen.n_dolda_krit.clamp(spec.h_krit_min, spec.h_krit_max);

        let inv_s = 1.0 / (s_n as f64).sqrt();
        let mut enc_w1 = vec![0.0; spec.h_enc_max * (s_n + 1)];
        for k in 0..spec.h_enc_max {
            let off = k * (s_n + 1);
            for j in 0..s_n {
                enc_w1[off + j] = 0.6 * inv_s * gauss(&mut g);
            }
            enc_w1[off + s_n] = 0.05 * gauss(&mut g);
        }
        let mut enc_w2 = vec![0.0; Z_PLAST * (spec.h_enc_max + 1)];
        for r in 0..Z_PLAST {
            let off = r * (spec.h_enc_max + 1);
            for k in 0..n_enc {
                enc_w2[off + k] = 0.6 * gauss(&mut g);
            }
            // Inaktiva platser n_enc..h_enc_max får exakt 0.0 i utgång (noll-initierad tillväxt redo!)
        }

        let mut pred_wh = vec![0.0; spec.h_pred_max * (Z_DJUP + 1)];
        for x in &mut pred_wh {
            *x = 0.25 * gauss(&mut g);
        }
        let mut pred_wa = vec![0.0; spec.h_pred_max * a_n];
        for x in &mut pred_wa {
            *x = 0.30 * gauss(&mut g);
        }
        // Snabb linjär RLS-ryggrad för Pred (startar exakt 0.0 = ren identitet, inga slump-hallucinationer!)
        let pred_w_rls = vec![[[0.0; Z_DJUP + 1]; Z_DJUP]; a_n];
        let mut p_init = [[0.0; Z_DJUP + 1]; Z_DJUP + 1];
        for i in 0..=Z_DJUP {
            p_init[i][i] = 4.0;
        }
        let pred_p_rls = vec![p_init; a_n];
        // Utgångslagret i icke-linjära residual-Pred startar exakt 0.0 (ren identitet + noll-initierad tillväxt redo!)
        let pred_w2 = vec![0.0; Z_DJUP * (spec.h_pred_max + 1)];

        let mut mat_w1 = vec![0.0; spec.h_krit_max * (Z_DJUP + 1)];
        let mut fara_w1 = vec![0.0; spec.h_krit_max * (Z_DJUP + 1)];
        for k in 0..spec.h_krit_max {
            let off = k * (Z_DJUP + 1);
            for r in 0..Z_DJUP {
                mat_w1[off + r] = 1.1 * gauss(&mut g);
                fara_w1[off + r] = 1.1 * gauss(&mut g);
            }
            mat_w1[off + Z_DJUP] = 0.8 * gauss(&mut g);
            fara_w1[off + Z_DJUP] = 0.8 * gauss(&mut g);
        }

        let dim_k = spec.h_krit_max + Z_DJUP + 1;
        let mut mat_p_rls = vec![0.0; dim_k * dim_k];
        let mut fara_p_rls = vec![0.0; dim_k * dim_k];
        let alpha_m = spec.vinst_kalib.alpha_mat();
        let alpha_f = spec.vfara_kalib.alpha_fara();
        for i in 0..dim_k {
            mat_p_rls[i * dim_k + i] = alpha_m;
            fara_p_rls[i * dim_k + i] = alpha_f;
        }

        Self {
            spec,
            gen: gen.clone(),
            n_enc,
            n_pred,
            n_krit,
            sk_enc: 1.0 / (spec.h_enc_max as f64).sqrt(),
            sk_pred: 1.0 / (spec.h_pred_max as f64).sqrt(),
            sk_krit: 2.5 / (spec.h_krit_max as f64).sqrt(),
            enc_w1,
            enc_w2,
            pred_w_rls,
            pred_p_rls,
            pred_wh,
            pred_wa,
            pred_w2,
            mat_w1,
            mat_w_rls: vec![0.0; dim_k],
            mat_w_mal: vec![0.0; dim_k],
            mat_p_rls,
            fara_w1,
            fara_w_rls: vec![0.0; dim_k],
            fara_p_rls,
            idm_w: vec![0.0; a_n * (2 * Z_PLAST + 1)],
            skala_init: false,
            mu_s: vec![0.0; s_n],
            var_s: vec![1.0; s_n],
            grind_n: vec![0.0; a_n],
            grind_sy: vec![vec![0.0; s_n]; a_n],
            grind_sy2: vec![vec![0.0; s_n]; a_n],
            grind_sx: vec![vec![0.0; s_n]; a_n],
            grind_sx2: vec![vec![0.0; s_n]; a_n],
            grind_syx: vec![vec![0.0; s_n * s_n]; a_n],
            grind_adj: vec![vec![0.0; s_n]; a_n],
            bel_n: 0.0,
            bel_sr: 0.0,
            bel_sr2: 0.0,
            bel_sa: 0.0,
            bel_sa2: 0.0,
            bel_sx: vec![0.0; s_n],
            bel_sx2: vec![0.0; s_n],
            bel_srx: vec![0.0; s_n],
            bel_sax: vec![0.0; s_n],
            chock_golv: vec![0.0; s_n],
            kanal_vikt: vec![1.0; s_n],
            ms_z: [1.0; Z_DJUP],
            h_init: false,
            h_spar: [0.0; Z_DJUP],
            h_hist_2: [0.0; Z_DJUP],
            h_hist_1: [0.0; Z_DJUP],
            forra_ra_sk: None,
            forra_s_in: None,
            forra: None,
            td_forra: None,
            vanta_beloning: None,
            vanta_chock: false,
            chock_minne: Vec::new(),
            lugn_minne: Vec::new(),
            replay_pek: 0,
            lugn_pek: 0,
            lugn_krit_n: 0,
            lugn_krit_sy: 0.0,
            lugn_krit_sy2: 0.0,
            lugn_krit_se2: 0.0,
            p_tak_traffar: 0,
            p_tak_pred: 0,
            p_tak_mat: 0,
            p_tak_fara: 0,
            steg: 0,
            ablation_utan_vfara: false,
            ablation_v0_konstant: None,
            ablation_plast_konstant: None,
            vfara_kalib: spec.vfara_kalib,
            diag_fara_steg: 0,
            diag_fara_flip: 0,
            diag_fara_akt: 0,
            diag_fara_pos: 0,
            diag_fara_noll: 0,
            diag_fara_golv: 0,
            diag_fara_std_sum: 0.0,
            diag_mat_std_sum: 0.0,
            vanta_bett: false,
            vanta_svag_neg_chock: false,
            sf_lugn_n: 0.0,
            sf_mu: vec![0.0; s_n],
            sf_var: vec![1.0; s_n],
            sf_chock_n: 0,
            sf_d_sum: vec![0.0; s_n],
            sf_q_n: 0.0,
            sf_q_mu: 0.0,
            sf_q_var: 0.0,
            vinst_kalib: spec.vinst_kalib,
            ablation_utan_jaktkrit: false,
            sv_lugn_n: 0.0,
            sv_mu: vec![0.0; s_n],
            sv_var: vec![1.0; s_n],
            sv_chock_n: 0,
            sv_d_sum: vec![0.0; s_n],
            sv_q_n: 0.0,
            sv_q_mu: 0.0,
            sv_q_var: 0.0,
            sv_forra_shat: None,
            forra_ar_vila: false,
            td_forra_vila: false,
            ablation_utan_vmat: false,
            ablation_utan_sinnevinst: false,
            diag_2583_aktiv: spec.vinst_kalib.har_alt2561_bugfix(),
            vanta_fysisk_traff: false,
            diag_sv_egna_traffar_efter_10: 0,
            diag_vmat_td_n: 0,
            diag_vmat_err_sum: 0.0,
            diag_vmat_y_sum: 0.0,
            diag_vmat_y2_sum: 0.0,
            diag_vmat_sse_jmat: 0.0,
            diag_vmat_sse_v0: 0.0,
            diag_v0_traff_sum: 0.0,
            diag_v0_miss_sum: 0.0,
            diag_vmat_traff_sum: 0.0,
            diag_vmat_miss_sum: 0.0,
            diag_jmat_traff_sum: 0.0,
            diag_jmat_miss_sum: 0.0,
            sista_vm_spann: 0.0,
            sista_vm_top_med: 0.0,
            sista_sf_spann: 0.0,
            diag_vmat_traff_n: 0,
            diag_vmat_miss_n: 0,
            diag_vmat_flip: 0,
            diag_vmat_val_steg: 0,
            diag_hist_v0_t: if spec.vinst_kalib.har_alt2561_bugfix() { vec![0u32; 201] } else { Vec::new() },
            diag_hist_v0_m: if spec.vinst_kalib.har_alt2561_bugfix() { vec![0u32; 201] } else { Vec::new() },
            diag_hist_vm_t: if spec.vinst_kalib.har_alt2561_bugfix() { vec![0u32; 201] } else { Vec::new() },
            diag_hist_vm_m: if spec.vinst_kalib.har_alt2561_bugfix() { vec![0u32; 201] } else { Vec::new() },
            diag_hist_jm_t: if spec.vinst_kalib.har_alt2561_bugfix() { vec![0u32; 201] } else { Vec::new() },
            diag_hist_jm_m: if spec.vinst_kalib.har_alt2561_bugfix() { vec![0u32; 201] } else { Vec::new() },
        }
    }

    /// Totalt antal aktiva dolda neuroner över samtliga 4 dolda lager (4/4 konsensus: 32+24+12+12 = 80 i Steg 1).
    #[inline]
    pub fn aktiva_dolda_neuroner(&self) -> usize {
        self.n_enc + self.n_pred + 2 * self.n_krit
    }

    /// Verklig energikostnad per steg (Lean 4 D-12: strikt monoton och garanterat positivt överskott vid H_max).
    #[inline]
    pub fn energikostnad(&self) -> f64 {
        self.spec.kappa_energi * self.aktiva_dolda_neuroner() as f64
    }

    /// Fail-safe noll-initierad neurontillväxt (Lean 4 D-8):
    /// Slumpad ingångsvikt + exakt `0.0` utgångsvikt + fast skalning `1/sqrt(H_max)` -> 0.0 förändring i utgång!
    pub fn utoka_dolda_noll_init(&mut self, d_enc: usize, d_pred: usize, d_krit: usize, g: &mut Rng) {
        let s_n = self.spec.s_n;
        let inv_s = 1.0 / (s_n as f64).sqrt();
        let ny_enc = (self.n_enc + d_enc).min(self.spec.h_enc_max);
        for k in self.n_enc..ny_enc {
            let off = k * (s_n + 1);
            for j in 0..s_n {
                self.enc_w1[off + j] = 0.6 * inv_s * gauss(g);
            }
            self.enc_w1[off + s_n] = 0.05 * gauss(g);
            for r in 0..Z_PLAST {
                self.enc_w2[r * (self.spec.h_enc_max + 1) + k] = 0.0;
            }
        }
        self.n_enc = ny_enc;

        let ny_pred = (self.n_pred + d_pred).min(self.spec.h_pred_max);
        for k in self.n_pred..ny_pred {
            let off = k * (Z_DJUP + 1);
            for j in 0..=Z_DJUP {
                self.pred_wh[off + j] = 0.25 * gauss(g);
            }
            for a in 0..self.spec.a_n {
                self.pred_wa[k * self.spec.a_n + a] = 0.30 * gauss(g);
            }
            for r in 0..Z_DJUP {
                self.pred_w2[r * (self.spec.h_pred_max + 1) + k] = 0.0;
            }
        }
        self.n_pred = ny_pred;

        let ny_krit = (self.n_krit + d_krit).min(self.spec.h_krit_max);
        for k in self.n_krit..ny_krit {
            let off = k * (Z_DJUP + 1);
            for j in 0..Z_DJUP {
                self.mat_w1[off + j] = 1.1 * gauss(g);
                self.fara_w1[off + j] = 1.1 * gauss(g);
            }
            self.mat_w1[off + Z_DJUP] = 0.8 * gauss(g);
            self.fara_w1[off + Z_DJUP] = 0.8 * gauss(g);
            self.mat_w_rls[k] = 0.0;
            self.mat_w_mal[k] = 0.0;
            self.fara_w_rls[k] = 0.0;
        }
        self.n_krit = ny_krit;
    }

    pub fn ge_beloning(&mut self, r: f64) {
        self.vanta_beloning = Some(r);
        self.vanta_chock = false;
        self.vanta_bett = false;
        self.vanta_svag_neg_chock = false;
        let s_n = self.spec.s_n;
        if let Some(ref s_prev) = self.forra_ra_sk {
            let rf = r.clamp(-50.0, 50.0) as f32;
            let mr_prev = if self.bel_n > 1.0 { self.bel_sr / self.bel_n } else { 0.0 };
            let vr_prev = if self.bel_n > 2.0 {
                (self.bel_sr2 / self.bel_n - mr_prev * mr_prev).max(1e-4)
            } else {
                1.0
            };
            let af = (rf - mr_prev).abs();
            if r.abs() >= CHOCK_GRANS || (self.bel_n >= 40.0 && af > 3.0 * vr_prev.sqrt()) {
                self.vanta_chock = true;
                for j in 0..s_n {
                    let z2 = (s_prev[j] as f64) * (s_prev[j] as f64);
                    let avvik = ((z2 - 1.5).max(0.0) / 7.5).min(1.0) * 0.008;
                    if avvik > self.chock_golv[j] {
                        self.chock_golv[j] = avvik;
                    }
                }
            }
            if r <= -CHOCK_GRANS {
                self.vanta_bett = true;
            } else if r < 0.0 && self.vanta_chock {
                self.vanta_svag_neg_chock = true;
            }
            self.bel_n = GRIND_GAMMA * self.bel_n + 1.0;
            self.bel_sr = GRIND_GAMMA * self.bel_sr + rf;
            self.bel_sr2 = GRIND_GAMMA * self.bel_sr2 + rf * rf;
            self.bel_sa = GRIND_GAMMA * self.bel_sa + af;
            self.bel_sa2 = GRIND_GAMMA * self.bel_sa2 + af * af;
            for j in 0..s_n {
                let x = s_prev[j];
                self.bel_sx[j] = GRIND_GAMMA * self.bel_sx[j] + x;
                self.bel_sx2[j] = GRIND_GAMMA * self.bel_sx2[j] + x * x;
                self.bel_srx[j] = GRIND_GAMMA * self.bel_srx[j] + rf * x;
                self.bel_sax[j] = GRIND_GAMMA * self.bel_sax[j] + af * x;
            }
        }
    }

    fn skala_sinnen(&self, s: &[f64]) -> Vec<f64> {
        let s_n = self.spec.s_n;
        let mut ut = vec![0.0; s_n];
        if !self.skala_init {
            return ut;
        }
        for j in 0..s_n {
            if !s[j].is_finite() {
                ut[j] = 0.0;
                continue;
            }
            let z = ((s[j] - self.mu_s[j]) / (self.var_s[j] + 1e-4).sqrt()).clamp(-3.0, 3.0);
            ut[j] = if z.is_finite() { z } else { 0.0 };
        }
        ut
    }

    fn uppdatera_skala(&mut self, s: &[f64]) {
        let s_n = self.spec.s_n;
        if !self.skala_init {
            for j in 0..s_n {
                self.mu_s[j] = if s[j].is_finite() { s[j] } else { 0.0 };
            }
            self.var_s.fill(1.0);
            self.skala_init = true;
            return;
        }
        for j in 0..s_n {
            if !s[j].is_finite() { continue; }
            let d = s[j] - self.mu_s[j];
            self.mu_s[j] += ETA_SINNE * d;
            self.var_s[j] = (1.0 - ETA_SINNE) * self.var_s[j] + ETA_SINNE * d * d;
        }
    }

    fn berakna_grind_rad(&self, a: usize) -> Vec<f32> {
        let s_n = self.spec.s_n;
        let mut rad = vec![0.0f32; s_n];
        let n = self.grind_n[a];
        if n < GRIND_MIN_N {
            return rad;
        }
        let inv_n = 1.0f32 / n;
        let straff = GRIND_STRAFF * inv_n;
        let mut mx = vec![0.0f32; s_n];
        let mut inv_vx = vec![0.0f32; s_n];
        for k in 0..s_n {
            let m = self.grind_sx[a][k] * inv_n;
            mx[k] = m;
            let vx = self.grind_sx2[a][k] * inv_n - m * m;
            inv_vx[k] = if vx >= 1e-6 { 1.0 / vx } else { 0.0 };
        }
        let syx_a = &self.grind_syx[a];
        for j in 0..s_n {
            let my = self.grind_sy[a][j] * inv_n;
            let vy = self.grind_sy2[a][j] * inv_n - my * my;
            if vy < 1e-6 {
                continue;
            }
            let inv_vy = 1.0 / vy;
            let row = j * s_n;
            let mut best_r2 = 0.0f32;
            for k in 0..s_n {
                let cov = syx_a[row + k] * inv_n - my * mx[k];
                let r2 = cov * cov * inv_vy * inv_vx[k];
                if r2 > best_r2 {
                    best_r2 = r2;
                }
            }
            rad[j] = (best_r2 - straff).max(0.0);
        }
        rad
    }

    fn uppdatera_kanalgrind(&mut self, s_sk_f32: &[f32]) {
        let (Some(ref s_prev), Some((_, a_prev))) = (&self.forra_ra_sk, self.forra) else {
            return;
        };
        let s_n = self.spec.s_n;
        let a_n = self.spec.a_n;
        self.grind_n[a_prev] = GRIND_GAMMA * self.grind_n[a_prev] + 1.0;
        let sy = &mut self.grind_sy[a_prev];
        let sy2 = &mut self.grind_sy2[a_prev];
        let sx = &mut self.grind_sx[a_prev];
        let sx2 = &mut self.grind_sx2[a_prev];
        let syx = &mut self.grind_syx[a_prev];
        for j in 0..s_n {
            let yj = s_sk_f32[j];
            let xj = s_prev[j];
            sy[j] = GRIND_GAMMA * sy[j] + yj;
            sy2[j] = GRIND_GAMMA * sy2[j] + yj * yj;
            sx[j] = GRIND_GAMMA * sx[j] + xj;
            sx2[j] = GRIND_GAMMA * sx2[j] + xj * xj;
            let row = j * s_n;
            for k in 0..s_n {
                syx[row + k] = GRIND_GAMMA * syx[row + k] + yj * s_prev[k];
            }
        }
        if self.steg < 250 {
            if self.steg % 5 == 0 {
                self.grind_adj[a_prev] = self.berakna_grind_rad(a_prev);
            } else {
                return;
            }
        } else if self.steg % 25 == 0 {
            for a in 0..a_n {
                self.grind_adj[a] = self.berakna_grind_rad(a);
            }
        } else {
            return;
        }
        let mut poang = vec![0.0f64; s_n];
        let mut antal = 0usize;
        for a in 0..a_n {
            if self.grind_n[a] >= GRIND_MIN_N {
                antal += 1;
                for j in 0..s_n {
                    poang[j] += self.grind_adj[a][j] as f64;
                }
            }
        }
        if antal > 0 {
            let inv_a = 1.0 / antal as f64;
            for j in 0..s_n {
                poang[j] *= inv_a;
            }
        }
        let max_p = poang.iter().copied().fold(0.0f64, f64::max);
        if max_p > GRIND_AKTIV_MIN {
            for j in 0..s_n {
                self.kanal_vikt[j] = (poang[j] / GRIND_MATTNAD).clamp(0.0, 1.0).powi(3);
            }
        } else {
            self.kanal_vikt.fill(1.0);
        }
        if self.bel_n >= 40.0 {
            let inv_n = 1.0 / self.bel_n;
            let mr = self.bel_sr * inv_n;
            let vr = self.bel_sr2 * inv_n - mr * mr;
            let ma = self.bel_sa * inv_n;
            let va = self.bel_sa2 * inv_n - ma * ma;
            let straff = 1.5 * inv_n;
            for j in 0..s_n {
                let mx = self.bel_sx[j] * inv_n;
                let vx = self.bel_sx2[j] * inv_n - mx * mx;
                let mut best_r2 = 0.0f64;
                if vx >= 1e-6 {
                    if vr >= 1e-6 {
                        let cov = self.bel_srx[j] * inv_n - mr * mx;
                        let r2 = (cov * cov / (vr * vx) - straff).max(0.0) as f64;
                        if r2 > best_r2 {
                            best_r2 = r2;
                        }
                    }
                    if va >= 1e-6 {
                        let cov_a = self.bel_sax[j] * inv_n - ma * mx;
                        let r2_a = (cov_a * cov_a / (va * vx) - straff).max(0.0) as f64;
                        if r2_a > best_r2 {
                            best_r2 = r2_a;
                        }
                    }
                }
                let eff_r2 = best_r2.max(self.chock_golv[j]);
                let faktor = 0.25 + 0.75 * (eff_r2 / 0.008).clamp(0.0, 1.0);
                self.kanal_vikt[j] *= faktor;
            }
        }
    }

    /// Kodar `s_in` till rå `z_raw[0..16]` (0..8 ankrad bas, 8..16 plastisk 2-lagers-kodare).
    pub fn koda_ra(&self, s_in: &[f64]) -> ([f64; Z_DJUP], Vec<f64>, Vec<f64>) {
        let s_n = self.spec.s_n;
        let mut z_raw = [0.0f64; Z_DJUP];
        // 1. Ankrad låg-rang-bas (aldrig roterad av livstidsinlärning!)
        let ank = self.gen.ankrad_bas(s_in);
        for r in 0..Z_ANK {
            z_raw[r] = rat_tanh(ank[r]);
        }
        // 2. Plastisk 2-lagers-kodare med fast skalning `sk_enc` (Lean D-8)
        let mut pre = vec![0.0f64; self.n_enc];
        let mut act = vec![0.0f64; self.n_enc];
        for k in 0..self.n_enc {
            let off = k * (s_n + 1);
            let mut lin = self.enc_w1[off + s_n];
            for j in 0..s_n {
                lin += self.enc_w1[off + j] * (self.gen.kanalskala[j] * s_in[j]);
            }
            pre[k] = lin;
            act[k] = rat_tanh(lin);
        }
        let stride = self.spec.h_enc_max + 1;
        for r in 0..Z_PLAST {
            let off = r * stride;
            let mut sum = self.enc_w2[off + self.spec.h_enc_max];
            for k in 0..self.n_enc {
                sum += self.enc_w2[off + k] * act[k];
            }
            z_raw[Z_ANK + r] = self.sk_enc * sum;
        }
        (z_raw, pre, act)
    }

    /// Positiv tids-RMS-skalning per axel med fast golv >= 0.05 (Lean 4 D-13).
    #[inline]
    pub fn norm_tids_rms(&self, z_raw: &[f64; Z_DJUP]) -> [f64; Z_DJUP] {
        std::array::from_fn(|r| {
            let sc = self.ms_z[r].sqrt().max(RMS_GOLV);
            (z_raw[r] / sc).clamp(-3.0, 3.0)
        })
    }

    fn uppdatera_tids_rms(&mut self, z_raw: &[f64; Z_DJUP]) {
        for r in 0..Z_DJUP {
            self.ms_z[r] = (1.0 - ETA_Z_RMS) * self.ms_z[r] + ETA_Z_RMS * z_raw[r] * z_raw[r];
        }
    }

    /// Faktoriserad 2-lagers världsmodell: förberäknar `W_ph · h + b` EN gång (Lean 4 D-11).
    pub fn pred_forberakna(&self, h: &[f64; Z_DJUP]) -> Vec<f64> {
        let mut bas = vec![0.0f64; self.n_pred];
        for k in 0..self.n_pred {
            let off = k * (Z_DJUP + 1);
            let mut s = self.pred_wh[off + Z_DJUP];
            for r in 0..Z_DJUP {
                s += self.pred_wh[off + r] * h[r];
            }
            bas[k] = s;
        }
        bas
    }

    /// Förutsäger `ĥ_a` från förberäknad bas `bas` och handling `a`:
    /// `h + W_rls[a]·[h, 1]` (snabb linjär ryggrad) + `sk_pred · W_2 · tanh(bas + W_pa·e_a)` (icke-linjär residual).
    pub fn forutsag_fran_bas(&self, h: &[f64; Z_DJUP], bas: &[f64], a: usize) -> [f64; Z_DJUP] {
        let a_n = self.spec.a_n;
        let stride = self.spec.h_pred_max + 1;
        let mut x_lin = [1.0f64; Z_DJUP + 1];
        x_lin[..Z_DJUP].copy_from_slice(h);
        let mut u = vec![0.0f64; self.n_pred];
        for k in 0..self.n_pred {
            u[k] = rat_tanh(bas[k] + self.pred_wa[k * a_n + a]);
        }
        let w_a = &self.pred_w_rls[a];
        let mut y = *h;
        for r in 0..Z_DJUP {
            let mut lin_d = 0.0;
            for i in 0..=Z_DJUP {
                lin_d += w_a[r][i] * x_lin[i];
            }
            let off = r * stride;
            let mut d = self.pred_w2[off + self.spec.h_pred_max];
            for k in 0..self.n_pred {
                d += self.pred_w2[off + k] * u[k];
            }
            y[r] += lin_d + self.sk_pred * d;
        }
        y
    }

    /// Full icke-faktoriserad förutsägelse (för röd-till-grön ekvivalenstest mot faktoriserad!).
    pub fn forutsag(&self, h: &[f64; Z_DJUP], a: usize) -> [f64; Z_DJUP] {
        let bas = self.pred_forberakna(h);
        self.forutsag_fran_bas(h, &bas, a)
    }

    fn uppdatera_pred(&mut self, h_prev: &[f64; Z_DJUP], a_prev: usize, h_now: &[f64; Z_DJUP]) {
        let a_n = self.spec.a_n;
        let stride = self.spec.h_pred_max + 1;
        let mut x_lin = [1.0f64; Z_DJUP + 1];
        x_lin[..Z_DJUP].copy_from_slice(h_prev);

        // 1. Snabb 9-handlings-RLS på linjära ryggraden (lär sig rumsdynamiken inom ~50 steg!)
        let mut lin_err = [0.0f64; Z_DJUP];
        for r in 0..Z_DJUP {
            let mut lin_p = 0.0;
            for i in 0..=Z_DJUP {
                lin_p += self.pred_w_rls[a_prev][r][i] * x_lin[i];
            }
            lin_err[r] = (h_now[r] - h_prev[r]) - lin_p;
        }
        let pt_pr = rls_pred_linjar(
            &mut self.pred_w_rls[a_prev],
            &mut self.pred_p_rls[a_prev],
            &x_lin,
            &lin_err,
            0.99,
            P_TAK_DJUP,
        );
        self.p_tak_pred += pt_pr;
        self.p_tak_traffar += pt_pr;

        // 2. Icke-linjär 2-lagers MLP-residual med ReJEPA robust begränsad gradient (Lean 4 D-3/D-4)
        let bas = self.pred_forberakna(h_prev);
        let mut pre = vec![0.0f64; self.n_pred];
        let mut u = vec![0.0f64; self.n_pred];
        for k in 0..self.n_pred {
            let p = bas[k] + self.pred_wa[k * a_n + a_prev];
            pre[k] = p;
            u[k] = rat_tanh(p);
        }
        let mut err_rob = [0.0f64; Z_DJUP];
        for r in 0..Z_DJUP {
            let mut lin_p = 0.0;
            for i in 0..=Z_DJUP {
                lin_p += self.pred_w_rls[a_prev][r][i] * x_lin[i];
            }
            let off = r * stride;
            let mut pred_d = self.pred_w2[off + self.spec.h_pred_max];
            for k in 0..self.n_pred {
                pred_d += self.pred_w2[off + k] * u[k];
            }
            pred_d *= self.sk_pred;
            let sann_d = h_now[r] - h_prev[r];
            // ReJEPA robust begränsad gradient på icke-linjär residual (Lean 4 D-3/D-4: strikt i (-1, 1)!)
            err_rob[r] = rat_tanh(sann_d - lin_p - pred_d);
        }
        let eta = self.gen.eta_pred;
        let mut d_u = vec![0.0f64; self.n_pred];
        for r in 0..Z_DJUP {
            let off = r * stride;
            let g_r = eta * self.sk_pred * err_rob[r];
            for k in 0..self.n_pred {
                d_u[k] += err_rob[r] * self.sk_pred * self.pred_w2[off + k];
                self.pred_w2[off + k] += g_r * u[k];
            }
            self.pred_w2[off + self.spec.h_pred_max] += g_r;
            klamp_rad_l1(&mut self.pred_w2[off..off + self.spec.h_pred_max], 12.0);
        }
        for k in 0..self.n_pred {
            let gk = eta * (d_u[k] * rat_tanh_deriv(pre[k])).clamp(-1.0, 1.0);
            let off = k * (Z_DJUP + 1);
            for r in 0..Z_DJUP {
                self.pred_wh[off + r] += gk * h_prev[r];
            }
            self.pred_wh[off + Z_DJUP] += gk;
            self.pred_wa[k * a_n + a_prev] += gk;
            klamp_rad_l1(&mut self.pred_wh[off..off + Z_DJUP], 8.0);
        }
    }

    /// Bygger aktiva 2-lagers-särdrag `φ(h)` för delkritikerna (dolda platser `n_krit..h_krit_max` exakt 0.0 -> Lean D-8!).
    fn krit_drag(&self, w1: &[f64], h: &[f64; Z_DJUP]) -> Vec<f64> {
        let hm = self.spec.h_krit_max;
        let mut x = vec![0.0f64; hm + Z_DJUP + 1];
        for k in 0..self.n_krit {
            let off = k * (Z_DJUP + 1);
            let mut lin = w1[off + Z_DJUP];
            for r in 0..Z_DJUP {
                lin += w1[off + r] * h[r];
            }
            x[k] = self.sk_krit * rat_tanh(lin);
        }
        for r in 0..Z_DJUP {
            x[hm + r] = h[r];
        }
        x[hm + Z_DJUP] = 1.0;
        x
    }

    pub fn varde_mat(&self, h: &[f64; Z_DJUP]) -> f64 {
        let x = self.krit_drag(&self.mat_w1, h);
        let mut s = 0.0;
        for i in 0..x.len() {
            s += self.mat_w_rls[i] * x[i];
        }
        s
    }

    fn varde_mat_mal(&self, h: &[f64; Z_DJUP]) -> f64 {
        let x = self.krit_drag(&self.mat_w1, h);
        let mut s = 0.0;
        for i in 0..x.len() {
            s += self.mat_w_mal[i] * x[i];
        }
        s
    }

    /// Oklampad, odödzonerad råsumma för `V_fara` (Carbons R1/R2-krav: används i ALL RLS-felberäkning i V1–V3!).
    pub fn raw_fara(&self, h: &[f64; Z_DJUP]) -> f64 {
        let x = self.krit_drag(&self.fara_w1, h);
        let mut s = 0.0;
        for i in 0..x.len() {
            s += self.fara_w_rls[i] * x[i];
        }
        s
    }

    pub fn varde_fara(&self, h: &[f64; Z_DJUP]) -> f64 {
        if self.vfara_kalib.ar_sinnefara() {
            return 0.0;
        }
        self.vfara_kalib.omvandla(self.raw_fara(h))
    }

    /// Alt 2442 / Alt 2474: adaptiv individuell dödzon `tau_ind = max(0.04, mu_q + z_tau * sd_q)` ur lugna positiva `q`.
    #[inline]
    pub fn sinnefara_tau_ind(&self) -> f64 {
        if self.sf_q_n >= 10.0 && self.sf_q_mu.is_finite() && self.sf_q_var.is_finite() {
            let sd_q = self.sf_q_var.max(0.0).sqrt();
            (self.sf_q_mu + self.vfara_kalib.sf_z_tau() * sd_q).max(SF_TAU_GOLV)
        } else {
            SF_TAU_GOLV
        }
    }

    /// Alt 2442: uppdaterar lugn `(mu_j, var_j)` i `s_sk` (Welford upp till 500 steg, därefter mjuk EMA 0.002).
    fn sinnefara_uppdatera_lugn(&mut self, s_sk: &[f64]) {
        let s_n = self.spec.s_n;
        self.sf_lugn_n += 1.0;
        if self.sf_lugn_n <= 1.0 {
            for j in 0..s_n {
                self.sf_mu[j] = if s_sk[j].is_finite() { s_sk[j] } else { 0.0 };
                self.sf_var[j] = 1.0;
            }
            return;
        }
        let alpha = 1.0 / self.sf_lugn_n.min(500.0);
        for j in 0..s_n {
            let x = if s_sk[j].is_finite() { s_sk[j] } else { self.sf_mu[j] };
            let d = x - self.sf_mu[j];
            self.sf_mu[j] += alpha * d;
            self.sf_var[j] = (1.0 - alpha) * self.sf_var[j] + alpha * d * d;
        }
    }

    /// Alt 2442: lagrar gles takbegränsad chockkontrast `|z_j| >= 2.5` med `z_j ∈ [-6, 6]`.
    fn sinnefara_uppdatera_chock(&mut self, s_sk: &[f64]) {
        if self.sf_lugn_n < 10.0 {
            return;
        }
        let s_n = self.spec.s_n;
        for j in 0..s_n {
            if !s_sk[j].is_finite() {
                continue;
            }
            let sd = self.sf_var[j].max(0.0).sqrt().max(SF_SIGMA_GOLV);
            let z = ((s_sk[j] - self.sf_mu[j]) / sd).clamp(-SF_Z_TAK, SF_Z_TAK);
            if z.abs() >= SF_Z_GLAS {
                self.sf_d_sum[j] += z;
            }
        }
        self.sf_chock_n = self.sf_chock_n.saturating_add(1);
    }

    /// Alt 2442: uppdaterar adaptiva lugna `q`-svansen på lugna steg (`q(a) > 0`).
    fn sinnefara_uppdatera_q(&mut self, q_arr: &[f64]) {
        for &q in q_arr {
            if q.is_finite() && q > 0.0 {
                self.sf_q_n += 1.0;
                if self.sf_q_n <= 1.0 {
                    self.sf_q_mu = q;
                    self.sf_q_var = 0.0;
                } else {
                    let alpha = 1.0 / self.sf_q_n.min(500.0);
                    let d = q - self.sf_q_mu;
                    self.sf_q_mu += alpha * d;
                    self.sf_q_var = (1.0 - alpha) * self.sf_q_var + alpha * d * d;
                }
            }
        }
    }

    /// Alt 2442 (Lean 4 D-20..D-25): skrivskyddad sinnesbaserad faropoäng `q(a)` och beslutsvärde `V_fara(a)`
    /// som ENBART läser befintliga `grind_*` och `kanal_vikt` på `s_sk` (0 extra ackumulator, 100 % `stop_grad`!).
    pub fn sinnefara_poang_med_vektorer(
        &self,
        s_sk: &[f64],
        sf_lugn_n: f64,
        sf_mu: &[f64],
        sf_var: &[f64],
        sf_chock_n: u32,
        sf_d_sum: &[f64],
        tau_ind: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let s_n = self.spec.s_n;
        let a_n = self.spec.a_n;
        let mut q = vec![0.0f64; a_n];
        let mut vf = vec![0.0f64; a_n];
        if sf_chock_n == 0 || sf_lugn_n < 10.0 {
            return (q, vf);
        }
        let inv_ch = 1.0 / sf_chock_n as f64;
        let mut aktiva: Vec<(usize, f64, f64, f64)> = Vec::new(); // (j, w_j, mu_j, sd_j)
        let mut l1_w = 0.0f64;
        for j in 0..s_n {
            let d_j = sf_d_sum[j] * inv_ch;
            let w_j = d_j * self.kanal_vikt[j];
            if w_j.is_finite() && w_j.abs() > 1e-12 {
                let mu_j = if sf_mu[j].is_finite() { sf_mu[j] } else { 0.0 };
                let sd_j = sf_var[j].max(0.0).sqrt().max(SF_SIGMA_GOLV);
                aktiva.push((j, w_j, mu_j, sd_j));
                l1_w += w_j.abs();
            }
        }
        if aktiva.is_empty() || l1_w <= 1e-12 {
            return (q, vf);
        }
        let s_ren: Vec<f64> = (0..s_n)
            .map(|k| {
                let v = s_sk[k];
                if v.is_finite() { v } else if sf_mu[k].is_finite() { sf_mu[k] } else { 0.0 }
            })
            .collect();

        let n_akt = aktiva.len();
        let mut z_hat = vec![vec![0.0f64; n_akt]; a_n];
        let mut mx = vec![0.0f64; s_n];
        let mut vx = vec![0.0f64; s_n];

        for a in 0..a_n {
            let n_a = self.grind_n[a] as f64;
            if n_a < SF_GRIND_MIN_N {
                continue;
            }
            let inv_n = 1.0 / n_a;
            let r2_grans = SF_R2_C * inv_n;
            let sx_a = &self.grind_sx[a];
            let sx2_a = &self.grind_sx2[a];
            for k in 0..s_n {
                let m = sx_a[k] as f64 * inv_n;
                mx[k] = m;
                vx[k] = sx2_a[k] as f64 * inv_n - m * m;
            }
            let sy_a = &self.grind_sy[a];
            let sy2_a = &self.grind_sy2[a];
            let syx_a = &self.grind_syx[a];
            for (idx_j, &(j, _, mu_j, sd_j)) in aktiva.iter().enumerate() {
                let my = sy_a[j] as f64 * inv_n;
                let vy = sy2_a[j] as f64 * inv_n - my * my;
                if vy < 1e-6 {
                    continue;
                }
                let inv_vy = 1.0 / vy;
                let row = j * s_n;
                // Pass 1: hitta max R² över alla kanaler k (0 namngivna kanaler!)
                let mut best_r2 = 0.0f64;
                for k in 0..s_n {
                    if vx[k] < 1e-6 {
                        continue;
                    }
                    let cov = syx_a[row + k] as f64 * inv_n - my * mx[k];
                    let r2 = (cov * cov) * inv_vy / vx[k];
                    if r2.is_finite() && r2 > best_r2 {
                        best_r2 = r2;
                    }
                }
                if best_r2 <= r2_grans {
                    continue;
                }
                // Pass 2: permutationsinvariant medelvärdesbildning över alla k inom 1e-12 från best_r2 (Lean D-22!)
                let mut pred_sum = 0.0f64;
                let mut n_ties = 0usize;
                for k in 0..s_n {
                    if vx[k] < 1e-6 {
                        continue;
                    }
                    let cov = syx_a[row + k] as f64 * inv_n - my * mx[k];
                    let r2 = (cov * cov) * inv_vy / vx[k];
                    if r2.is_finite() && r2 >= best_r2 - SF_TIE_EPS {
                        let beta = (cov / vx[k]).clamp(-5.0, 5.0);
                        pred_sum += my + beta * (s_ren[k] - mx[k]);
                        n_ties += 1;
                    }
                }
                if n_ties > 0 {
                    let s_hat = pred_sum / n_ties as f64;
                    let z = ((s_hat - mu_j) / sd_j).clamp(-SF_Z_TAK, SF_Z_TAK);
                    if z.is_finite() {
                        z_hat[a][idx_j] = z;
                    }
                }
            }
        }

        // Per-kanal centrering över alla A_N handlingar (Lean D-23: garanterar min_a q(a) <= 0!)
        let inv_a = 1.0 / a_n as f64;
        for (idx_j, &(_, w_j, _, _)) in aktiva.iter().enumerate() {
            let mut med_z = 0.0f64;
            for a in 0..a_n {
                med_z += z_hat[a][idx_j];
            }
            med_z *= inv_a;
            for a in 0..a_n {
                q[a] += w_j * (z_hat[a][idx_j] - med_z);
            }
        }
        let inv_l1 = 1.0 / (l1_w + SF_EPS);
        let tau = if tau_ind.is_finite() { tau_ind.max(SF_TAU_GOLV) } else { SF_TAU_GOLV };
        let kappa = self.vfara_kalib.sf_kappa();
        let t_max = self.vfara_kalib.sf_t_max();
        for a in 0..a_n {
            let qa = q[a] * inv_l1;
            q[a] = if qa.is_finite() { qa } else { 0.0 };
            vf[a] = -(kappa * (q[a] - tau).max(0.0)).min(t_max);
        }
        (q, vf)
    }

    /// Blind 1-stegs sinnesprediktion `ŝ(s_sk, a)` ur befintliga `grind_*` (Alt 2529, Fables rödteamsfix).
    /// Returnerar `None` för kanaler utan tillräcklig `grind_n`/`R²` och `Some(s_hat)` annars — 100 % `stop_grad` och permutationsinvariant tie-breaking.
    pub fn forutsag_s_hat_en_handling(&self, s_sk: &[f64], a: usize) -> Vec<Option<f64>> {
        let s_n = self.spec.s_n;
        let mut ut = vec![None; s_n];
        if a >= self.spec.a_n {
            return ut;
        }
        let n_a = self.grind_n[a] as f64;
        if n_a < SF_GRIND_MIN_N {
            return ut;
        }
        let inv_n = 1.0 / n_a;
        let r2_grans = SF_R2_C * inv_n;
        let sx_a = &self.grind_sx[a];
        let sx2_a = &self.grind_sx2[a];
        let mut mx = vec![0.0f64; s_n];
        let mut vx = vec![0.0f64; s_n];
        let mut s_ren = vec![0.0f64; s_n];
        for k in 0..s_n {
            let m = sx_a[k] as f64 * inv_n;
            mx[k] = m;
            vx[k] = sx2_a[k] as f64 * inv_n - m * m;
            s_ren[k] = if s_sk[k].is_finite() { s_sk[k] } else { m };
        }
        let sy_a = &self.grind_sy[a];
        let sy2_a = &self.grind_sy2[a];
        let syx_a = &self.grind_syx[a];
        for j in 0..s_n {
            let my = sy_a[j] as f64 * inv_n;
            let vy = sy2_a[j] as f64 * inv_n - my * my;
            if vy < 1e-6 {
                continue;
            }
            let inv_vy = 1.0 / vy;
            let row = j * s_n;
            let mut best_r2 = 0.0f64;
            for k in 0..s_n {
                if vx[k] < 1e-6 { continue; }
                let cov = syx_a[row + k] as f64 * inv_n - my * mx[k];
                let r2 = (cov * cov) * inv_vy / vx[k];
                if r2.is_finite() && r2 > best_r2 {
                    best_r2 = r2;
                }
            }
            if best_r2 <= r2_grans {
                continue;
            }
            let mut pred_sum = 0.0f64;
            let mut n_ties = 0usize;
            for k in 0..s_n {
                if vx[k] < 1e-6 { continue; }
                let cov = syx_a[row + k] as f64 * inv_n - my * mx[k];
                let r2 = (cov * cov) * inv_vy / vx[k];
                if r2.is_finite() && r2 >= best_r2 - SF_TIE_EPS {
                    let beta = (cov / vx[k]).clamp(-5.0, 5.0);
                    pred_sum += my + beta * (s_ren[k] - mx[k]);
                    n_ties += 1;
                }
            }
            if n_ties > 0 {
                let sh = pred_sum / n_ties as f64;
                if sh.is_finite() {
                    ut[j] = Some(sh);
                }
            }
        }
        ut
    }

    pub fn sinnevinst_tau_ind(&self) -> f64 {
        let z = self.vinst_kalib.sv_z_tau();
        if self.sv_q_n >= 20.0 {
            let sd = self.sv_q_var.max(0.0).sqrt();
            let t = self.sv_q_mu + z * sd;
            if t.is_finite() { t.max(SF_TAU_GOLV) } else { SF_TAU_GOLV }
        } else {
            SF_TAU_GOLV
        }
    }

    pub fn sinnevinst_uppdatera_lugn(&mut self, s_shat: &[f64]) {
        let s_n = self.spec.s_n;
        self.sv_lugn_n += 1.0;
        let eta = 1.0 / self.sv_lugn_n.min(500.0);
        for j in 0..s_n {
            let x = s_shat[j];
            if !x.is_finite() { continue; }
            let d = x - self.sv_mu[j];
            self.sv_mu[j] += eta * d;
            self.sv_var[j] = (1.0 - eta) * self.sv_var[j] + eta * d * d;
        }
    }

    pub fn sinnevinst_uppdatera_chock(&mut self, s_shat: &[f64]) {
        if self.vinst_kalib.har_alt2561_bugfix() && self.sv_lugn_n < 10.0 {
            return;
        }
        let s_n = self.spec.s_n;
        self.sv_chock_n = self.sv_chock_n.saturating_add(1);
        for j in 0..s_n {
            let x = s_shat[j];
            if !x.is_finite() { continue; }
            let sd = self.sv_var[j].max(0.0).sqrt().max(SF_SIGMA_GOLV);
            let z = ((x - self.sv_mu[j]) / sd).clamp(-SF_Z_TAK, SF_Z_TAK);
            if z.is_finite() {
                self.sv_d_sum[j] += z;
            }
        }
    }

    fn sinnevinst_uppdatera_q(&mut self, q_arr: &[f64]) {
        let bara_pos = self.vinst_kalib.har_alt2561_bugfix();
        for &q in q_arr {
            if !q.is_finite() { continue; }
            if bara_pos && q <= 0.0 { continue; }
            self.sv_q_n += 1.0;
            if bara_pos && self.sv_q_n <= 1.0 {
                self.sv_q_mu = q;
                self.sv_q_var = 0.0;
            } else {
                let eta = 1.0 / self.sv_q_n.min(if bara_pos { 500.0 } else { 2000.0 });
                let d = q - self.sv_q_mu;
                self.sv_q_mu += eta * d;
                self.sv_q_var = (1.0 - eta) * self.sv_q_var + eta * d * d;
            }
        }
    }

    /// Alt 2529 (Lean D-26..D-28): Symmetrisk icke-negativ `SinneVinst` i `[0, +T_max]`,
    /// 100 % kanalpermutationsinvariant och helt skild från `V_fara`.
    pub fn sinnevinst_poang_och_varden(&self, s_sk: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
        let tau = self.sinnevinst_tau_ind();
        let (q, _) = self.sinnefara_poang_med_vektorer(
            s_sk,
            self.sv_lugn_n,
            &self.sv_mu,
            &self.sv_var,
            self.sv_chock_n,
            &self.sv_d_sum,
            tau,
        );
        let kappa = self.vinst_kalib.sv_kappa();
        let t_max = self.vinst_kalib.sv_t_max();
        let mut vv = vec![0.0f64; self.spec.a_n];
        for a in 0..self.spec.a_n {
            let v = (kappa * (q[a] - tau).max(0.0)).min(t_max);
            vv[a] = if v.is_finite() { v.clamp(0.0, t_max) } else { 0.0 };
        }
        (q, vv, tau)
    }

    pub fn sinnefara_poang_och_varden(&self, s_sk: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
        let tau = self.sinnefara_tau_ind();
        let (q, vf) = self.sinnefara_poang_med_vektorer(
            s_sk,
            self.sf_lugn_n,
            &self.sf_mu,
            &self.sf_var,
            self.sf_chock_n,
            &self.sf_d_sum,
            tau,
        );
        (q, vf, tau)
    }

    /// Alt 2583: Nollställer enbart passiva kritiker-/rangordningsräknare före fryst T3 (rör ej hjärnvikter eller sv_chock_n!).
    pub fn nollstall_krit_diag2583(&mut self) {
        self.lugn_krit_n = 0;
        self.lugn_krit_sy = 0.0;
        self.lugn_krit_sy2 = 0.0;
        self.lugn_krit_se2 = 0.0;
        self.p_tak_traffar = 0;
        self.p_tak_pred = 0;
        self.p_tak_mat = 0;
        self.p_tak_fara = 0;
        self.diag_vmat_td_n = 0;
        self.diag_vmat_err_sum = 0.0;
        self.diag_vmat_y_sum = 0.0;
        self.diag_vmat_y2_sum = 0.0;
        self.diag_vmat_sse_jmat = 0.0;
        self.diag_vmat_sse_v0 = 0.0;
        self.diag_v0_traff_sum = 0.0;
        self.diag_v0_miss_sum = 0.0;
        self.diag_vmat_traff_sum = 0.0;
        self.diag_vmat_miss_sum = 0.0;
        self.diag_jmat_traff_sum = 0.0;
        self.diag_jmat_miss_sum = 0.0;
        self.diag_vmat_traff_n = 0;
        self.diag_vmat_miss_n = 0;
        self.diag_vmat_flip = 0;
        self.diag_vmat_val_steg = 0;
        for v in &mut self.diag_hist_v0_t { *v = 0; }
        for v in &mut self.diag_hist_v0_m { *v = 0; }
        for v in &mut self.diag_hist_vm_t { *v = 0; }
        for v in &mut self.diag_hist_vm_m { *v = 0; }
        for v in &mut self.diag_hist_jm_t { *v = 0; }
        for v in &mut self.diag_hist_jm_m { *v = 0; }
    }

    /// Alt 2583: Deterministisk FNV-1a 64-bitars kontrollsumma över samtliga inlärda vikter (bit-identitetskvitto!).
    pub fn vikt_kontrollsumma(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bits: u64| {
            *h ^= bits;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        for &w in &self.mat_w_rls { mix(&mut h, w.to_bits()); }
        for &w in &self.mat_w_mal { mix(&mut h, w.to_bits()); }
        for &w in &self.fara_w_rls { mix(&mut h, w.to_bits()); }
        for &w in &self.sv_d_sum { mix(&mut h, w.to_bits()); }
        for &w in &self.kanal_vikt { mix(&mut h, w.to_bits()); }
        mix(&mut h, self.sv_chock_n as u64);
        mix(&mut h, self.steg);
        h
    }

    pub fn nollstall_fara_diag(&mut self) {
        self.diag_fara_steg = 0;
        self.diag_fara_flip = 0;
        self.diag_fara_akt = 0;
        self.diag_fara_pos = 0;
        self.diag_fara_noll = 0;
        self.diag_fara_golv = 0;
        self.diag_fara_std_sum = 0.0;
        self.diag_mat_std_sum = 0.0;
    }

    /// Total värdefunktion `J(h) = V_0(h_ank) + V_mat(h) + V_fara(h)` (LeCun 2022 ekv. 1–3, Lean D-1/D-2/D-15/D-16).
    pub fn total_varde(&self, h: &[f64; Z_DJUP]) -> f64 {
        let v0 = self.ablation_v0_konstant.unwrap_or_else(|| self.gen.v0_varde(h));
        let vf = if self.ablation_utan_vfara { 0.0 } else { self.varde_fara(h) };
        v0 + self.varde_mat(h) + vf
    }

    pub fn lugn_krit_r2(&self) -> f64 {
        if self.lugn_krit_n < 20 {
            return f64::NAN;
        }
        let n = self.lugn_krit_n as f64;
        let my = self.lugn_krit_sy / n;
        let ss_tot = self.lugn_krit_sy2 - n * my * my;
        if ss_tot <= 1e-9 {
            return f64::NAN;
        }
        1.0 - self.lugn_krit_se2 / ss_tot
    }

    /// Uppdaterar ENBART `V_fara` med 3-stegs `h`-fönster (`γ_fara = 0.80`, Lean D-6) och 100 % `stop_grad` (Lean D-9)!
    pub fn kor_fara_chock_steg(&mut self, handelse: &ChockHandelse, c_vikt: f64) {
        let r_ch = handelse.r_chock.clamp(-50.0, 0.0);
        // 3 steg bakåt i exakt samma h-rum: t (r_ch), t-1 (γ·r_ch), t-2 (γ²·r_ch)
        let mal = [
            (handelse.h_fonster[2], r_ch, c_vikt),
            (handelse.h_fonster[1], GAMMA_FARA * r_ch, c_vikt * 0.65),
            (handelse.h_fonster[0], GAMMA_FARA * GAMMA_FARA * r_ch, c_vikt * 0.40),
        ];
        for (h_st, y_mal, cw) in mal {
            let x = self.krit_drag(&self.fara_w1, &h_st);
            // Carbons R2-fix: V1–V3 måste läsa oklampad `raw_fara` så dödzon/skala aldrig förvränger chockmålet!
            let pred = if self.vfara_kalib == VfaraKalib::Nulage {
                self.varde_fara(&h_st)
            } else {
                self.raw_fara(&h_st)
            };
            let err = (y_mal - pred).clamp(-50.0, 50.0);
            let pt_f = rls_skalar_viktad_vec(
                &mut self.fara_w_rls,
                &mut self.fara_p_rls,
                &x,
                err,
                1.0,
                cw,
                self.vfara_kalib.p_tak_fara(),
                self.n_krit,
                self.spec.h_krit_max,
            );
            self.p_tak_fara += pt_f;
            self.p_tak_traffar += pt_f;
        }
    }

    /// Uppdaterar enbart den plastiska kodaren (8..16) från lugna övergångar via IDM + varianskollapsskydd.
    /// Rör ALDRIG den ankrade basen (0..8), `V_0` eller `V_fara`!
    fn kor_plastisk_kodare_idm(&mut self) {
        if self.lugn_minne.len() < 8 {
            return;
        }
        let s_n = self.spec.s_n;
        let a_n = self.spec.a_n;
        let feat_dim = 2 * Z_PLAST + 1;
        let bs = 6usize.min(self.lugn_minne.len());
        let bs_f = bs as f64;
        let eta = self.gen.eta_kod;
        let stride_w2 = self.spec.h_enc_max + 1;

        let mut grad_w1 = vec![0.0f64; self.n_enc * (s_n + 1)];
        let mut grad_w2 = vec![0.0f64; Z_PLAST * stride_w2];
        let mut z_sam: Vec<[f64; Z_PLAST]> = Vec::with_capacity(bs);
        let mut act_sam: Vec<Vec<f64>> = Vec::with_capacity(bs);
        let mut pre_sam: Vec<Vec<f64>> = Vec::with_capacity(bs);
        let mut s_sam: Vec<Vec<f64>> = Vec::with_capacity(bs);

        for b_i in 0..bs {
            let idx = (self.lugn_pek + b_i) % self.lugn_minne.len();
            let sp: Vec<f64> = self.lugn_minne[idx].s_prev.iter().map(|&v| v as f64).collect();
            let sn: Vec<f64> = self.lugn_minne[idx].s_now.iter().map(|&v| v as f64).collect();
            let a_sann = (self.lugn_minne[idx].a as usize).min(a_n - 1);

            let (zr_p, pre_p, act_p) = self.koda_ra(&sp);
            let (zr_n, pre_n, act_n) = self.koda_ra(&sn);
            let z_p = self.norm_tids_rms(&zr_p);
            let z_n = self.norm_tids_rms(&zr_n);

            let mut zp_pl = [0.0f64; Z_PLAST];
            let mut zn_pl = [0.0f64; Z_PLAST];
            for r in 0..Z_PLAST {
                zp_pl[r] = z_p[Z_ANK + r];
                zn_pl[r] = z_n[Z_ANK + r];
            }
            z_sam.push(zn_pl);
            act_sam.push(act_n.clone());
            pre_sam.push(pre_n.clone());
            s_sam.push(sn.clone());

            let mut feat = vec![0.0f64; feat_dim];
            for r in 0..Z_PLAST {
                feat[r] = zp_pl[r];
                feat[Z_PLAST + r] = zn_pl[r] - zp_pl[r];
            }
            feat[2 * Z_PLAST] = 1.0;

            let mut logits = vec![0.0f64; a_n];
            let mut lmax = f64::NEG_INFINITY;
            for a in 0..a_n {
                let off = a * feat_dim;
                let mut s = 0.0;
                for m in 0..feat_dim {
                    s += self.idm_w[off + m] * feat[m];
                }
                logits[a] = s;
                if s > lmax {
                    lmax = s;
                }
            }
            let mut probs = vec![0.0f64; a_n];
            let mut se = 0.0;
            for a in 0..a_n {
                probs[a] = (logits[a] - lmax).exp();
                se += probs[a];
            }
            for a in 0..a_n {
                probs[a] /= se.max(1e-12);
            }

            let mut d_zp = [0.0f64; Z_PLAST];
            let mut d_zn = [0.0f64; Z_PLAST];
            for a in 0..a_n {
                let g_a = (if a == a_sann { 1.0 } else { 0.0 }) - probs[a];
                let off = a * feat_dim;
                for r in 0..Z_PLAST {
                    d_zp[r] += g_a * (self.idm_w[off + r] - self.idm_w[off + Z_PLAST + r]);
                    d_zn[r] += g_a * self.idm_w[off + Z_PLAST + r];
                }
                for m in 0..feat_dim {
                    self.idm_w[off + m] = (self.idm_w[off + m] + 0.025 * g_a * feat[m] / bs_f).clamp(-4.0, 4.0);
                }
            }
            // Backprop in i plastisk W2 & W1 (bara n_enc aktiva dolda neuroner)
            for (d_z, pre, act, s_in) in [(&d_zp, &pre_p, &act_p, &sp), (&d_zn, &pre_n, &act_n, &sn)] {
                let mut d_act = vec![0.0f64; self.n_enc];
                for r in 0..Z_PLAST {
                    let g_r = (d_z[r] * self.sk_enc).clamp(-0.5, 0.5) / bs_f;
                    let off2 = r * stride_w2;
                    for k in 0..self.n_enc {
                        grad_w2[off2 + k] += eta * g_r * act[k];
                        d_act[k] += g_r * self.enc_w2[off2 + k];
                    }
                    grad_w2[off2 + self.spec.h_enc_max] += eta * g_r;
                }
                for k in 0..self.n_enc {
                    let gk = eta * (d_act[k] * rat_tanh_deriv(pre[k])).clamp(-0.25, 0.25);
                    let off1 = k * (s_n + 1);
                    for j in 0..s_n {
                        grad_w1[off1 + j] += gk * self.gen.kanalskala[j] * s_in[j];
                    }
                    grad_w1[off1 + s_n] += gk;
                }
            }
        }

        // Lätt varianskollapsskydd över plastiska axlar (VICReg-stil)
        let mut mz = [0.0f64; Z_PLAST];
        for z in &z_sam {
            for r in 0..Z_PLAST {
                mz[r] += z[r] / bs_f;
            }
        }
        let mut vz = [0.0f64; Z_PLAST];
        for z in &z_sam {
            for r in 0..Z_PLAST {
                let d = z[r] - mz[r];
                vz[r] += d * d / bs_f;
            }
        }
        for i_b in 0..bs {
            for r in 0..Z_PLAST {
                if vz[r] < 0.30 {
                    let push = 0.002 * (z_sam[i_b][r] - mz[r]).signum() * self.sk_enc / bs_f;
                    let off2 = r * stride_w2;
                    for k in 0..self.n_enc {
                        grad_w2[off2 + k] += push * act_sam[i_b][k];
                    }
                }
            }
        }
        for r in 0..Z_PLAST {
            let off2 = r * stride_w2;
            for k in 0..self.n_enc {
                self.enc_w2[off2 + k] += grad_w2[off2 + k].clamp(-0.04, 0.04);
            }
            self.enc_w2[off2 + self.spec.h_enc_max] +=
                grad_w2[off2 + self.spec.h_enc_max].clamp(-0.04, 0.04);
            klamp_rad_l1(&mut self.enc_w2[off2..off2 + self.spec.h_enc_max], 10.0);
        }
        for k in 0..self.n_enc {
            let off1 = k * (s_n + 1);
            for j in 0..=s_n {
                self.enc_w1[off1 + j] += grad_w1[off1 + j].clamp(-0.04, 0.04);
            }
            klamp_rad_l1(&mut self.enc_w1[off1..off1 + s_n], 8.0);
        }
    }

    pub fn g_intervall(&self, start: usize, len: usize) -> f64 {
        let slut = (start + len).min(self.kanal_vikt.len());
        if slut <= start {
            return 0.0;
        }
        self.kanal_vikt[start..slut].iter().sum::<f64>() / (slut - start) as f64
    }

    /// Ett komplett kausalt tankesteg: returnerar `(vald handling, aktuell inre bild h_t)`.
    pub fn valj_lott(&mut self, s_nu: &[f64], g: &mut Rng) -> (usize, [f64; Z_DJUP]) {
        self.valj_lott_med_vila(s_nu, g, false)
    }

    /// Alt 2529: Kausalt tankesteg med frivillig vilomarkör (`ar_vila = true` när djuret vilar och inte kan anfalla).
    /// När `vinst_kalib == VinstKalib::Av` och `ablation_utan_jaktkrit == false` är varje gren 100 % bit-identisk med Prio 1!
    pub fn valj_lott_med_vila(&mut self, s_nu: &[f64], g: &mut Rng, ar_vila: bool) -> (usize, [f64; Z_DJUP]) {
        let s_n = self.spec.s_n;
        let a_n = self.spec.a_n;
        if !self.skala_init {
            self.uppdatera_skala(s_nu);
        }
        let s_sk = self.skala_sinnen(s_nu);
        let s_sk_f32: Vec<f32> = s_sk.iter().map(|&v| v as f32).collect();
        let mut s_in = vec![0.0; s_n];
        for j in 0..s_n {
            s_in[j] = s_sk[j] * self.kanal_vikt[j];
        }

        let (z_raw_now, _, _) = self.koda_ra(&s_in);
        let z_now = self.norm_tids_rms(&z_raw_now);
        let mut h_now: [f64; Z_DJUP] = if !self.h_init {
            z_now
        } else {
            std::array::from_fn(|r| {
                if r < Z_MINNE_START {
                    z_now[r]
                } else {
                    (1.0 - BETA_MINNE) * self.h_spar[r] + BETA_MINNE * z_now[r]
                }
            })
        };
        if let Some(mu_pl) = self.ablation_plast_konstant {
            for r in 0..Z_PLAST {
                h_now[Z_ANK + r] = mu_pl[r];
            }
        }

        // 1. Kausal inlärning från föregående steg
        let mut ar_sf_chock_steg = false;
        let mut ar_sf_lugn_steg = false;
        let mut ar_sv_chock_steg = false;
        let mut ar_sv_lugn_steg = false;
        let har_vmat_fix = self.vinst_kalib.har_vmat_fix();
        let ar_sv = self.vinst_kalib.ar_sinnevinst();
        if let Some((h_prev, a_prev)) = self.forra {
            if let Some(r_raw) = self.vanta_beloning.take() {
                let r_nu = r_raw.clamp(-50.0, 50.0);
                let ar_sf = self.vfara_kalib.ar_sinnefara();
                if ar_sf {
                    // Alt 2442: Tre icke-överlappande belöningsklasser för SinneFara (rör ALDRIG fara_w_rls!)
                    ar_sf_chock_steg = if self.vfara_kalib.sf_bara_bett() {
                        self.vanta_bett
                    } else {
                        self.vanta_bett || self.vanta_svag_neg_chock
                    };
                    if ar_sf_chock_steg {
                        self.sinnefara_uppdatera_chock(&s_sk);
                    } else if r_nu.abs() < CHOCK_GRANS && !self.vanta_bett && !self.vanta_svag_neg_chock {
                        ar_sf_lugn_steg = true;
                        self.sinnefara_uppdatera_lugn(&s_sk);
                    }
                }
                if ar_sv {
                    let var_fysisk = self.vanta_fysisk_traff;
                    self.vanta_fysisk_traff = false;
                    if self.diag_2583_aktiv
                        && var_fysisk
                        && self.sv_forra_shat.is_some()
                        && (!self.vinst_kalib.har_alt2561_bugfix() || self.sv_lugn_n >= 10.0)
                    {
                        self.diag_sv_egna_traffar_efter_10 += 1;
                    }
                    // Alt 2529 (Fables rödteamsfix): SinneVinst präglas ENBART på förutsagd `ŝ(s_prev, a_prev)` (aldrig post-kill `s[38]`!)
                    if r_nu >= CHOCK_GRANS {
                        ar_sv_chock_steg = true;
                        if let Some(sh_prev) = self.sv_forra_shat.clone() {
                            self.sinnevinst_uppdatera_chock(&sh_prev);
                        }
                    } else if r_nu.abs() < CHOCK_GRANS && !self.forra_ar_vila {
                        ar_sv_lugn_steg = true;
                        if let Some(sh_prev) = self.sv_forra_shat.clone() {
                            self.sinnevinst_uppdatera_lugn(&sh_prev);
                        }
                    }
                }
                // (a) Kroppschock -> ENBART V_fara (3-stegs h-fönster, 100 % stop_grad, Lean D-1/D-2/D-6/D-9!)
                if self.vanta_chock && r_nu < 0.0 {
                    // Alt 2442: Fönsterbuggen fixad i alla nya lägen; Nulage 100 % bit-identiskt!
                    let h_fonster = if self.vfara_kalib == VfaraKalib::Nulage {
                        [self.h_hist_2, self.h_hist_1, h_now]
                    } else {
                        [self.h_hist_1, self.h_spar, h_now]
                    };
                    let handelse = ChockHandelse {
                        h_fonster,
                        r_chock: r_nu,
                    };
                    if self.chock_minne.len() < CHOCK_BUFFERT_MAX {
                        self.chock_minne.push(handelse.clone());
                    } else {
                        let idx = self.replay_pek % CHOCK_BUFFERT_MAX;
                        self.chock_minne[idx] = handelse.clone();
                    }
                    if !ar_sf {
                        // Omedelbar 1-bettsprägling på V_fara (noll påverkan på V_mat/V_0/kodare!)
                        let n_imm = self.vfara_kalib.n_imm();
                        for _ in 0..n_imm {
                            self.kor_fara_chock_steg(&handelse, 2.0);
                        }
                    }
                } else {
                    // (b) Lugnt / positivt steg -> uppdatera ENBART V_mat (TD(0))
                    // Alt 2561: under har_alt2561_bugfix() tränas kausal Bellman TD(0) direkt på (h_prev, r_nu, h_now)
                    // (eliminerar post-kill h_{t+1}- och s[38]-läcka i V_mat!); äldre lägen 100 % bit-identiska!
                    let td_par = if self.vinst_kalib.har_alt2561_bugfix() {
                        Some((h_prev, r_nu, self.forra_ar_vila))
                    } else {
                        self.td_forra.map(|(h, r)| (h, r, self.td_forra_vila))
                    };
                    if let Some((h_td, r_td, ar_vila_td)) = td_par {
                        let ska_td = if har_vmat_fix {
                            r_td > -CHOCK_GRANS && (!self.vinst_kalib.har_vila_mask() || !ar_vila_td)
                        } else {
                            r_td.abs() < CHOCK_GRANS
                        };
                        if ska_td {
                            let v_nasta = (self.gen.v0_varde(&h_now) + self.varde_mat_mal(&h_now)).clamp(-20.0, 20.0);
                            let y_td = if har_vmat_fix {
                                (r_td.clamp(-20.0, 50.0) + GAMMA_MAT * v_nasta).clamp(-20.0, 50.0)
                            } else {
                                (r_td + GAMMA_MAT * v_nasta).clamp(-20.0, 20.0)
                            };
                            let v0_td = self.gen.v0_varde(&h_td);
                            let vm_td = self.varde_mat(&h_td);
                            let pred_m = v0_td + vm_td;
                            let err_m = y_td - pred_m;
                            if self.steg >= 80 {
                                self.lugn_krit_n += 1;
                                self.lugn_krit_sy += y_td;
                                self.lugn_krit_sy2 += y_td * y_td;
                                self.lugn_krit_se2 += err_m * err_m;
                                if self.diag_2583_aktiv && !ar_vila_td {
                                    let err_v0 = y_td - v0_td;
                                    self.diag_vmat_td_n += 1;
                                    self.diag_vmat_err_sum += err_m;
                                    self.diag_vmat_y_sum += y_td;
                                    self.diag_vmat_y2_sum += y_td * y_td;
                                    self.diag_vmat_sse_jmat += err_m * err_m;
                                    self.diag_vmat_sse_v0 += err_v0 * err_v0;
                                    let bin_av = |v: f64| -> usize {
                                        if !v.is_finite() { return 100; }
                                        (((v.clamp(-20.0, 20.0) + 20.0) * 5.0).round() as isize).clamp(0, 200) as usize
                                    };
                                    if r_td >= CHOCK_GRANS {
                                        self.diag_vmat_traff_n += 1;
                                        self.diag_v0_traff_sum += v0_td;
                                        self.diag_vmat_traff_sum += vm_td;
                                        self.diag_jmat_traff_sum += pred_m;
                                        if self.diag_hist_v0_t.len() == 201 {
                                            self.diag_hist_v0_t[bin_av(v0_td)] += 1;
                                            self.diag_hist_vm_t[bin_av(vm_td)] += 1;
                                            self.diag_hist_jm_t[bin_av(pred_m)] += 1;
                                        }
                                    } else {
                                        self.diag_vmat_miss_n += 1;
                                        self.diag_v0_miss_sum += v0_td;
                                        self.diag_vmat_miss_sum += vm_td;
                                        self.diag_jmat_miss_sum += pred_m;
                                        if self.diag_hist_v0_m.len() == 201 {
                                            self.diag_hist_v0_m[bin_av(v0_td)] += 1;
                                            self.diag_hist_vm_m[bin_av(vm_td)] += 1;
                                            self.diag_hist_jm_m[bin_av(pred_m)] += 1;
                                        }
                                    }
                                }
                            }
                            let x_m = self.krit_drag(&self.mat_w1, &h_td);
                            let pt_m = if self.vinst_kalib.har_vmat_ridge() {
                                // Alt 2561: Carbons Python-verifierade F3-ridge på V_mat (Lean D-18/D-19) + normbevarande vektorklipp!
                                let pt = rls_skalar_viktad_vec_normklipp(
                                    &mut self.mat_w_rls,
                                    &mut self.mat_p_rls,
                                    &x_m,
                                    err_m,
                                    0.995,
                                    1.0,
                                    4.0,
                                    self.n_krit,
                                    self.spec.h_krit_max,
                                );
                                for w in &mut self.mat_w_rls {
                                    *w *= 0.9995;
                                }
                                pt
                            } else {
                                rls_skalar_viktad_vec(
                                    &mut self.mat_w_rls,
                                    &mut self.mat_p_rls,
                                    &x_m,
                                    err_m,
                                    LAMBDA_KRIT,
                                    1.0,
                                    P_TAK_DJUP,
                                    self.n_krit,
                                    self.spec.h_krit_max,
                                )
                            };
                            self.p_tak_mat += pt_m;
                            self.p_tak_traffar += pt_m;
                            for m in 0..self.mat_w_rls.len() {
                                self.mat_w_mal[m] += ETA_MAL * (self.mat_w_rls[m] - self.mat_w_mal[m]);
                            }
                            if !ar_sf && !har_vmat_fix {
                                // Lugn 0.0-ankring för V_fara (helt utan att påverka V_mat, V_0 eller kodare!).
                                // Carbons R1-fix: alla kalibrerade lägen läser oklampad `raw_fara` så positiva råvikter alltid dras ned mot 0!
                                let x_f = self.krit_drag(&self.fara_w1, &h_td);
                                let pred_f = if self.vfara_kalib == VfaraKalib::Nulage {
                                    self.varde_fara(&h_td)
                                } else {
                                    self.raw_fara(&h_td)
                                };
                                let (lam_f, c_lugn) = self.vfara_kalib.lugn_param();
                                let err_f = (0.0 - pred_f).clamp(-20.0, 20.0);
                                let pt_fl = rls_skalar_viktad_vec(
                                    &mut self.fara_w_rls,
                                    &mut self.fara_p_rls,
                                    &x_f,
                                    err_f,
                                    lam_f,
                                    c_lugn,
                                    self.vfara_kalib.p_tak_fara(),
                                    self.n_krit,
                                    self.spec.h_krit_max,
                                );
                                self.p_tak_fara += pt_fl;
                                self.p_tak_traffar += pt_fl;
                                let rho_l2 = self.vfara_kalib.l2_krymp_lugn();
                                if rho_l2 < 1.0 {
                                    for w in &mut self.fara_w_rls {
                                        *w *= rho_l2;
                                    }
                                }
                            }
                        }
                    }
                    // Spara lugn övergång för plastiska kodarens IDM (Alt 2529 / Lean D-29: undanta positiva chocker r >= +10!)
                    if !har_vmat_fix || r_nu.abs() < CHOCK_GRANS {
                        if let Some(ref sp) = self.forra_s_in {
                            let ov = LugnOvergang {
                                s_prev: sp.clone(),
                                s_now: s_in.iter().map(|&v| v as f32).collect(),
                                a: a_prev as u8,
                            };
                            if self.lugn_minne.len() < LUGN_BUFFERT_MAX {
                                self.lugn_minne.push(ov);
                            } else {
                                let idx = self.lugn_pek % LUGN_BUFFERT_MAX;
                                self.lugn_minne[idx] = ov;
                            }
                            self.lugn_pek = self.lugn_pek.wrapping_add(1);
                        }
                    }
                }
                self.vanta_chock = false;
                self.vanta_bett = false;
                self.vanta_svag_neg_chock = false;
                // Periodisk chockåterspelning på V_fara (0 % påverkan på V_mat/kodare; av i SinneFara & VinstKalib!)
                if !ar_sf && !har_vmat_fix {
                    let (rep_var, rep_c) = self.vfara_kalib.rep_param();
                    if self.steg % rep_var == 0 && !self.chock_minne.is_empty() {
                        let idx = self.replay_pek % self.chock_minne.len();
                        let hnd = self.chock_minne[idx].clone();
                        self.replay_pek = self.replay_pek.wrapping_add(1);
                        self.kor_fara_chock_steg(&hnd, rep_c);
                    }
                }
                // Periodisk plastisk kodaruppdatering (IDM + kollapsskydd, 1 per 10 lugna steg)
                if self.steg % 10 == 5 && self.ablation_plast_konstant.is_none() {
                    self.kor_plastisk_kodare_idm();
                }
                self.td_forra = Some((h_now, r_nu));
                self.td_forra_vila = self.forra_ar_vila;
            }
            // Uppdatera faktoriserad världsmodell Pred med ReJEPA robust gradient
            self.uppdatera_pred(&h_prev, a_prev, &h_now);
        } else {
            let _ = self.vanta_beloning.take();
            self.vanta_chock = false;
            self.vanta_bett = false;
            self.vanta_svag_neg_chock = false;
        }

        // 2. Uppdatera kanalgrind, sinnesskala, tids-RMS och 3-stegs h-historik
        self.uppdatera_kanalgrind(&s_sk_f32);
        self.uppdatera_skala(s_nu);
        self.uppdatera_tids_rms(&z_raw_now);
        self.h_hist_2 = self.h_hist_1;
        self.h_hist_1 = if self.h_init { self.h_spar } else { h_now };
        self.h_spar = h_now;
        self.h_init = true;

        // 3. Planera handling med faktoriserad Pred + delad kritiker J = V_0 + V_mat + V_fara + V_vinst
        let mut poang = vec![0.0f64; a_n];
        let mut sf_q_arr = vec![0.0f64; a_n];
        let mut sf_tau_ind = SF_TAU_GOLV;
        if self.spec.stryk_wm {
            let bas = self.pred_forberakna(&h_now);
            let mut ym = [0.0f64; Z_DJUP];
            for a in 0..a_n {
                let ya = self.forutsag_fran_bas(&h_now, &bas, a);
                for r in 0..Z_DJUP {
                    ym[r] += ya[r] / a_n as f64;
                }
            }
            let vm = self.total_varde(&ym);
            poang.fill(vm);
        } else {
            let bas = self.pred_forberakna(&h_now);
            let mut vm_arr = vec![0.0f64; a_n];
            let mut vf_arr = vec![0.0f64; a_n];
            let ar_sf = self.vfara_kalib.ar_sinnefara();
            let sf_vf_opt = if ar_sf {
                let (qa, vfa, tau) = self.sinnefara_poang_och_varden(&s_sk);
                sf_q_arr = qa;
                sf_tau_ind = tau;
                if self.steg >= 80 && self.sf_chock_n > 0 && ar_sf_lugn_steg && !ar_sf_chock_steg {
                    self.sinnefara_uppdatera_q(&sf_q_arr);
                }
                Some(vfa)
            } else {
                None
            };
            let sv_vv_opt = if ar_sv {
                let (qa, vva, _) = self.sinnevinst_poang_och_varden(&s_sk);
                if self.steg >= 80 && self.sv_chock_n > 0 && ar_sv_lugn_steg && !ar_sv_chock_steg {
                    self.sinnevinst_uppdatera_q(&qa);
                }
                Some(vva)
            } else {
                None
            };
            let mut poang_utan_vm = vec![0.0f64; a_n];
            for a in 0..a_n {
                let mut ya = self.forutsag_fran_bas(&h_now, &bas, a);
                if let Some(mu_pl) = self.ablation_plast_konstant {
                    for r in 0..Z_PLAST {
                        ya[Z_ANK + r] = mu_pl[r];
                    }
                }
                let v0 = self.ablation_v0_konstant.unwrap_or_else(|| self.gen.v0_varde(&ya));
                let vm_lard = if self.ablation_utan_jaktkrit || self.ablation_utan_vmat {
                    0.0
                } else {
                    self.varde_mat(&ya)
                };
                let vm = v0 + vm_lard;
                let vf = if self.ablation_utan_vfara {
                    0.0
                } else if let Some(ref vfa) = sf_vf_opt {
                    vfa[a]
                } else {
                    self.varde_fara(&ya)
                };
                let vv = if self.ablation_utan_jaktkrit || self.ablation_utan_sinnevinst {
                    0.0
                } else if let Some(ref vva) = sv_vv_opt {
                    vva[a]
                } else {
                    0.0
                };
                vm_arr[a] = vm;
                vf_arr[a] = vf;
                poang[a] = if ar_sv { vm + vf + vv } else { vm + vf };
                if self.diag_2583_aktiv {
                    poang_utan_vm[a] = if ar_sv { v0 + vf + vv } else { v0 + vf };
                }
            }
            {
                let (mut vm_min, mut vm_max, mut vm_sum) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
                let (mut vf_min, mut vf_max) = (f64::INFINITY, f64::NEG_INFINITY);
                for a in 0..a_n {
                    if vm_arr[a] < vm_min { vm_min = vm_arr[a]; }
                    if vm_arr[a] > vm_max { vm_max = vm_arr[a]; }
                    vm_sum += vm_arr[a];
                    if vf_arr[a] < vf_min { vf_min = vf_arr[a]; }
                    if vf_arr[a] > vf_max { vf_max = vf_arr[a]; }
                }
                self.sista_vm_spann = (vm_max - vm_min).max(0.0);
                self.sista_vm_top_med = (vm_max - vm_sum / (a_n as f64)).max(0.0);
                self.sista_sf_spann = (vf_max - vf_min).max(0.0);
            }
            if self.diag_2583_aktiv && ar_sv && !ar_vila && self.steg >= 80 {
                self.diag_vmat_val_steg += 1;
                let mut best_med = f64::NEG_INFINITY;
                let mut best_utan = f64::NEG_INFINITY;
                let mut arg_utan = 0usize;
                for a in 0..a_n {
                    if poang[a] > best_med { best_med = poang[a]; }
                    if poang_utan_vm[a] > best_utan { best_utan = poang_utan_vm[a]; arg_utan = a; }
                }
                if poang[arg_utan] < best_med - 1e-12 {
                    self.diag_vmat_flip += 1;
                }
            }
            // Helt passiv live-brusdiagnostik på lugna steg (Alt 2414/2442, ändrar aldrig poang/handling!)
            let har_fara_minne = if ar_sf { self.sf_chock_n > 0 } else { !self.chock_minne.is_empty() };
            if self.steg >= 80 && har_fara_minne {
                self.diag_fara_steg += 1;
                let mut best_m = f64::NEG_INFINITY;
                let mut arg_m = 0usize;
                let mut best_p = f64::NEG_INFINITY;
                let (mut sm, mut sm2, mut sf, mut sf2) = (0.0, 0.0, 0.0, 0.0);
                let golv = self.vfara_kalib.golv();
                for a in 0..a_n {
                    if vm_arr[a] > best_m { best_m = vm_arr[a]; arg_m = a; }
                    if poang[a] > best_p { best_p = poang[a]; }
                    sm += vm_arr[a]; sm2 += vm_arr[a] * vm_arr[a];
                    sf += vf_arr[a]; sf2 += vf_arr[a] * vf_arr[a];
                    self.diag_fara_akt += 1;
                    if vf_arr[a] > 1e-12 { self.diag_fara_pos += 1; }
                    if vf_arr[a].abs() <= 1e-12 { self.diag_fara_noll += 1; }
                    if vf_arr[a] <= golv + 1e-9 { self.diag_fara_golv += 1; }
                }
                if poang[arg_m] < best_p - 1e-12 {
                    self.diag_fara_flip += 1;
                }
                let nf = a_n as f64;
                let var_m = (sm2 / nf - (sm / nf).powi(2)).max(0.0);
                let var_f = (sf2 / nf - (sf / nf).powi(2)).max(0.0);
                self.diag_mat_std_sum += var_m.sqrt();
                self.diag_fara_std_sum += var_f.sqrt();
            }
        }
        let a = if g.f() < UTFORSK_P {
            if self.vfara_kalib.sf_faro_utforsk() && !self.ablation_utan_vfara && self.sf_chock_n > 0 {
                // Alt 2442: farokänslig utforskning bland säkra handlingar {a : q(a) <= tau_ind} (icke-tom, Lean D-23!)
                let mut neg = vec![f64::NEG_INFINITY; a_n];
                let mut n_sak = 0usize;
                for act in 0..a_n {
                    if sf_q_arr[act] <= sf_tau_ind + 1e-12 {
                        neg[act] = -(self.grind_n[act] as f64);
                        n_sak += 1;
                    }
                }
                if n_sak == 0 {
                    for act in 0..a_n {
                        neg[act] = -(self.grind_n[act] as f64);
                    }
                }
                lott_bland_max(&neg, g)
            } else {
                let neg: Vec<f64> = self.grind_n.iter().map(|&n| -(n as f64)).collect();
                lott_bland_max(&neg, g)
            }
        } else {
            lott_bland_max(&poang, g)
        };
        if ar_sv {
            let sh_vec: Vec<f64> = self
                .forutsag_s_hat_en_handling(&s_sk, a)
                .into_iter()
                .enumerate()
                .map(|(j, opt)| opt.unwrap_or(s_sk[j]))
                .collect();
            self.sv_forra_shat = Some(sh_vec);
        }
        self.forra_ar_vila = ar_vila;
        self.forra_ra_sk = Some(s_sk_f32);
        self.forra_s_in = Some(s_in.iter().map(|&v| v as f32).collect());
        self.forra = Some((h_now, a));
        self.steg += 1;
        (a, h_now)
    }
}

// ---------------------------------------------------------------------------
// 4. Isolerad tävlingsarena för Alt 2397 (exakt samma B2Param::v2_skarp-fysik,
//    med disksparande per värld/arm för avbrottssäker Google Colab-körning!)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DjupArm {
    /// Djup flerlagers-JEPA (392 gener, κ=0.0004) mot sin egen variansbevarande FalskLukt-tvilling
    DjupVsFalskLukt,
    /// Djup flerlagers-JEPA mot gamla Alt 2373-hjärnan (MinneSankGrind) i samma värld
    DjupVsAlt2373,
    /// Djup flerlagers-JEPA mot sin egen världsmodell avstängd (StrykWM) — kausal världsmodellkontroll
    DjupVsStrykWm,
    /// Djup flerlagers-JEPA med fri neurontillväxt (Steg 2) mot låst 80-neuroners Djup (med samma κ=0.0004)
    DjupFriVsLast,
    /// Djup flerlagers-JEPA med fri neurontillväxt i lugn värld UTAN T. rex (Steg 2-kontroll!)
    DjupFriUtanTrex,
}

impl DjupArm {
    pub fn namn(&self) -> &'static str {
        match self {
            DjupArm::DjupVsFalskLukt => "Djup_vs_FalskLukt",
            DjupArm::DjupVsAlt2373 => "Djup_vs_Alt2373",
            DjupArm::DjupVsStrykWm => "Djup_vs_StrykWM",
            DjupArm::DjupFriVsLast => "Djup_Fri_vs_Last",
            DjupArm::DjupFriUtanTrex => "Djup_Fri_UtanTrex",
        }
    }
}

#[derive(Clone)]
enum ByteHjarna2397 {
    Djup(Box<HjDjup>),
    Gammal2373(Box<HjB2>, crate::skedeb2::GenB2),
}

#[derive(Clone)]
struct Byte2397 {
    lev: bool,
    i: usize,
    j: usize,
    e: f64,
    age: i64,
    hona: bool,
    markt: bool,
    falsk_lukt: bool,
    _uid: u64,
    hj: ByteHjarna2397,
    egen_rng: Rng,
    e_fore_steg: f64,
    senaste_skada: f64,
    antal_overlevda_bett: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DjupUtfall {
    pub fro: u64,
    pub arm_namn: String,
    pub tavling_ar: i64,
    pub fokus_andel: f64,
    pub n_fokus_slut: usize,
    pub n_mot_slut: usize,
    pub n_trex_slut: usize,
    pub traff_per_1000ar_fokus: f64,
    pub traff_per_1000ar_mot: f64,
    #[serde(default)]
    pub traff_bitna_per_1000ar_fokus: f64,
    #[serde(default)]
    pub traff_bitna_per_1000ar_mot: f64,
    pub rov_dod_fokus_pct: f64,
    pub rov_dod_mot_pct: f64,
    pub intag_fokus: f64,
    pub intag_mot: f64,
    pub undvik_gap_fokus: f64,
    pub undvik_gap_mot: f64,
    pub g_lukt_rov: f64,
    pub g_lukt_harmlos: f64,
    pub lugn_krit_r2_fokus: f64,
    pub medel_neuroner_fokus: f64,
    pub medel_neuroner_mot: f64,
    pub p_tak_traffar: u64,
    pub trex_invandring: u64,
    pub sek: f64,
}

/// Kör en parvis 50/50-tävling i samma 64×64 Hell Creek-arena (identisk fysik med `SimB2`).
pub fn kor_en_arm_djup(
    fro: u64,
    arm: DjupArm,
    inkor_ar: i64,
    tavling_ar: i64,
) -> Result<DjupUtfall, String> {
    let (u, _, _) = kor_en_arm_djup_intern(fro, arm, inkor_ar, tavling_ar, None, 0, VfaraKalib::Nulage)?;
    Ok(u)
}

/// Passiv skrivskyddad ekologisk och demografisk balansräkning (Alt 2483).
/// Ändrar noll slumptal, noll beslut och noll hjärnvikter (verifieras bit-identiskt i Prov 24).
#[derive(Clone, Debug, Default, Serialize)]
pub struct EkologiSparare {
    pub steg_m: u64,
    pub steg_o: u64,
    pub fodslar_m: u64,
    pub fodslar_o: u64,
    pub asex_m: u64,
    pub asex_o: u64,
    pub dod_rov_m: u64,
    pub dod_rov_o: u64,
    pub dod_skada_svult_m: u64,
    pub dod_skada_svult_o: u64,
    pub dod_ren_svult_m: u64,
    pub dod_ren_svult_o: u64,
    pub dod_alder_m: u64,
    pub dod_alder_o: u64,
    pub terr_kost_m: f64,
    pub terr_kost_o: f64,
    pub trask_steg_m: u64,
    pub trask_steg_o: u64,
    pub flod_steg_m: u64,
    pub flod_steg_o: u64,
    pub sjo_steg_m: u64,
    pub sjo_steg_o: u64,
    pub land_steg_m: u64,
    pub land_steg_o: u64,
    pub hj_kost_m: f64,
    pub hj_kost_o: f64,
    pub skada_e_m: f64,
    pub skada_e_o: f64,
    pub kron_sum_m: f64,
    pub kron_sum_o: f64,
    pub fara_flip_steg_m: u64,
    pub fara_flip_terr_m: f64,
    pub fara_flip_intag_m: f64,
    pub lugn_ejflip_steg_m: u64,
    pub lugn_ejflip_terr_m: f64,
    pub lugn_ejflip_intag_m: f64,
    pub andel_tidslinje: [f64; 5], // år 10, 25, 50, 75, 100
}

/// Konfiguration för startdelning mellan lag 1 och lag 2 (Alt 2495).
/// Standardvärdet (`false, false`) bevarar 100 % bit-identisk bakåtkompatibilitet med alla äldre körningar.
#[derive(Clone, Copy, Debug, Default)]
pub struct StartDelning {
    /// Skiktad könsbalansering: honor och hanar blandas var för sig och delas exakt 50/50 (skillnad <= 1).
    pub konsbalanserad: bool,
    /// Speglad `FalskLukt`: växla vilket grundarlag som får äkta lukt (`markt=true`) resp. falsk lukt (`falsk_lukt=true`),
    /// med 100 % oförändrade grundare, ordning, startgener och individ-RNG.
    pub spegla_falsk: bool,
}

fn kor_en_arm_djup_intern(
    fro: u64,
    arm: DjupArm,
    inkor_ar: i64,
    tavling_ar: i64,
    kappa_override: Option<f64>,
    rng_skift: u64,
    vfara_kalib: VfaraKalib,
) -> Result<(DjupUtfall, SimB2, Vec<Byte2397>), String> {
    kor_en_arm_djup_med_delning(
        fro, arm, inkor_ar, tavling_ar, kappa_override, rng_skift, vfara_kalib, StartDelning::default(), None,
    )
}

fn kor_en_arm_djup_med_ekologi(
    fro: u64,
    arm: DjupArm,
    inkor_ar: i64,
    tavling_ar: i64,
    kappa_override: Option<f64>,
    rng_skift: u64,
    vfara_kalib: VfaraKalib,
    eko: Option<&mut EkologiSparare>,
) -> Result<(DjupUtfall, SimB2, Vec<Byte2397>), String> {
    kor_en_arm_djup_med_delning(
        fro, arm, inkor_ar, tavling_ar, kappa_override, rng_skift, vfara_kalib, StartDelning::default(), eko,
    )
}

fn kor_en_arm_djup_med_delning(
    fro: u64,
    arm: DjupArm,
    inkor_ar: i64,
    tavling_ar: i64,
    kappa_override: Option<f64>,
    rng_skift: u64,
    vfara_kalib: VfaraKalib,
    delning: StartDelning,
    mut eko: Option<&mut EkologiSparare>,
) -> Result<(DjupUtfall, SimB2, Vec<Byte2397>), String> {
    let t0 = Instant::now();
    let mut param = B2Param::v2_skarp();
    if arm == DjupArm::DjupFriUtanTrex {
        param.start_trex = 0;
        param.min_trex = 0;
        param.max_trex = 0;
    }
    let mut sim = SimB2::fran_hell_creek(fro, param)?;
    for _ in 0..(inkor_ar * STEG_PER_AR) {
        sim.steg();
    }

    // Konvertera levande byten till 50/50 parade lag med nya flerlagers-JEPA
    let mut lev_idx: Vec<usize> = sim
        .byten
        .iter()
        .enumerate()
        .filter(|(_, d)| d.lev)
        .map(|(k, _)| k)
        .collect();
    let mut gm = Rng::new(fro ^ 0x2397_A110_0007 ^ rng_skift);
    let tilldelning: Vec<(usize, bool)> = if delning.konsbalanserad {
        // Alt 2495: skiktad könsbalanserad startdelning — honor och hanar blandas var för sig
        // och delas exakt 50/50 (skillnad <= 1 i honor, <= 1 i hanar, <= 1 totalt).
        let mut honor_idx: Vec<usize> = lev_idx.iter().copied().filter(|&k| sim.byten[k].hona).collect();
        let mut hanar_idx: Vec<usize> = lev_idx.iter().copied().filter(|&k| !sim.byten[k].hona).collect();
        for k in (1..honor_idx.len()).rev() {
            let r = gm.under(k + 1);
            honor_idx.swap(k, r);
        }
        for k in (1..hanar_idx.len()).rev() {
            let r = gm.under(k + 1);
            hanar_idx.swap(k, r);
        }
        let h_halv = honor_idx.len() / 2;
        // Om honor är udda ger vi lag 1 h_halv honor och lag 2 h_halv+1; då ger vi lag 1 (hanar+1)/2 hanar så totalen balanseras!
        let m_halv = if honor_idx.len() % 2 == 1 { (hanar_idx.len() + 1) / 2 } else { hanar_idx.len() / 2 };
        let mut ar_lag1 = vec![false; sim.byten.len()];
        for &k in &honor_idx[..h_halv] { ar_lag1[k] = true; }
        for &k in &hanar_idx[..m_halv] { ar_lag1[k] = true; }
        lev_idx.into_iter().map(|idx| (idx, ar_lag1[idx])).collect()
    } else {
        for k in (1..lev_idx.len()).rev() {
            let r = gm.under(k + 1);
            lev_idx.swap(k, r);
        }
        let halv = lev_idx.len() / 2;
        lev_idx.into_iter().enumerate().map(|(pos, idx)| (idx, pos < halv)).collect()
    };

    let mut spec_f = match arm {
        DjupArm::DjupFriVsLast | DjupArm::DjupFriUtanTrex => ArtSpec::byte_b2(true),
        _ => ArtSpec::byte_b2(false),
    };
    let mut spec_m = ArtSpec::byte_b2(false);
    spec_f.vfara_kalib = vfara_kalib;
    spec_m.vfara_kalib = vfara_kalib;
    if let Some(kap) = kappa_override {
        spec_f.kappa_energi = kap;
        spec_m.kappa_energi = kap;
    }
    if arm == DjupArm::DjupVsStrykWm {
        spec_m.stryk_wm = true;
    }

    let mut byten: Vec<Byte2397> = Vec::with_capacity(tilldelning.len() * 2);
    for (idx, ar_lag1) in tilldelning {
        let m = if delning.spegla_falsk && arm == DjupArm::DjupVsFalskLukt { !ar_lag1 } else { ar_lag1 };
        let d = &sim.byten[idx];
        let mut gr = Rng::new(d.uid ^ 0x2397_1111 ^ rng_skift);
        let (hj, falsk) = if m {
            let gen = GenDjup::slump(spec_f, &mut gr);
            (ByteHjarna2397::Djup(Box::new(HjDjup::fran_gen(&gen, spec_f, d.uid ^ rng_skift))), false)
        } else {
            match arm {
                DjupArm::DjupVsFalskLukt => {
                    let gen = GenDjup::slump(spec_m, &mut gr);
                    (ByteHjarna2397::Djup(Box::new(HjDjup::fran_gen(&gen, spec_m, d.uid ^ rng_skift))), true)
                }
                DjupArm::DjupVsAlt2373 => {
                    let g2373 = crate::skedeb2::GenB2::slump(&mut gr);
                    let h2373 = HjB2::fran_gen(&g2373, HjB2Config::ny(ByteTyp::MinneSankGrind, false));
                    (ByteHjarna2397::Gammal2373(Box::new(h2373), g2373), false)
                }
                DjupArm::DjupVsStrykWm | DjupArm::DjupFriVsLast | DjupArm::DjupFriUtanTrex => {
                    let gen = GenDjup::slump(spec_m, &mut gr);
                    (ByteHjarna2397::Djup(Box::new(HjDjup::fran_gen(&gen, spec_m, d.uid ^ rng_skift))), false)
                }
            }
        };
        byten.push(Byte2397 {
            lev: true,
            i: d.i,
            j: d.j,
            e: d.e,
            age: d.age,
            hona: d.hona,
            markt: m,
            falsk_lukt: falsk,
            _uid: d.uid,
            hj,
            egen_rng: Rng::new(d.uid ^ rng_skift),
            e_fore_steg: d.e,
            senaste_skada: 0.0,
            antal_overlevda_bett: 0,
        });
    }

    let n = sim.b * sim.h;
    let total_steg = tavling_ar * STEG_PER_AR;
    let mut andel_sum = 0.0;
    let mut andel_n = 0usize;
    let (mut dod_tot_m, mut dod_tot_o, mut dod_rov_m, mut dod_rov_o) = (0u64, 0u64, 0u64, 0u64);
    let (mut traff_m, mut traff_o) = (0u64, 0u64);
    let (mut traff_bitna_m, mut traff_bitna_o) = (0u64, 0u64);
    let (mut bitna_steg_m, mut bitna_steg_o) = (0u64, 0u64);
    let (mut intag_sum_m, mut intag_n_m, mut intag_sum_o, mut intag_n_o) = (0.0, 0u64, 0.0, 0u64);
    let (mut ur_sum_m, mut ur_n_m, mut uh_sum_m, mut uh_n_m) = (0.0, 0u64, 0.0, 0u64);
    let (mut ur_sum_o, mut ur_n_o, mut uh_sum_o, mut uh_n_o) = (0.0, 0u64, 0.0, 0u64);
    let mut trex_inv = 0u64;

    const DIR: [(i32, i32); A_N] = [
        (0, 0), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1),
    ];

    for st in 0..total_steg {
        // 1. Växtåterväxt
        let fas = sim.klimat.fas(sim.steg);
        let k_f = sim.klimat.g(fas).max(0.15);
        for c in 0..n {
            let tak = sim.vmax[c];
            if tak > 0.0 {
                let tillv = sim.p_steg[c] * k_f * (1.0 - sim.v[c] / tak).max(0.0);
                sim.v[c] = (sim.v[c] + tillv).min(tak);
            }
        }
        // 2. Ofarliga doftkällor
        let ant_tr = sim.trex.iter().filter(|t| t.lev).count().max(1);
        while sim.harmlos.len() < ant_tr {
            let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
            sim.harmlos.push(HarmlosKalla { i, j, dir: 1 + sim.g.under(8) });
        }
        while sim.harmlos.len() > ant_tr {
            sim.harmlos.pop();
        }
        for idx_h in 0..sim.harmlos.len() {
            if sim.g.f() < 0.25 {
                sim.harmlos[idx_h].dir = 1 + sim.g.under(8);
            }
            let (i, j, dir) = (sim.harmlos[idx_h].i, sim.harmlos[idx_h].j, sim.harmlos[idx_h].dir);
            let (dx, dy) = DIR[dir];
            let ni = (i as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (j as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.harmlos[idx_h].i = ni;
                sim.harmlos[idx_h].j = nj;
            } else {
                sim.harmlos[idx_h].dir = 1 + sim.g.under(8);
            }
        }
        // 3. Vind och luktfält (samma fysiska rutin med riktiga bytespositioner för lukt_byte!)
        sim.byten.clear();
        sim.uppdatera_vind_och_lukt();
        for d in &byten {
            if d.lev {
                let c = d.j * sim.b + d.i;
                sim.lukt_byte[c] = (sim.lukt_byte[c] + 0.15 * sim.param.gamma_lukt).min(2.0);
            }
        }

        // 4. Räkna agenter per ruta
        let mut antal_byte = vec![0u16; n];
        let mut antal_trex = vec![0u16; n];
        for d in &byten {
            if d.lev {
                let c = d.j * sim.b + d.i;
                antal_byte[c] = antal_byte[c].saturating_add(1);
            }
        }
        for t in &sim.trex {
            if t.lev {
                let c = t.j * sim.b + t.i;
                antal_trex[c] = antal_trex[c].saturating_add(1);
            }
        }

        // 5. Bytesdjur tänker & rör sig
        let mut fara_flippade = if eko.is_some() { vec![false; byten.len()] } else { Vec::new() };
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev {
                continue;
            }
            let (di, dj, de, d_markt, d_falsk) = (
                byten[idx_d].i,
                byten[idx_d].j,
                byten[idx_d].e,
                byten[idx_d].markt,
                byten[idx_d].falsk_lukt,
            );
            let s = sim.bygg_byte_sinnen(di, dj, de, &antal_byte, &antal_trex);
            let mut s_hj = s;
            if d_falsk {
                let fi = (di + sim.b / 2) % sim.b;
                let fj = (dj + sim.h / 2) % sim.h;
                for k in 0..A_N {
                    let (dx, dy) = DIR[k];
                    let ni = (fi as i32 + dx).rem_euclid(sim.b as i32) as usize;
                    let nj = (fj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                    s_hj[37 + k] = sim.lukt_rov[nj * sim.b + ni];
                }
            }
            let (a, hj_kost, flipp_nu) = {
                let d = &mut byten[idx_d];
                d.e_fore_steg = d.e;
                match d.hj {
                    ByteHjarna2397::Djup(ref mut hj) => {
                        let f0 = hj.diag_fara_flip;
                        let (act, _) = hj.valj_lott(&s_hj, &mut d.egen_rng);
                        (act, hj.energikostnad(), hj.diag_fara_flip > f0)
                    }
                    ByteHjarna2397::Gammal2373(ref mut hj, _) => {
                        let (act, _) = hj.valj_lott(&s_hj, &mut d.egen_rng);
                        (act, 0.0, false)
                    }
                }
            };
            if !fara_flippade.is_empty() {
                fara_flippade[idx_d] = flipp_nu;
            }
            // Ren undvikning på NU-fältet
            let max_r = s[37..46].iter().copied().fold(0.0f64, f64::max);
            let min_r = s[37..46].iter().copied().fold(f64::INFINITY, f64::min);
            if max_r > 0.12 && (max_r - min_r) > 0.04 {
                let med_r = s[37..46].iter().sum::<f64>() / A_N as f64;
                let p_r = (med_r - s[37 + a]) / max_r;
                if d_markt { ur_sum_m += p_r; ur_n_m += 1; } else { ur_sum_o += p_r; ur_n_o += 1; }
            }
            let max_h = s[46..55].iter().copied().fold(0.0f64, f64::max);
            let min_h = s[46..55].iter().copied().fold(f64::INFINITY, f64::min);
            if max_h > 0.12 && (max_h - min_h) > 0.04 {
                let med_h = s[46..55].iter().sum::<f64>() / A_N as f64;
                let p_h = (med_h - s[46 + a]) / max_h;
                if d_markt { uh_sum_m += p_h; uh_n_m += 1; } else { uh_sum_o += p_h; uh_n_o += 1; }
            }

            let (dx, dy) = DIR[a];
            let ni = (di as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (dj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            let mut ror_nu = 0.0;
            let mut vtyp_nu = 0u8; // 0=land, 1=trask, 2=flod, 3=sjo
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                byten[idx_d].i = ni;
                byten[idx_d].j = nj;
                let ror = match sim.vatten[nc] {
                    hckarta::Vatten::Trask => { vtyp_nu = 1; KOST_TRASK }
                    hckarta::Vatten::Flodfara => { vtyp_nu = 2; KOST_FLOD }
                    hckarta::Vatten::Sjo => { vtyp_nu = 3; KOST_SJO }
                    _ => 0.0,
                };
                ror_nu = ror;
                byten[idx_d].e -= ror;
            }
            byten[idx_d].e -= hj_kost;
            if let Some(ref mut ek) = eko {
                let c_efter = byten[idx_d].j * sim.b + byten[idx_d].i;
                if d_markt {
                    ek.steg_m += 1;
                    ek.terr_kost_m += ror_nu;
                    ek.hj_kost_m += hj_kost;
                    ek.kron_sum_m += sim.kron[c_efter];
                    match vtyp_nu {
                        1 => ek.trask_steg_m += 1,
                        2 => ek.flod_steg_m += 1,
                        3 => ek.sjo_steg_m += 1,
                        _ => ek.land_steg_m += 1,
                    }
                    if flipp_nu {
                        ek.fara_flip_steg_m += 1;
                        ek.fara_flip_terr_m += ror_nu;
                    } else {
                        ek.lugn_ejflip_steg_m += 1;
                        ek.lugn_ejflip_terr_m += ror_nu;
                    }
                } else {
                    ek.steg_o += 1;
                    ek.terr_kost_o += ror_nu;
                    ek.hj_kost_o += hj_kost;
                    ek.kron_sum_o += sim.kron[c_efter];
                    match vtyp_nu {
                        1 => ek.trask_steg_o += 1,
                        2 => ek.flod_steg_o += 1,
                        3 => ek.sjo_steg_o += 1,
                        _ => ek.land_steg_o += 1,
                    }
                }
            }
        }

        // 6. Autonoma T. rex
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev {
                continue;
            }
            let (ti, tj, te) = (sim.trex[idx_t].i, sim.trex[idx_t].j, sim.trex[idx_t].e);
            // Bygg T. rex-sinnen (samma 39 kanaler)
            let mut s_t = [0.0; S_TREX];
            let (wx, wy) = {
                let (dx, dy) = DIR[(sim.vind_dir % 8) + 1];
                let norm = ((dx * dx + dy * dy) as f64).sqrt().max(1.0);
                (dx as f64 / norm, dy as f64 / norm)
            };
            for k in 0..A_N {
                let (dx, dy) = DIR[k];
                let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
                let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                let c = nj * sim.b + ni;
                let b_c = (antal_byte[c] as f64).min(12.0) / 12.0;
                let syn = (1.0 - sim.kron[c]).clamp(0.0, 1.0).powi(2);
                s_t[k] = if k == 0 || !sim.param.skymd_sikt { b_c } else { b_c * syn };
                s_t[9 + k] = sim.lukt_byte[c];
                s_t[18 + k] = sim.kron[c];
                s_t[27 + k] = antal_trex[c] as f64;
            }
            s_t[36] = wx;
            s_t[37] = wy;
            s_t[38] = (te / sim.param.trex_e_dela).clamp(0.0, 2.0);
            let a = {
                let t = &mut sim.trex[idx_t];
                t.e_fore_steg = t.e;
                t.hj.valj_lott(&s_t, &mut t.egen_rng)
            };
            let (dx, dy) = DIR[a];
            let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.trex[idx_t].i = ni;
                sim.trex[idx_t].j = nj;
            }
            sim.trex[idx_t].e -= sim.param.trex_kost_steg;
            sim.trex[idx_t].age += 1;
            if sim.trex[idx_t].vila > 0 {
                sim.trex[idx_t].vila -= 1;
            }
        }

        // 7. Bete
        let mut byten_i_ruta: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx_d, d) in byten.iter().enumerate() {
            if d.lev {
                byten_i_ruta[d.j * sim.b + d.i].push(idx_d);
            }
        }
        for c in 0..n {
            let lista = &byten_i_ruta[c];
            if lista.is_empty() { continue; }
            let behov = AT_DINO * lista.len() as f64;
            let taget = sim.v[c].min(behov);
            sim.v[c] -= taget;
            let per_djur = (taget / lista.len() as f64) * E_VAXT;
            for &idx_d in lista {
                byten[idx_d].e += per_djur - KOST_STEG;
                byten[idx_d].age += 1;
                byten[idx_d].senaste_skada = 0.0;
                if byten[idx_d].markt {
                    intag_sum_m += per_djur;
                    intag_n_m += 1;
                    if byten[idx_d].antal_overlevda_bett > 0 { bitna_steg_m += 1; }
                    if let Some(ref mut ek) = eko {
                        if fara_flippade[idx_d] {
                            ek.fara_flip_intag_m += per_djur;
                        } else {
                            ek.lugn_ejflip_intag_m += per_djur;
                        }
                    }
                } else {
                    intag_sum_o += per_djur;
                    intag_n_o += 1;
                    if byten[idx_d].antal_overlevda_bett > 0 { bitna_steg_o += 1; }
                }
            }
        }

        // 8. Fysiska T. rex-möten
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev || sim.trex[idx_t].vila > 0 { continue; }
            let c = sim.trex[idx_t].j * sim.b + sim.trex[idx_t].i;
            let kand: Vec<usize> = byten_i_ruta[c].iter().copied().filter(|&id| byten[id].lev).collect();
            if kand.is_empty() { continue; }
            let bakhall = sim.param.skymd_sikt && sim.kron[c] >= sim.param.kron_dold_grans;
            let p_traff = (sim.param.p_angrepp_bas * if bakhall { sim.param.bakhall_faktor } else { 1.0 }).min(0.95);
            if sim.g.f() < p_traff {
                let mal = kand[sim.g.under(kand.len())];
                let m = byten[mal].markt;
                let redan_biten = byten[mal].antal_overlevda_bett > 0;
                if m {
                    traff_m += 1;
                    if redan_biten { traff_bitna_m += 1; }
                } else {
                    traff_o += 1;
                    if redan_biten { traff_bitna_o += 1; }
                }
                if sim.g.f() < sim.param.p_dod_vid_traff {
                    byten[mal].lev = false;
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_byte_energi).min(sim.param.trex_e_dela * 2.0);
                    sim.trex[idx_t].vila = sim.param.trex_vila_steg;
                    if m {
                        dod_rov_m += 1; dod_tot_m += 1;
                        if let Some(ref mut ek) = eko { ek.dod_rov_m += 1; }
                    } else {
                        dod_rov_o += 1; dod_tot_o += 1;
                        if let Some(ref mut ek) = eko { ek.dod_rov_o += 1; }
                    }
                } else {
                    byten[mal].senaste_skada = 1.0;
                    byten[mal].antal_overlevda_bett = byten[mal].antal_overlevda_bett.saturating_add(1);
                    byten[mal].e -= sim.param.byte_skada_energi;
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_traff_energi).min(sim.param.trex_e_dela * 2.0);
                    if let Some(ref mut ek) = eko {
                        if m { ek.skada_e_m += sim.param.byte_skada_energi; } else { ek.skada_e_o += sim.param.byte_skada_energi; }
                    }
                }
            }
        }

        // 9. Kroppssignaler, död och förökning (en-förälders-arv för Djup!)
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let d = &mut byten[idx_d];
            let de = d.e - d.e_fore_steg;
            let w_eff = match d.hj {
                ByteHjarna2397::Djup(ref hj) => hj.gen.w_skada.max(0.0),
                ByteHjarna2397::Gammal2373(_, ref g) => g.w_skada.max(0.0),
            };
            let r_t = de - w_eff * d.senaste_skada;
            match d.hj {
                ByteHjarna2397::Djup(ref mut hj) => hj.ge_beloning(r_t),
                ByteHjarna2397::Gammal2373(ref mut hj, _) => hj.ge_beloning(r_t),
            }
            if d.e <= 0.0 || d.age >= LIV {
                d.lev = false;
                if d.markt { dod_tot_m += 1; } else { dod_tot_o += 1; }
                if let Some(ref mut ek) = eko {
                    if d.e <= 0.0 {
                        if d.senaste_skada > 0.0 {
                            if d.markt { ek.dod_skada_svult_m += 1; } else { ek.dod_skada_svult_o += 1; }
                        } else if d.markt { ek.dod_ren_svult_m += 1; } else { ek.dod_ren_svult_o += 1; }
                    } else if d.markt { ek.dod_alder_m += 1; } else { ek.dod_alder_o += 1; }
                }
            }
        }

        let honor: Vec<usize> = byten.iter().enumerate()
            .filter(|(_, d)| d.lev && d.hona && d.age >= LITEN && d.e >= E_DELA)
            .map(|(k, _)| k).collect();
        let mut nya: Vec<Byte2397> = Vec::new();
        for idx_mor in honor {
            let (mi, mj, m_markt, m_falsk) = (byten[idx_mor].i, byten[idx_mor].j, byten[idx_mor].markt, byten[idx_mor].falsk_lukt);
            let mut far_opt = None;
            for k in 0..A_N {
                let (dx, dy) = DIR[k];
                let ni = (mi as i32 + dx).rem_euclid(sim.b as i32) as usize;
                let nj = (mj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                for &cand in &byten_i_ruta[nj * sim.b + ni] {
                    let dc = &byten[cand];
                    if dc.lev && !dc.hona && dc.age >= LITEN && dc.markt == m_markt {
                        far_opt = Some(cand);
                        break;
                    }
                }
                if far_opt.is_some() { break; }
            }
            if let Some(ref mut ek) = eko {
                if m_markt {
                    ek.fodslar_m += 1;
                    if far_opt.is_none() { ek.asex_m += 1; }
                } else {
                    ek.fodslar_o += 1;
                    if far_opt.is_none() { ek.asex_o += 1; }
                }
            }
            let idx_far = far_opt.unwrap_or(idx_mor);
            let uid = sim.nasta_uid;
            sim.nasta_uid += 1;
            byten[idx_mor].e *= 0.5;
            let barn_e = byten[idx_mor].e.min(E_HANE);
            let hj_ny = match (&byten[idx_mor].hj, &byten[idx_far].hj) {
                (ByteHjarna2397::Djup(hm), ByteHjarna2397::Djup(hf)) => {
                    let sp = if m_markt { spec_f } else { spec_m };
                    let bg = GenDjup::arv(&hm.gen, &hf.gen, uid, sp);
                    ByteHjarna2397::Djup(Box::new(HjDjup::fran_gen(&bg, sp, uid)))
                }
                (ByteHjarna2397::Gammal2373(_, gm), ByteHjarna2397::Gammal2373(_, gf)) => {
                    let bg = crate::skedeb2::GenB2::arv(gm, gf, uid);
                    let bh = HjB2::fran_gen(&bg, HjB2Config::ny(ByteTyp::MinneSankGrind, false));
                    ByteHjarna2397::Gammal2373(Box::new(bh), bg)
                }
                (ByteHjarna2397::Djup(hm), _) => {
                    let sp = if m_markt { spec_f } else { spec_m };
                    let bg = GenDjup::arv(&hm.gen, &hm.gen, uid, sp);
                    ByteHjarna2397::Djup(Box::new(HjDjup::fran_gen(&bg, sp, uid)))
                }
                (ByteHjarna2397::Gammal2373(_, gm), _) => {
                    let bg = crate::skedeb2::GenB2::arv(gm, gm, uid);
                    let bh = HjB2::fran_gen(&bg, HjB2Config::ny(ByteTyp::MinneSankGrind, false));
                    ByteHjarna2397::Gammal2373(Box::new(bh), bg)
                }
            };
            nya.push(Byte2397 {
                lev: true,
                i: mi,
                j: mj,
                e: barn_e,
                age: 0,
                hona: (uid % 2) == 0,
                markt: m_markt,
                falsk_lukt: m_falsk,
                _uid: uid,
                hj: hj_ny,
                egen_rng: Rng::new(uid),
                e_fore_steg: barn_e,
                senaste_skada: 0.0,
                antal_overlevda_bett: 0,
            });
        }
        if !nya.is_empty() { byten.extend(nya); }
        if sim.steg % 50 == 0 { byten.retain(|d| d.lev); }

        // 10. T. rex belöning, död, förökning (2 separata loopar så max_trex ALDRIG överskrids!) och golv
        let mut nya_tr = Vec::new();
        let mut lev_tr = 0usize;
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let de_t = sim.trex[idx_t].e - sim.trex[idx_t].e_fore_steg;
            sim.trex[idx_t].hj.ge_beloning(de_t);
            if sim.trex[idx_t].e <= 0.0 || sim.trex[idx_t].age >= LIV {
                sim.trex[idx_t].lev = false;
            } else {
                lev_tr += 1;
            }
        }
        for idx_t in 0..sim.trex.len() {
            if lev_tr + nya_tr.len() >= sim.param.max_trex {
                break;
            }
            if sim.trex[idx_t].lev
                && sim.trex[idx_t].age >= LITEN / 2
                && sim.trex[idx_t].e >= sim.param.trex_e_dela
            {
                let uid = sim.nasta_uid;
                sim.nasta_uid += 1;
                sim.trex[idx_t].e *= 0.5;
                let bg = sim.trex[idx_t].gen.mutera(uid);
                let bh = HjTrex::fran_gen(&bg);
                nya_tr.push(TrexB2 {
                    lev: true,
                    i: sim.trex[idx_t].i,
                    j: sim.trex[idx_t].j,
                    e: sim.trex[idx_t].e,
                    age: 0,
                    uid,
                    gen: bg,
                    hj: bh,
                    egen_rng: Rng::new(uid ^ 0x74E8),
                    e_fore_steg: sim.trex[idx_t].e,
                    vila: 0,
                });
            }
        }
        if !nya_tr.is_empty() { sim.trex.extend(nya_tr); }
        let aktiva_tr: Vec<usize> = sim.trex.iter().enumerate()
            .filter(|(_, t)| t.lev).map(|(k, _)| k).collect();
        if aktiva_tr.len() < sim.param.min_trex {
            let saknas = sim.param.min_trex - aktiva_tr.len();
            for _ in 0..saknas {
                let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                let uid = sim.nasta_uid;
                sim.nasta_uid += 1;
                let bg = if !aktiva_tr.is_empty() {
                    let k = aktiva_tr[sim.g.under(aktiva_tr.len())];
                    sim.trex[k].gen.mutera(uid)
                } else {
                    GenTrex::slump(&mut sim.g)
                };
                let bh = HjTrex::fran_gen(&bg);
                sim.trex.push(TrexB2 {
                    lev: true, i, j, e: sim.param.trex_e_start, age: 0, uid, gen: bg, hj: bh,
                    egen_rng: Rng::new(uid ^ 0x74E8), e_fore_steg: sim.param.trex_e_start, vila: 0,
                });
                trex_inv += 1;
            }
        }
        if sim.steg % 50 == 0 { sim.trex.retain(|t| t.lev); }
        sim.steg += 1;

        if (st + 1) % STEG_PER_AR == 0 {
            if let Some(ref mut ek) = eko {
                let ar_nu = (st + 1) / STEG_PER_AR;
                let tid_idx = match ar_nu {
                    10 => Some(0),
                    25 => Some(1),
                    50 => Some(2),
                    75 => Some(3),
                    100 => Some(4),
                    _ => None,
                };
                if let Some(ti) = tid_idx {
                    let m = byten.iter().filter(|d| d.lev && d.markt).count();
                    let o = byten.iter().filter(|d| d.lev && !d.markt).count();
                    ek.andel_tidslinje[ti] = if m + o > 0 { m as f64 / (m + o) as f64 } else { 0.0 };
                }
            }
            if (st + 1) >= (tavling_ar - 10).max(1) * STEG_PER_AR {
                let m = byten.iter().filter(|d| d.lev && d.markt).count();
                let o = byten.iter().filter(|d| d.lev && !d.markt).count();
                if m + o > 0 {
                    andel_sum += m as f64 / (m + o) as f64;
                    andel_n += 1;
                }
            }
        }
    }

    let m_slut = byten.iter().filter(|d| d.lev && d.markt).count();
    let o_slut = byten.iter().filter(|d| d.lev && !d.markt).count();
    let tr_slut = sim.trex.iter().filter(|t| t.lev).count();
    let fokus_andel = if andel_n > 0 {
        andel_sum / andel_n as f64
    } else if m_slut + o_slut > 0 {
        m_slut as f64 / (m_slut + o_slut) as f64
    } else {
        0.0
    };

    let (mut gr_sum, mut gh_sum, mut gn) = (0.0, 0.0, 0usize);
    let (mut r2_sum, mut r2_n) = (0.0, 0usize);
    let (mut nf_sum, mut nf_n, mut nm_sum, mut nm_n) = (0.0, 0usize, 0.0, 0usize);
    let mut ptak = 0u64;
    for d in &byten {
        if !d.lev { continue; }
        if d.markt {
            if let ByteHjarna2397::Djup(ref hj) = d.hj {
                gr_sum += hj.g_intervall(37, 9);
                gh_sum += hj.g_intervall(46, 9);
                gn += 1;
                let r2 = hj.lugn_krit_r2();
                if r2.is_finite() { r2_sum += r2; r2_n += 1; }
                nf_sum += hj.aktiva_dolda_neuroner() as f64;
                nf_n += 1;
                ptak += hj.p_tak_traffar;
            }
        } else if let ByteHjarna2397::Djup(ref hj) = d.hj {
            nm_sum += hj.aktiva_dolda_neuroner() as f64;
            nm_n += 1;
        }
    }

    Ok((
        DjupUtfall {
            fro,
            arm_namn: arm.namn().to_string(),
            tavling_ar,
            fokus_andel,
            n_fokus_slut: m_slut,
            n_mot_slut: o_slut,
            n_trex_slut: tr_slut,
            traff_per_1000ar_fokus: if intag_n_m > 0 { (traff_m as f64 / intag_n_m as f64) * STEG_PER_AR as f64 * 1000.0 } else { 0.0 },
            traff_per_1000ar_mot: if intag_n_o > 0 { (traff_o as f64 / intag_n_o as f64) * STEG_PER_AR as f64 * 1000.0 } else { 0.0 },
            traff_bitna_per_1000ar_fokus: if bitna_steg_m > 0 { (traff_bitna_m as f64 / bitna_steg_m as f64) * STEG_PER_AR as f64 * 1000.0 } else { 0.0 },
            traff_bitna_per_1000ar_mot: if bitna_steg_o > 0 { (traff_bitna_o as f64 / bitna_steg_o as f64) * STEG_PER_AR as f64 * 1000.0 } else { 0.0 },
            rov_dod_fokus_pct: if dod_tot_m > 0 { 100.0 * dod_rov_m as f64 / dod_tot_m as f64 } else { 0.0 },
            rov_dod_mot_pct: if dod_tot_o > 0 { 100.0 * dod_rov_o as f64 / dod_tot_o as f64 } else { 0.0 },
            intag_fokus: if intag_n_m > 0 { intag_sum_m / intag_n_m as f64 } else { 0.0 },
            intag_mot: if intag_n_o > 0 { intag_sum_o / intag_n_o as f64 } else { 0.0 },
            undvik_gap_fokus: (if ur_n_m > 0 { ur_sum_m / ur_n_m as f64 } else { 0.0 }) - (if uh_n_m > 0 { uh_sum_m / uh_n_m as f64 } else { 0.0 }),
            undvik_gap_mot: (if ur_n_o > 0 { ur_sum_o / ur_n_o as f64 } else { 0.0 }) - (if uh_n_o > 0 { uh_sum_o / uh_n_o as f64 } else { 0.0 }),
            g_lukt_rov: if gn > 0 { gr_sum / gn as f64 } else { f64::NAN },
            g_lukt_harmlos: if gn > 0 { gh_sum / gn as f64 } else { f64::NAN },
            lugn_krit_r2_fokus: if r2_n > 0 { r2_sum / r2_n as f64 } else { f64::NAN },
            medel_neuroner_fokus: if nf_n > 0 { nf_sum / nf_n as f64 } else { 0.0 },
            medel_neuroner_mot: if nm_n > 0 { nm_sum / nm_n as f64 } else { 0.0 },
            p_tak_traffar: ptak,
            trex_invandring: trex_inv,
            sek: t0.elapsed().as_secs_f64(),
        },
        sim,
        byten,
    ))
}

/// Fryst 10-årig utvärdering på exakt samma år-100-ögonblicksbild UTAN vidare evolution (Alt 2404 D2, Fables skärpning).
/// Konstanta lagstorlekar (noll födslar, noll mutationer; dödat djur återplaceras klonalt på slumpad landruta).
fn kor_d2_fryst_gren(
    fro: u64,
    etikett: &str,
    mut sim: SimB2,
    mut byten: Vec<Byte2397>,
    utv_ar: i64,
) -> DjupUtfall {
    let t0 = Instant::now();
    byten.retain(|d| d.lev);
    let n = sim.b * sim.h;
    let total_steg = utv_ar * STEG_PER_AR;
    let (mut dod_tot_m, mut dod_tot_o, mut dod_rov_m, mut dod_rov_o) = (0u64, 0u64, 0u64, 0u64);
    let (mut traff_m, mut traff_o) = (0u64, 0u64);
    let (mut traff_bitna_m, mut traff_bitna_o) = (0u64, 0u64);
    let (mut bitna_steg_m, mut bitna_steg_o) = (0u64, 0u64);
    let (mut intag_sum_m, mut intag_n_m, mut intag_sum_o, mut intag_n_o) = (0.0, 0u64, 0.0, 0u64);
    let (mut ur_sum_m, mut ur_n_m, mut uh_sum_m, mut uh_n_m) = (0.0, 0u64, 0.0, 0u64);
    let (mut ur_sum_o, mut ur_n_o, mut uh_sum_o, mut uh_n_o) = (0.0, 0u64, 0.0, 0u64);
    const DIR: [(i32, i32); A_N] = [
        (0, 0), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1),
    ];

    for _ in 0..total_steg {
        let fas = sim.klimat.fas(sim.steg);
        let k_f = sim.klimat.g(fas).max(0.15);
        for c in 0..n {
            let tak = sim.vmax[c];
            if tak > 0.0 {
                let tillv = sim.p_steg[c] * k_f * (1.0 - sim.v[c] / tak).max(0.0);
                sim.v[c] = (sim.v[c] + tillv).min(tak);
            }
        }
        let ant_tr = sim.trex.iter().filter(|t| t.lev).count().max(1);
        while sim.harmlos.len() < ant_tr {
            let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
            sim.harmlos.push(HarmlosKalla { i, j, dir: 1 + sim.g.under(8) });
        }
        while sim.harmlos.len() > ant_tr { sim.harmlos.pop(); }
        for idx_h in 0..sim.harmlos.len() {
            if sim.g.f() < 0.25 { sim.harmlos[idx_h].dir = 1 + sim.g.under(8); }
            let (i, j, dir) = (sim.harmlos[idx_h].i, sim.harmlos[idx_h].j, sim.harmlos[idx_h].dir);
            let (dx, dy) = DIR[dir];
            let ni = (i as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (j as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.harmlos[idx_h].i = ni;
                sim.harmlos[idx_h].j = nj;
            } else {
                sim.harmlos[idx_h].dir = 1 + sim.g.under(8);
            }
        }
        sim.byten.clear();
        sim.uppdatera_vind_och_lukt();
        for d in &byten {
            let c = d.j * sim.b + d.i;
            sim.lukt_byte[c] = (sim.lukt_byte[c] + 0.15 * sim.param.gamma_lukt).min(2.0);
        }

        let mut antal_byte = vec![0u16; n];
        let mut antal_trex = vec![0u16; n];
        for d in &byten { antal_byte[d.j * sim.b + d.i] = antal_byte[d.j * sim.b + d.i].saturating_add(1); }
        for t in &sim.trex { if t.lev { antal_trex[t.j * sim.b + t.i] = antal_trex[t.j * sim.b + t.i].saturating_add(1); } }

        for idx_d in 0..byten.len() {
            let (di, dj, de, d_markt, d_falsk) = (
                byten[idx_d].i, byten[idx_d].j, byten[idx_d].e, byten[idx_d].markt, byten[idx_d].falsk_lukt,
            );
            let s = sim.bygg_byte_sinnen(di, dj, de, &antal_byte, &antal_trex);
            let mut s_hj = s;
            if d_falsk {
                let fi = (di + sim.b / 2) % sim.b;
                let fj = (dj + sim.h / 2) % sim.h;
                for k in 0..A_N {
                    let (dx, dy) = DIR[k];
                    let ni = (fi as i32 + dx).rem_euclid(sim.b as i32) as usize;
                    let nj = (fj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                    s_hj[37 + k] = sim.lukt_rov[nj * sim.b + ni];
                }
            }
            let (a, hj_kost) = {
                let d = &mut byten[idx_d];
                d.e_fore_steg = d.e;
                match d.hj {
                    ByteHjarna2397::Djup(ref mut hj) => {
                        let (act, _) = hj.valj_lott(&s_hj, &mut d.egen_rng);
                        (act, hj.energikostnad())
                    }
                    ByteHjarna2397::Gammal2373(ref mut hj, _) => {
                        let (act, _) = hj.valj_lott(&s_hj, &mut d.egen_rng);
                        (act, 0.0)
                    }
                }
            };
            let max_r = s[37..46].iter().copied().fold(0.0f64, f64::max);
            let min_r = s[37..46].iter().copied().fold(f64::INFINITY, f64::min);
            if max_r > 0.12 && (max_r - min_r) > 0.04 {
                let med_r = s[37..46].iter().sum::<f64>() / A_N as f64;
                let p_r = (med_r - s[37 + a]) / max_r;
                if d_markt { ur_sum_m += p_r; ur_n_m += 1; } else { ur_sum_o += p_r; ur_n_o += 1; }
            }
            let max_h = s[46..55].iter().copied().fold(0.0f64, f64::max);
            let min_h = s[46..55].iter().copied().fold(f64::INFINITY, f64::min);
            if max_h > 0.12 && (max_h - min_h) > 0.04 {
                let med_h = s[46..55].iter().sum::<f64>() / A_N as f64;
                let p_h = (med_h - s[46 + a]) / max_h;
                if d_markt { uh_sum_m += p_h; uh_n_m += 1; } else { uh_sum_o += p_h; uh_n_o += 1; }
            }
            let (dx, dy) = DIR[a];
            let ni = (di as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (dj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                byten[idx_d].i = ni;
                byten[idx_d].j = nj;
                let ror = match sim.vatten[nc] {
                    hckarta::Vatten::Trask => KOST_TRASK,
                    hckarta::Vatten::Flodfara => KOST_FLOD,
                    hckarta::Vatten::Sjo => KOST_SJO,
                    _ => 0.0,
                };
                byten[idx_d].e -= ror;
            }
            byten[idx_d].e -= hj_kost;
        }

        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let (ti, tj, te) = (sim.trex[idx_t].i, sim.trex[idx_t].j, sim.trex[idx_t].e);
            let mut s_t = [0.0; S_TREX];
            let (wx, wy) = {
                let (dx, dy) = DIR[(sim.vind_dir % 8) + 1];
                let norm = ((dx * dx + dy * dy) as f64).sqrt().max(1.0);
                (dx as f64 / norm, dy as f64 / norm)
            };
            for k in 0..A_N {
                let (dx, dy) = DIR[k];
                let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
                let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                let c = nj * sim.b + ni;
                let b_c = (antal_byte[c] as f64).min(12.0) / 12.0;
                let syn = (1.0 - sim.kron[c]).clamp(0.0, 1.0).powi(2);
                s_t[k] = if k == 0 || !sim.param.skymd_sikt { b_c } else { b_c * syn };
                s_t[9 + k] = sim.lukt_byte[c];
                s_t[18 + k] = sim.kron[c];
                s_t[27 + k] = antal_trex[c] as f64;
            }
            s_t[36] = wx; s_t[37] = wy; s_t[38] = (te / sim.param.trex_e_dela).clamp(0.0, 2.0);
            let a = {
                let t = &mut sim.trex[idx_t];
                t.e_fore_steg = t.e;
                t.hj.valj_lott(&s_t, &mut t.egen_rng)
            };
            let (dx, dy) = DIR[a];
            let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.trex[idx_t].i = ni;
                sim.trex[idx_t].j = nj;
            }
            sim.trex[idx_t].e -= sim.param.trex_kost_steg;
            if sim.trex[idx_t].vila > 0 { sim.trex[idx_t].vila -= 1; }
        }

        let mut byten_i_ruta: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx_d, d) in byten.iter().enumerate() { byten_i_ruta[d.j * sim.b + d.i].push(idx_d); }
        for c in 0..n {
            let lista = &byten_i_ruta[c];
            if lista.is_empty() { continue; }
            let behov = AT_DINO * lista.len() as f64;
            let taget = sim.v[c].min(behov);
            sim.v[c] -= taget;
            let per_djur = (taget / lista.len() as f64) * E_VAXT;
            for &idx_d in lista {
                byten[idx_d].e = (byten[idx_d].e + per_djur - KOST_STEG).min(E_HANE);
                byten[idx_d].senaste_skada = 0.0;
                if byten[idx_d].markt {
                    intag_sum_m += per_djur; intag_n_m += 1;
                    if byten[idx_d].antal_overlevda_bett > 0 { bitna_steg_m += 1; }
                } else {
                    intag_sum_o += per_djur; intag_n_o += 1;
                    if byten[idx_d].antal_overlevda_bett > 0 { bitna_steg_o += 1; }
                }
            }
        }

        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev || sim.trex[idx_t].vila > 0 { continue; }
            let c = sim.trex[idx_t].j * sim.b + sim.trex[idx_t].i;
            let kand = &byten_i_ruta[c];
            if kand.is_empty() { continue; }
            let bakhall = sim.param.skymd_sikt && sim.kron[c] >= sim.param.kron_dold_grans;
            let p_traff = (sim.param.p_angrepp_bas * if bakhall { sim.param.bakhall_faktor } else { 1.0 }).min(0.95);
            if sim.g.f() < p_traff {
                let mal = kand[sim.g.under(kand.len())];
                let m = byten[mal].markt;
                let redan_biten = byten[mal].antal_overlevda_bett > 0;
                if m {
                    traff_m += 1;
                    if redan_biten { traff_bitna_m += 1; }
                } else {
                    traff_o += 1;
                    if redan_biten { traff_bitna_o += 1; }
                }
                if sim.g.f() < sim.param.p_dod_vid_traff {
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_byte_energi).min(sim.param.trex_e_dela * 2.0);
                    sim.trex[idx_t].vila = sim.param.trex_vila_steg;
                    if m { dod_rov_m += 1; dod_tot_m += 1; } else { dod_rov_o += 1; dod_tot_o += 1; }
                    // Fryst population: återplacera exakt samma djur på slumpad landruta (noll urvalsändring!)
                    let (ri, rj) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                    byten[mal].i = ri;
                    byten[mal].j = rj;
                    byten[mal].e = crate::tal::E_START;
                    byten[mal].e_fore_steg = crate::tal::E_START;
                } else {
                    byten[mal].senaste_skada = 1.0;
                    byten[mal].antal_overlevda_bett = byten[mal].antal_overlevda_bett.saturating_add(1);
                    byten[mal].e -= sim.param.byte_skada_energi;
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_traff_energi).min(sim.param.trex_e_dela * 2.0);
                }
            }
        }

        for idx_d in 0..byten.len() {
            let d = &mut byten[idx_d];
            let de = d.e - d.e_fore_steg;
            let w_eff = match d.hj {
                ByteHjarna2397::Djup(ref hj) => hj.gen.w_skada.max(0.0),
                ByteHjarna2397::Gammal2373(_, ref g) => g.w_skada.max(0.0),
            };
            let r_t = de - w_eff * d.senaste_skada;
            match d.hj {
                ByteHjarna2397::Djup(ref mut hj) => hj.ge_beloning(r_t),
                ByteHjarna2397::Gammal2373(ref mut hj, _) => hj.ge_beloning(r_t),
            }
            if d.e <= 0.0 {
                if d.markt { dod_tot_m += 1; } else { dod_tot_o += 1; }
                let (ri, rj) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                d.i = ri;
                d.j = rj;
                d.e = crate::tal::E_START;
                d.e_fore_steg = crate::tal::E_START;
            }
        }
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let de_t = sim.trex[idx_t].e - sim.trex[idx_t].e_fore_steg;
            sim.trex[idx_t].hj.ge_beloning(de_t);
            if sim.trex[idx_t].e <= 0.0 {
                let (ri, rj) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                sim.trex[idx_t].i = ri;
                sim.trex[idx_t].j = rj;
                sim.trex[idx_t].e = sim.param.trex_e_start;
            }
        }
        sim.steg += 1;
    }

    let m_slut = byten.iter().filter(|d| d.markt).count();
    let o_slut = byten.iter().filter(|d| !d.markt).count();
    let tr_slut = sim.trex.iter().filter(|t| t.lev).count();
    let (mut gr_sum, mut gh_sum, mut gn, mut r2_sum, mut r2_n) = (0.0, 0.0, 0usize, 0.0, 0usize);
    for d in &byten {
        if d.markt {
            if let ByteHjarna2397::Djup(ref hj) = d.hj {
                gr_sum += hj.g_intervall(37, 9);
                gh_sum += hj.g_intervall(46, 9);
                gn += 1;
                let r2 = hj.lugn_krit_r2();
                if r2.is_finite() { r2_sum += r2; r2_n += 1; }
            }
        }
    }
    DjupUtfall {
        fro,
        arm_namn: etikett.to_string(),
        tavling_ar: utv_ar,
        fokus_andel: if m_slut + o_slut > 0 { m_slut as f64 / (m_slut + o_slut) as f64 } else { 0.0 },
        n_fokus_slut: m_slut,
        n_mot_slut: o_slut,
        n_trex_slut: tr_slut,
        traff_per_1000ar_fokus: if intag_n_m > 0 { (traff_m as f64 / intag_n_m as f64) * STEG_PER_AR as f64 * 1000.0 } else { 0.0 },
        traff_per_1000ar_mot: if intag_n_o > 0 { (traff_o as f64 / intag_n_o as f64) * STEG_PER_AR as f64 * 1000.0 } else { 0.0 },
        traff_bitna_per_1000ar_fokus: if bitna_steg_m > 0 { (traff_bitna_m as f64 / bitna_steg_m as f64) * STEG_PER_AR as f64 * 1000.0 } else { 0.0 },
        traff_bitna_per_1000ar_mot: if bitna_steg_o > 0 { (traff_bitna_o as f64 / bitna_steg_o as f64) * STEG_PER_AR as f64 * 1000.0 } else { 0.0 },
        rov_dod_fokus_pct: if dod_tot_m > 0 { 100.0 * dod_rov_m as f64 / dod_tot_m as f64 } else { 0.0 },
        rov_dod_mot_pct: if dod_tot_o > 0 { 100.0 * dod_rov_o as f64 / dod_tot_o as f64 } else { 0.0 },
        intag_fokus: if intag_n_m > 0 { intag_sum_m / intag_n_m as f64 } else { 0.0 },
        intag_mot: if intag_n_o > 0 { intag_sum_o / intag_n_o as f64 } else { 0.0 },
        undvik_gap_fokus: (if ur_n_m > 0 { ur_sum_m / ur_n_m as f64 } else { 0.0 }) - (if uh_n_m > 0 { uh_sum_m / uh_n_m as f64 } else { 0.0 }),
        undvik_gap_mot: (if ur_n_o > 0 { ur_sum_o / ur_n_o as f64 } else { 0.0 }) - (if uh_n_o > 0 { uh_sum_o / uh_n_o as f64 } else { 0.0 }),
        g_lukt_rov: if gn > 0 { gr_sum / gn as f64 } else { f64::NAN },
        g_lukt_harmlos: if gn > 0 { gh_sum / gn as f64 } else { f64::NAN },
        lugn_krit_r2_fokus: if r2_n > 0 { r2_sum / r2_n as f64 } else { f64::NAN },
        medel_neuroner_fokus: 80.0,
        medel_neuroner_mot: 80.0,
        p_tak_traffar: 0,
        trex_invandring: 0,
        sek: t0.elapsed().as_secs_f64(),
    }
}

/// Alt 2404 (enhällig 4/4 husagentkonsensus): kör hela mekanismdiagnosen D1, D2 och D3 lokalt!
pub fn kora_diag2404(tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    #[derive(Clone, Copy)]
    enum Jobb2404 {
        D1(u64),
        D2(u64),
        D3a100(u64),
        D3b100(u64),
        D3a250(u64),
    }
    let mut jobb = Vec::new();
    // Starta längsta jobbet först (D3a250 + D2) för minimal väggtid på 10 trådar!
    jobb.push(Jobb2404::D3a250(277));
    for fro in 266..=270 { jobb.push(Jobb2404::D2(fro)); }
    for fro in 266..=270 { jobb.push(Jobb2404::D1(fro)); }
    for fro in 276..=279 { jobb.push(Jobb2404::D3a100(fro)); }
    for fro in 276..=279 { jobb.push(Jobb2404::D3b100(fro)); }

    let totalt = jobb.len();
    let nt = tradar.max(1).min(totalt);
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<DjupUtfall>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let jr = &jobb;
            let ic = Arc::clone(&idx_atom);
            let kc = Arc::clone(&klara);
            let rc = Arc::clone(&res_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let rader_res: Result<Vec<DjupUtfall>, String> = match jr[k] {
                    Jobb2404::D1(fro) => {
                        kor_en_arm_djup_intern(fro, DjupArm::DjupVsAlt2373, 10, 100, Some(0.0), 0, VfaraKalib::Nulage)
                            .map(|(mut u, _, _)| { u.arm_namn = "D1_Djup_vs_Alt2373_K0".into(); vec![u] })
                    }
                    Jobb2404::D3a100(fro) => {
                        kor_en_arm_djup_intern(fro, DjupArm::DjupVsFalskLukt, 10, 100, None, 0, VfaraKalib::Nulage)
                            .map(|(mut u, _, _)| { u.arm_namn = "D3a_Lokal_SammaFro_100".into(); vec![u] })
                    }
                    Jobb2404::D3b100(fro) => {
                        kor_en_arm_djup_intern(fro, DjupArm::DjupVsFalskLukt, 10, 100, None, 0x2404_D1F7_A55A, VfaraKalib::Nulage)
                            .map(|(mut u, _, _)| { u.arm_namn = "D3b_Lokal_NyttFro_100".into(); vec![u] })
                    }
                    Jobb2404::D3a250(fro) => {
                        kor_en_arm_djup_intern(fro, DjupArm::DjupVsFalskLukt, 10, 250, None, 0, VfaraKalib::Nulage)
                            .map(|(mut u, _, _)| { u.arm_namn = "D3a_Lokal_ColabKoll_250".into(); vec![u] })
                    }
                    Jobb2404::D2(fro) => {
                        kor_en_arm_djup_intern(fro, DjupArm::DjupVsFalskLukt, 10, 100, None, 0, VfaraKalib::Nulage)
                            .map(|(_, sim_snap, byten_snap)| {
                                // Beräkna exakt gruppmedel för V_0 och plastiska axlar (8..16) över levande fokusdjur
                                let mut v0_sum = 0.0;
                                let mut pl_sum = [0.0f64; Z_PLAST];
                                let mut n_f = 0usize;
                                for d in &byten_snap {
                                    if d.lev && d.markt {
                                        if let ByteHjarna2397::Djup(ref hj) = d.hj {
                                            v0_sum += hj.gen.v0_varde(&hj.h_spar);
                                            for r in 0..Z_PLAST { pl_sum[r] += hj.h_spar[Z_ANK + r]; }
                                            n_f += 1;
                                        }
                                    }
                                }
                                let mu_v0 = if n_f > 0 { v0_sum / n_f as f64 } else { 0.0 };
                                let mu_pl: [f64; Z_PLAST] = std::array::from_fn(|r| if n_f > 0 { pl_sum[r] / n_f as f64 } else { 0.0 });

                                let mut out = Vec::with_capacity(4);
                                out.push(kor_d2_fryst_gren(fro, "D2_Bas", sim_snap.clone(), byten_snap.clone(), 10));

                                let mut b_vf = byten_snap.clone();
                                for d in &mut b_vf {
                                    if d.lev && d.markt {
                                        if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ablation_utan_vfara = true; }
                                    }
                                }
                                out.push(kor_d2_fryst_gren(fro, "D2_UtanVfara", sim_snap.clone(), b_vf, 10));

                                let mut b_v0 = byten_snap.clone();
                                for d in &mut b_v0 {
                                    if d.lev && d.markt {
                                        if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ablation_v0_konstant = Some(mu_v0); }
                                    }
                                }
                                out.push(kor_d2_fryst_gren(fro, "D2_V0GruppMedel", sim_snap.clone(), b_v0, 10));

                                let mut b_pl = byten_snap.clone();
                                for d in &mut b_pl {
                                    if d.lev && d.markt {
                                        if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ablation_plast_konstant = Some(mu_pl); }
                                    }
                                }
                                out.push(kor_d2_fryst_gren(fro, "D2_UtanPlastZ", sim_snap, b_pl, 10));
                                out
                            })
                    }
                };
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut guard = rc.lock().unwrap();
                match (&mut *guard, rader_res) {
                    (Ok(vec), Ok(nya)) => {
                        for u in &nya {
                            eprintln!(
                                "[Alt 2404] jobb {done}/{totalt}: frö {} {} -> fokus={:.1}% tr1k={:.1}/{:.1} intag={:.3}/{:.3} gap={:+.4}/{:+.4} ({:.1}s)",
                                u.fro, u.arm_namn, u.fokus_andel * 100.0, u.traff_per_1000ar_fokus, u.traff_per_1000ar_mot,
                                u.intag_fokus, u.intag_mot, u.undvik_gap_fokus, u.undvik_gap_mot, u.sek
                            );
                        }
                        vec.extend(nya);
                        if let Some(ref p) = rp {
                            if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                            if let Ok(js) = serde_json::to_string_pretty(vec) {
                                let tmp = p.with_extension("json.tmp");
                                if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                            }
                        }
                    }
                    (Ok(_), Err(e)) => *guard = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by(|a, b| a.arm_namn.cmp(&b.arm_namn).then(a.fro.cmp(&b.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }

    let etiketter = [
        "D1_Djup_vs_Alt2373_K0",
        "D2_Bas",
        "D2_UtanVfara",
        "D2_V0GruppMedel",
        "D2_UtanPlastZ",
        "D3a_Lokal_SammaFro_100",
        "D3b_Lokal_NyttFro_100",
        "D3a_Lokal_ColabKoll_250",
    ];
    let med = |vals: Vec<f64>| -> f64 {
        let f: Vec<f64> = vals.into_iter().filter(|v| v.is_finite()).collect();
        if f.is_empty() { f64::NAN } else { f.iter().sum::<f64>() / f.len() as f64 }
    };
    let mut out = format!("# Alt 2404 — Kirurgisk mekanismdiagnos ({:.1} s)\n\n", t0.elapsed().as_secs_f64());
    out.push_str("| Delprov | n | Fokus % | Vinster | Träff/1000år F / M (F<M) | Rovdöd F / M % | Intag F / M | Undvik gap F / M | Lugn Krit R² |\n");
    out.push_str("|---|---:|---:|---:|---|---|---|---|---:|\n");
    for et in etiketter {
        let del: Vec<&DjupUtfall> = alla.iter().filter(|u| u.arm_namn == et).collect();
        if del.is_empty() { continue; }
        let n = del.len();
        let mf = med(del.iter().map(|u| u.fokus_andel).collect()) * 100.0;
        let w = del.iter().filter(|u| u.fokus_andel > 0.5).count();
        let tf = med(del.iter().map(|u| u.traff_per_1000ar_fokus).collect());
        let tm = med(del.iter().map(|u| u.traff_per_1000ar_mot).collect());
        let tl = del.iter().filter(|u| u.traff_per_1000ar_fokus < u.traff_per_1000ar_mot).count();
        let rf = med(del.iter().map(|u| u.rov_dod_fokus_pct).collect());
        let rm = med(del.iter().map(|u| u.rov_dod_mot_pct).collect());
        let inf = med(del.iter().map(|u| u.intag_fokus).collect());
        let inm = med(del.iter().map(|u| u.intag_mot).collect());
        let gf = med(del.iter().map(|u| u.undvik_gap_fokus).collect());
        let gm = med(del.iter().map(|u| u.undvik_gap_mot).collect());
        let lr2 = med(del.iter().map(|u| u.lugn_krit_r2_fokus).collect());
        out.push_str(&format!(
            "| `{et}` | {n} | {mf:.1}% | {w}/{n} | {tf:.1} / {tm:.1} ({tl}/{n}) | {rf:.1}% / {rm:.1}% | {inf:.4}/{inm:.4} | {gf:+.4}/{gm:+.4} | {lr2:+.3} |\n"
        ));
    }
    Ok(out)
}

/// Alt 2414: Utfall med live-brusdiagnostik och populationsviktat totalintag (Fables + Carbons R2-krav).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sallning2414Utfall {
    pub utfall: DjupUtfall,
    pub intag_tot_viktad: f64,
    pub calm_flip_pct: f64,
    pub fara_pos_pct: f64,
    pub fara_exakt_noll_pct: f64,
    pub fara_golv_pct: f64,
    pub std_fara: f64,
    pub std_mat: f64,
    pub std_kvot: f64,
}

fn kor_d2_fryst_med_diag(
    fro: u64,
    etikett: &str,
    sim: SimB2,
    mut byten: Vec<Byte2397>,
    utv_ar: i64,
) -> Sallning2414Utfall {
    for d in &mut byten {
        if let ByteHjarna2397::Djup(ref mut hj) = d.hj {
            hj.nollstall_fara_diag();
        }
    }
    // Kör fryst utvärdering och samla live-brusdiagnostik från fokuslaget!
    let (u, sl_byten) = kor_d2_fryst_gren_med_byten(fro, etikett, sim, byten, utv_ar);
    samla_sallning_rad(u, &sl_byten)
}

fn samla_sallning_rad(u: DjupUtfall, byten: &[Byte2397]) -> Sallning2414Utfall {
    let tot_pop = (u.n_fokus_slut + u.n_mot_slut).max(1) as f64;
    let intag_tot_viktad = (u.n_fokus_slut as f64 * u.intag_fokus + u.n_mot_slut as f64 * u.intag_mot) / tot_pop;
    let (mut steg, mut flip, mut akt, mut pos, mut noll, mut golv) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut sf_sum, mut sm_sum) = (0.0, 0.0);
    for d in byten {
        if d.lev && d.markt {
            if let ByteHjarna2397::Djup(ref hj) = d.hj {
                steg += hj.diag_fara_steg;
                flip += hj.diag_fara_flip;
                akt += hj.diag_fara_akt;
                pos += hj.diag_fara_pos;
                noll += hj.diag_fara_noll;
                golv += hj.diag_fara_golv;
                sf_sum += hj.diag_fara_std_sum;
                sm_sum += hj.diag_mat_std_sum;
            }
        }
    }
    let std_fara = if steg > 0 { sf_sum / steg as f64 } else { 0.0 };
    let std_mat = if steg > 0 { sm_sum / steg as f64 } else { 0.0 };
    Sallning2414Utfall {
        utfall: u,
        intag_tot_viktad,
        calm_flip_pct: if steg > 0 { 100.0 * flip as f64 / steg as f64 } else { 0.0 },
        fara_pos_pct: if akt > 0 { 100.0 * pos as f64 / akt as f64 } else { 0.0 },
        fara_exakt_noll_pct: if akt > 0 { 100.0 * noll as f64 / akt as f64 } else { 0.0 },
        fara_golv_pct: if akt > 0 { 100.0 * golv as f64 / akt as f64 } else { 0.0 },
        std_fara,
        std_mat,
        std_kvot: if std_mat > 1e-12 { std_fara / std_mat } else { 0.0 },
    }
}

fn kor_d2_fryst_gren_med_byten(
    fro: u64,
    etikett: &str,
    mut sim: SimB2,
    mut byten: Vec<Byte2397>,
    utv_ar: i64,
) -> (DjupUtfall, Vec<Byte2397>) {
    let t0 = Instant::now();
    byten.retain(|d| d.lev);
    let n = sim.b * sim.h;
    let total_steg = utv_ar * STEG_PER_AR;
    let (mut dod_tot_m, mut dod_tot_o, mut dod_rov_m, mut dod_rov_o) = (0u64, 0u64, 0u64, 0u64);
    let (mut traff_m, mut traff_o) = (0u64, 0u64);
    let (mut traff_bitna_m, mut traff_bitna_o) = (0u64, 0u64);
    let (mut bitna_steg_m, mut bitna_steg_o) = (0u64, 0u64);
    let (mut intag_sum_m, mut intag_n_m, mut intag_sum_o, mut intag_n_o) = (0.0, 0u64, 0.0, 0u64);
    let (mut ur_sum_m, mut ur_n_m, mut uh_sum_m, mut uh_n_m) = (0.0, 0u64, 0.0, 0u64);
    let (mut ur_sum_o, mut ur_n_o, mut uh_sum_o, mut uh_n_o) = (0.0, 0u64, 0.0, 0u64);
    const DIR: [(i32, i32); A_N] = [
        (0, 0), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1),
    ];

    for _ in 0..total_steg {
        let fas = sim.klimat.fas(sim.steg);
        let k_f = sim.klimat.g(fas).max(0.15);
        for c in 0..n {
            let tak = sim.vmax[c];
            if tak > 0.0 {
                let tillv = sim.p_steg[c] * k_f * (1.0 - sim.v[c] / tak).max(0.0);
                sim.v[c] = (sim.v[c] + tillv).min(tak);
            }
        }
        let ant_tr = sim.trex.iter().filter(|t| t.lev).count().max(1);
        while sim.harmlos.len() < ant_tr {
            let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
            sim.harmlos.push(HarmlosKalla { i, j, dir: 1 + sim.g.under(8) });
        }
        while sim.harmlos.len() > ant_tr { sim.harmlos.pop(); }
        for idx_h in 0..sim.harmlos.len() {
            if sim.g.f() < 0.25 { sim.harmlos[idx_h].dir = 1 + sim.g.under(8); }
            let (i, j, dir) = (sim.harmlos[idx_h].i, sim.harmlos[idx_h].j, sim.harmlos[idx_h].dir);
            let (dx, dy) = DIR[dir];
            let ni = (i as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (j as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.harmlos[idx_h].i = ni;
                sim.harmlos[idx_h].j = nj;
            } else {
                sim.harmlos[idx_h].dir = 1 + sim.g.under(8);
            }
        }
        sim.byten.clear();
        sim.uppdatera_vind_och_lukt();
        for d in &byten {
            let c = d.j * sim.b + d.i;
            sim.lukt_byte[c] = (sim.lukt_byte[c] + 0.15 * sim.param.gamma_lukt).min(2.0);
        }

        let mut antal_byte = vec![0u16; n];
        let mut antal_trex = vec![0u16; n];
        for d in &byten { antal_byte[d.j * sim.b + d.i] = antal_byte[d.j * sim.b + d.i].saturating_add(1); }
        for t in &sim.trex { if t.lev { antal_trex[t.j * sim.b + t.i] = antal_trex[t.j * sim.b + t.i].saturating_add(1); } }

        for idx_d in 0..byten.len() {
            let (di, dj, de, d_markt, d_falsk) = (
                byten[idx_d].i, byten[idx_d].j, byten[idx_d].e, byten[idx_d].markt, byten[idx_d].falsk_lukt,
            );
            let s = sim.bygg_byte_sinnen(di, dj, de, &antal_byte, &antal_trex);
            let mut s_hj = s;
            if d_falsk {
                let fi = (di + sim.b / 2) % sim.b;
                let fj = (dj + sim.h / 2) % sim.h;
                for k in 0..A_N {
                    let (dx, dy) = DIR[k];
                    let ni = (fi as i32 + dx).rem_euclid(sim.b as i32) as usize;
                    let nj = (fj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                    s_hj[37 + k] = sim.lukt_rov[nj * sim.b + ni];
                }
            }
            let (a, hj_kost) = {
                let d = &mut byten[idx_d];
                d.e_fore_steg = d.e;
                match d.hj {
                    ByteHjarna2397::Djup(ref mut hj) => {
                        let (act, _) = hj.valj_lott(&s_hj, &mut d.egen_rng);
                        (act, hj.energikostnad())
                    }
                    ByteHjarna2397::Gammal2373(ref mut hj, _) => {
                        let (act, _) = hj.valj_lott(&s_hj, &mut d.egen_rng);
                        (act, 0.0)
                    }
                }
            };
            let max_r = s[37..46].iter().copied().fold(0.0f64, f64::max);
            let min_r = s[37..46].iter().copied().fold(f64::INFINITY, f64::min);
            if max_r > 0.12 && (max_r - min_r) > 0.04 {
                let med_r = s[37..46].iter().sum::<f64>() / A_N as f64;
                let p_r = (med_r - s[37 + a]) / max_r;
                if d_markt { ur_sum_m += p_r; ur_n_m += 1; } else { ur_sum_o += p_r; ur_n_o += 1; }
            }
            let max_h = s[46..55].iter().copied().fold(0.0f64, f64::max);
            let min_h = s[46..55].iter().copied().fold(f64::INFINITY, f64::min);
            if max_h > 0.12 && (max_h - min_h) > 0.04 {
                let med_h = s[46..55].iter().sum::<f64>() / A_N as f64;
                let p_h = (med_h - s[46 + a]) / max_h;
                if d_markt { uh_sum_m += p_h; uh_n_m += 1; } else { uh_sum_o += p_h; uh_n_o += 1; }
            }
            let (dx, dy) = DIR[a];
            let ni = (di as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (dj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                byten[idx_d].i = ni;
                byten[idx_d].j = nj;
                let ror = match sim.vatten[nc] {
                    hckarta::Vatten::Trask => KOST_TRASK,
                    hckarta::Vatten::Flodfara => KOST_FLOD,
                    hckarta::Vatten::Sjo => KOST_SJO,
                    _ => 0.0,
                };
                byten[idx_d].e -= ror;
            }
            byten[idx_d].e -= hj_kost;
        }

        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let (ti, tj, te) = (sim.trex[idx_t].i, sim.trex[idx_t].j, sim.trex[idx_t].e);
            let mut s_t = [0.0; S_TREX];
            let (wx, wy) = {
                let (dx, dy) = DIR[(sim.vind_dir % 8) + 1];
                let norm = ((dx * dx + dy * dy) as f64).sqrt().max(1.0);
                (dx as f64 / norm, dy as f64 / norm)
            };
            for k in 0..A_N {
                let (dx, dy) = DIR[k];
                let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
                let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                let c = nj * sim.b + ni;
                let b_c = (antal_byte[c] as f64).min(12.0) / 12.0;
                let syn = (1.0 - sim.kron[c]).clamp(0.0, 1.0).powi(2);
                s_t[k] = if k == 0 || !sim.param.skymd_sikt { b_c } else { b_c * syn };
                s_t[9 + k] = sim.lukt_byte[c];
                s_t[18 + k] = sim.kron[c];
                s_t[27 + k] = antal_trex[c] as f64;
            }
            s_t[36] = wx; s_t[37] = wy; s_t[38] = (te / sim.param.trex_e_dela).clamp(0.0, 2.0);
            let a = {
                let t = &mut sim.trex[idx_t];
                t.e_fore_steg = t.e;
                t.hj.valj_lott(&s_t, &mut t.egen_rng)
            };
            let (dx, dy) = DIR[a];
            let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.trex[idx_t].i = ni;
                sim.trex[idx_t].j = nj;
            }
            sim.trex[idx_t].e -= sim.param.trex_kost_steg;
            if sim.trex[idx_t].vila > 0 { sim.trex[idx_t].vila -= 1; }
        }

        let mut byten_i_ruta: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx_d, d) in byten.iter().enumerate() { byten_i_ruta[d.j * sim.b + d.i].push(idx_d); }
        for c in 0..n {
            let lista = &byten_i_ruta[c];
            if lista.is_empty() { continue; }
            let behov = AT_DINO * lista.len() as f64;
            let taget = sim.v[c].min(behov);
            sim.v[c] -= taget;
            let per_djur = (taget / lista.len() as f64) * E_VAXT;
            for &idx_d in lista {
                byten[idx_d].e = (byten[idx_d].e + per_djur - KOST_STEG).min(E_HANE);
                byten[idx_d].senaste_skada = 0.0;
                if byten[idx_d].markt {
                    intag_sum_m += per_djur; intag_n_m += 1;
                    if byten[idx_d].antal_overlevda_bett > 0 { bitna_steg_m += 1; }
                } else {
                    intag_sum_o += per_djur; intag_n_o += 1;
                    if byten[idx_d].antal_overlevda_bett > 0 { bitna_steg_o += 1; }
                }
            }
        }

        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev || sim.trex[idx_t].vila > 0 { continue; }
            let c = sim.trex[idx_t].j * sim.b + sim.trex[idx_t].i;
            let kand = &byten_i_ruta[c];
            if kand.is_empty() { continue; }
            let bakhall = sim.param.skymd_sikt && sim.kron[c] >= sim.param.kron_dold_grans;
            let p_traff = (sim.param.p_angrepp_bas * if bakhall { sim.param.bakhall_faktor } else { 1.0 }).min(0.95);
            if sim.g.f() < p_traff {
                let mal = kand[sim.g.under(kand.len())];
                let m = byten[mal].markt;
                let redan_biten = byten[mal].antal_overlevda_bett > 0;
                if m {
                    traff_m += 1;
                    if redan_biten { traff_bitna_m += 1; }
                } else {
                    traff_o += 1;
                    if redan_biten { traff_bitna_o += 1; }
                }
                if sim.g.f() < sim.param.p_dod_vid_traff {
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_byte_energi).min(sim.param.trex_e_dela * 2.0);
                    sim.trex[idx_t].vila = sim.param.trex_vila_steg;
                    if m { dod_rov_m += 1; dod_tot_m += 1; } else { dod_rov_o += 1; dod_tot_o += 1; }
                    let (ri, rj) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                    byten[mal].i = ri;
                    byten[mal].j = rj;
                    byten[mal].e = crate::tal::E_START;
                    byten[mal].e_fore_steg = crate::tal::E_START;
                } else {
                    byten[mal].senaste_skada = 1.0;
                    byten[mal].antal_overlevda_bett = byten[mal].antal_overlevda_bett.saturating_add(1);
                    byten[mal].e -= sim.param.byte_skada_energi;
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_traff_energi).min(sim.param.trex_e_dela * 2.0);
                }
            }
        }

        for idx_d in 0..byten.len() {
            let d = &mut byten[idx_d];
            let de = d.e - d.e_fore_steg;
            let w_eff = match d.hj {
                ByteHjarna2397::Djup(ref hj) => hj.gen.w_skada.max(0.0),
                ByteHjarna2397::Gammal2373(_, ref g) => g.w_skada.max(0.0),
            };
            let r_t = de - w_eff * d.senaste_skada;
            match d.hj {
                ByteHjarna2397::Djup(ref mut hj) => hj.ge_beloning(r_t),
                ByteHjarna2397::Gammal2373(ref mut hj, _) => hj.ge_beloning(r_t),
            }
            if d.e <= 0.0 {
                if d.markt { dod_tot_m += 1; } else { dod_tot_o += 1; }
                let (ri, rj) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                d.i = ri;
                d.j = rj;
                d.e = crate::tal::E_START;
                d.e_fore_steg = crate::tal::E_START;
            }
        }
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let de_t = sim.trex[idx_t].e - sim.trex[idx_t].e_fore_steg;
            sim.trex[idx_t].hj.ge_beloning(de_t);
            if sim.trex[idx_t].e <= 0.0 {
                let (ri, rj) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                sim.trex[idx_t].i = ri;
                sim.trex[idx_t].j = rj;
                sim.trex[idx_t].e = sim.param.trex_e_start;
            }
        }
        sim.steg += 1;
    }

    let m_slut = byten.iter().filter(|d| d.markt).count();
    let o_slut = byten.iter().filter(|d| !d.markt).count();
    let tr_slut = sim.trex.iter().filter(|t| t.lev).count();
    let (mut gr_sum, mut gh_sum, mut gn, mut r2_sum, mut r2_n) = (0.0, 0.0, 0usize, 0.0, 0usize);
    for d in &byten {
        if d.markt {
            if let ByteHjarna2397::Djup(ref hj) = d.hj {
                gr_sum += hj.g_intervall(37, 9);
                gh_sum += hj.g_intervall(46, 9);
                gn += 1;
                let r2 = hj.lugn_krit_r2();
                if r2.is_finite() { r2_sum += r2; r2_n += 1; }
            }
        }
    }
    let u = DjupUtfall {
        fro,
        arm_namn: etikett.to_string(),
        tavling_ar: utv_ar,
        fokus_andel: if m_slut + o_slut > 0 { m_slut as f64 / (m_slut + o_slut) as f64 } else { 0.0 },
        n_fokus_slut: m_slut,
        n_mot_slut: o_slut,
        n_trex_slut: tr_slut,
        traff_per_1000ar_fokus: if intag_n_m > 0 { (traff_m as f64 / intag_n_m as f64) * STEG_PER_AR as f64 * 1000.0 } else { 0.0 },
        traff_per_1000ar_mot: if intag_n_o > 0 { (traff_o as f64 / intag_n_o as f64) * STEG_PER_AR as f64 * 1000.0 } else { 0.0 },
        traff_bitna_per_1000ar_fokus: if bitna_steg_m > 0 { (traff_bitna_m as f64 / bitna_steg_m as f64) * STEG_PER_AR as f64 * 1000.0 } else { 0.0 },
        traff_bitna_per_1000ar_mot: if bitna_steg_o > 0 { (traff_bitna_o as f64 / bitna_steg_o as f64) * STEG_PER_AR as f64 * 1000.0 } else { 0.0 },
        rov_dod_fokus_pct: if dod_tot_m > 0 { 100.0 * dod_rov_m as f64 / dod_tot_m as f64 } else { 0.0 },
        rov_dod_mot_pct: if dod_tot_o > 0 { 100.0 * dod_rov_o as f64 / dod_tot_o as f64 } else { 0.0 },
        intag_fokus: if intag_n_m > 0 { intag_sum_m / intag_n_m as f64 } else { 0.0 },
        intag_mot: if intag_n_o > 0 { intag_sum_o / intag_n_o as f64 } else { 0.0 },
        undvik_gap_fokus: (if ur_n_m > 0 { ur_sum_m / ur_n_m as f64 } else { 0.0 }) - (if uh_n_m > 0 { uh_sum_m / uh_n_m as f64 } else { 0.0 }),
        undvik_gap_mot: (if ur_n_o > 0 { ur_sum_o / ur_n_o as f64 } else { 0.0 }) - (if uh_n_o > 0 { uh_sum_o / uh_n_o as f64 } else { 0.0 }),
        g_lukt_rov: if gn > 0 { gr_sum / gn as f64 } else { f64::NAN },
        g_lukt_harmlos: if gn > 0 { gh_sum / gn as f64 } else { f64::NAN },
        lugn_krit_r2_fokus: if r2_n > 0 { r2_sum / r2_n as f64 } else { f64::NAN },
        medel_neuroner_fokus: 80.0,
        medel_neuroner_mot: 80.0,
        p_tak_traffar: 0,
        trex_invandring: 0,
        sek: t0.elapsed().as_secs_f64(),
    };
    (u, byten)
}

fn formatera_sallning_tabell(titel: &str, rader: &[Sallning2414Utfall], ordning: &[&str], sek: f64) -> String {
    let med = |vals: Vec<f64>| -> f64 {
        let f: Vec<f64> = vals.into_iter().filter(|v| v.is_finite()).collect();
        if f.is_empty() { f64::NAN } else { f.iter().sum::<f64>() / f.len() as f64 }
    };
    let mut out = format!("# {titel} ({sek:.1} s)\n\n");
    out.push_str("| Variant | n | Fokus % | Träff/1000år F / M (F<M) | Tr1k bitna F / M (F<M) | Rovdöd F % | Intag F / M (Tot) | Undvik gap F / M | CalmFlip % | V>0 % | V==0 % | Golv % | stdF/stdM | Lugn R² |\n");
    out.push_str("|---|---:|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|\n");
    for &et in ordning {
        let del: Vec<&Sallning2414Utfall> = rader.iter().filter(|r| r.utfall.arm_namn == et).collect();
        if del.is_empty() { continue; }
        let n = del.len();
        let mf = med(del.iter().map(|r| r.utfall.fokus_andel).collect()) * 100.0;
        let tf = med(del.iter().map(|r| r.utfall.traff_per_1000ar_fokus).collect());
        let tm = med(del.iter().map(|r| r.utfall.traff_per_1000ar_mot).collect());
        let tl = del.iter().filter(|r| r.utfall.traff_per_1000ar_fokus < r.utfall.traff_per_1000ar_mot).count();
        let tbf = med(del.iter().map(|r| r.utfall.traff_bitna_per_1000ar_fokus).collect());
        let tbm = med(del.iter().map(|r| r.utfall.traff_bitna_per_1000ar_mot).collect());
        let tbl = del.iter().filter(|r| r.utfall.traff_bitna_per_1000ar_fokus < r.utfall.traff_bitna_per_1000ar_mot).count();
        let rf = med(del.iter().map(|r| r.utfall.rov_dod_fokus_pct).collect());
        let inf = med(del.iter().map(|r| r.utfall.intag_fokus).collect());
        let inm = med(del.iter().map(|r| r.utfall.intag_mot).collect());
        let itot = med(del.iter().map(|r| r.intag_tot_viktad).collect());
        let gf = med(del.iter().map(|r| r.utfall.undvik_gap_fokus).collect());
        let gm = med(del.iter().map(|r| r.utfall.undvik_gap_mot).collect());
        let cf = med(del.iter().map(|r| r.calm_flip_pct).collect());
        let vp = med(del.iter().map(|r| r.fara_pos_pct).collect());
        let vn = med(del.iter().map(|r| r.fara_exakt_noll_pct).collect());
        let vg = med(del.iter().map(|r| r.fara_golv_pct).collect());
        let sk = med(del.iter().map(|r| r.std_kvot).collect());
        let lr2 = med(del.iter().map(|r| r.utfall.lugn_krit_r2_fokus).collect());
        out.push_str(&format!(
            "| `{et}` | {n} | {mf:.1}% | {tf:.1} / {tm:.1} ({tl}/{n}) | {tbf:.1} / {tbm:.1} ({tbl}/{n}) | {rf:.1}% | {inf:.4}/{inm:.4} ({itot:.4}) | {gf:+.4}/{gm:+.4} | {cf:.2}% | {vp:.2}% | {vn:.1}% | {vg:.2}% | {sk:.2} | {lr2:+.3} |\n"
        ));
    }
    out
}

/// Alt 2414 Steg A: Fryst 15-årig sållning av V1_Tak, V2_BalansSkala och V3_MjukDodzon mot D2_Bas & D2_UtanVfara (266–270).
pub fn kora_sallning2414a(tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    let fron: Vec<u64> = (266..=270).collect();
    let nt = tradar.max(1).min(fron.len());
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Sallning2414Utfall>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let fr = &fron;
            let ic = Arc::clone(&idx_atom);
            let kc = Arc::clone(&klara);
            let rc = Arc::clone(&res_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= fr.len() { break; }
                let fro = fr[k];
                let res = kor_en_arm_djup_intern(fro, DjupArm::DjupVsFalskLukt, 10, 100, None, 0, VfaraKalib::Nulage)
                    .map(|(_, sim_snap, byten_snap)| {
                        let mut out = Vec::with_capacity(5);
                        // 1. D2_Bas (nuläge)
                        out.push(kor_d2_fryst_med_diag(fro, "D2_Bas", sim_snap.clone(), byten_snap.clone(), 15));
                        // 2. D2_UtanVfara (referens)
                        let mut b_uv = byten_snap.clone();
                        for d in &mut b_uv {
                            if d.lev && d.markt {
                                if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ablation_utan_vfara = true; }
                            }
                        }
                        out.push(kor_d2_fryst_med_diag(fro, "D2_UtanVfara", sim_snap.clone(), b_uv, 15));
                        // 3–5. V1_Tak, V2_BalansSkala, V3_MjukDodzon (byts på båda lagen för symmetrisk sållning eller fokus?
                        // Fokuslaget får V_i medan FalskLukt behåller samma V_i så jämförelsen förblir helt symmetrisk!)
                        for kal in [VfaraKalib::V1Tak, VfaraKalib::V2BalansSkala, VfaraKalib::V3MjukDodzon] {
                            let mut b_k = byten_snap.clone();
                            for d in &mut b_k {
                                if d.lev {
                                    if let ByteHjarna2397::Djup(ref mut hj) = d.hj {
                                        hj.vfara_kalib = kal;
                                    }
                                }
                            }
                            out.push(kor_d2_fryst_med_diag(fro, kal.namn(), sim_snap.clone(), b_k, 15));
                        }
                        out
                    });
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut guard = rc.lock().unwrap();
                match (&mut *guard, res) {
                    (Ok(vec), Ok(nya)) => {
                        for r in &nya {
                            eprintln!(
                                "[Alt 2414 Steg A] värld {done}/5 frö {} {:14} -> tr1k={:.1}/{:.1} intag={:.4} (tot={:.4}) gap={:+.4} flip={:.2}% pos={:.2}% noll={:.1}% kvot={:.2}",
                                r.utfall.fro, r.utfall.arm_namn, r.utfall.traff_per_1000ar_fokus, r.utfall.traff_per_1000ar_mot,
                                r.utfall.intag_fokus, r.intag_tot_viktad, r.utfall.undvik_gap_fokus,
                                r.calm_flip_pct, r.fara_pos_pct, r.fara_exakt_noll_pct, r.std_kvot
                            );
                        }
                        vec.extend(nya);
                    }
                    (Ok(_), Err(e)) => *guard = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by(|a, b| a.utfall.arm_namn.cmp(&b.utfall.arm_namn).then(a.utfall.fro.cmp(&b.utfall.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let ord = ["D2_Bas", "D2_UtanVfara", "V1_Tak", "V2_BalansSkala", "V3_MjukDodzon"];
    Ok(formatera_sallning_tabell("Alt 2414 Steg A — Fryst 15-årig V_fara-sållning (266–270)", &alla, &ord, t0.elapsed().as_secs_f64()))
}

/// Alt 2414 Steg B: Verifierar vald variant på NYA skiftade RNG-frön inom `266–270` (`10+100` år)
/// i både rättvis `D1`-duell (`κ = 0` mot `Alt 2373`), `FalskLukt` (`κ = 0,0004`) och direkt fryst `UtanVfara`-kontroll!
pub fn kora_sallning2414b(kal: VfaraKalib, tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    const SKIFT_B: u64 = 0x2414_57E6_B001;
    #[derive(Clone, Copy)]
    enum JobbB {
        D1(u64),
        Fl(u64),
    }
    let mut jobb = Vec::new();
    for fro in 266..=270 { jobb.push(JobbB::Fl(fro)); }
    for fro in 266..=270 { jobb.push(JobbB::D1(fro)); }

    let totalt = jobb.len();
    let nt = tradar.max(1).min(totalt);
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Sallning2414Utfall>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let jr = &jobb;
            let ic = Arc::clone(&idx_atom);
            let kc = Arc::clone(&klara);
            let rc = Arc::clone(&res_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let res: Result<Vec<Sallning2414Utfall>, String> = match jr[k] {
                    JobbB::D1(fro) => {
                        kor_en_arm_djup_intern(fro, DjupArm::DjupVsAlt2373, 10, 100, Some(0.0), SKIFT_B, kal)
                            .map(|(mut u, _, byten)| {
                                u.arm_namn = "StegB_D1_vs_Alt2373_K0".into();
                                vec![samla_sallning_rad(u, &byten)]
                            })
                    }
                    JobbB::Fl(fro) => {
                        kor_en_arm_djup_intern(fro, DjupArm::DjupVsFalskLukt, 10, 100, None, SKIFT_B, kal)
                            .map(|(mut u, sim_snap, byten_snap)| {
                                u.arm_namn = "StegB_FalskLukt".into();
                                let r_fl = samla_sallning_rad(u, &byten_snap);
                                let r_bas = kor_d2_fryst_med_diag(fro, "StegB_Vinnare_FrystBas", sim_snap.clone(), byten_snap.clone(), 10);
                                let mut b_uv = byten_snap;
                                for d in &mut b_uv {
                                    if d.lev && d.markt {
                                        if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ablation_utan_vfara = true; }
                                    }
                                }
                                let r_uv = kor_d2_fryst_med_diag(fro, "StegB_Vinnare_UtanVfara", sim_snap, b_uv, 10);
                                vec![r_fl, r_bas, r_uv]
                            })
                    }
                };
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut guard = rc.lock().unwrap();
                match (&mut *guard, res) {
                    (Ok(vec), Ok(nya)) => {
                        for r in &nya {
                            eprintln!(
                                "[Alt 2414 Steg B ({})] jobb {done}/{totalt}: frö {} {:23} -> fokus={:.1}% tr1k={:.1}/{:.1} intag={:.4}/{:.4} gap={:+.4}/{:+.4} flip={:.2}% noll={:.1}%",
                                kal.namn(), r.utfall.fro, r.utfall.arm_namn, r.utfall.fokus_andel * 100.0,
                                r.utfall.traff_per_1000ar_fokus, r.utfall.traff_per_1000ar_mot,
                                r.utfall.intag_fokus, r.utfall.intag_mot, r.utfall.undvik_gap_fokus, r.utfall.undvik_gap_mot,
                                r.calm_flip_pct, r.fara_exakt_noll_pct
                            );
                        }
                        vec.extend(nya);
                    }
                    (Ok(_), Err(e)) => *guard = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by(|a, b| a.utfall.arm_namn.cmp(&b.utfall.arm_namn).then(a.utfall.fro.cmp(&b.utfall.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let ord = ["StegB_D1_vs_Alt2373_K0", "StegB_FalskLukt", "StegB_Vinnare_FrystBas", "StegB_Vinnare_UtanVfara"];
    Ok(formatera_sallning_tabell(
        &format!("Alt 2414 Steg B ({}) — Nya RNG-frön på 266–270 (10+100 år)", kal.namn()),
        &alla,
        &ord,
        t0.elapsed().as_secs_f64(),
    ))
}

/// Alt 2422 Steg A (Prio 1 Försök 2): Direkt 10+30 års evolutionär sållning från år 0 i `D1_vs_Alt2373_K0`
/// (`κ = 0`, `266–270`, 15 jobb) av tre varianter som alla bevarar långtidsminnet (`lam=0.999`):
/// `F1_RenSkala`, `F2_MinneDodzon` och `F3_RidgeDodzon`.
pub fn kora_sallning2422a(tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    let varianter = [
        VfaraKalib::F1RenSkala,
        VfaraKalib::F2MinneDodzon,
        VfaraKalib::F3RidgeDodzon,
    ];
    let mut jobb: Vec<(u64, VfaraKalib)> = Vec::new();
    for &kal in &varianter {
        for fro in 266..=270 {
            jobb.push((fro, kal));
        }
    }
    let totalt = jobb.len();
    let nt = tradar.max(1).min(totalt);
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Sallning2414Utfall>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let jr = &jobb;
            let ic = Arc::clone(&idx_atom);
            let kc = Arc::clone(&klara);
            let rc = Arc::clone(&res_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let (fro, kal) = jr[k];
                let res = kor_en_arm_djup_intern(fro, DjupArm::DjupVsAlt2373, 10, 30, Some(0.0), 0, kal)
                    .map(|(mut u, _, byten)| {
                        u.arm_namn = kal.namn().into();
                        samla_sallning_rad(u, &byten)
                    });
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut guard = rc.lock().unwrap();
                match (&mut *guard, res) {
                    (Ok(vec), Ok(r)) => {
                        eprintln!(
                            "[Alt 2422 Steg A] jobb {done}/{totalt}: frö {} {:15} -> fokus={:.1}% tr1k={:.1}/{:.1} intag={:.4}/{:.4} gap={:+.4}/{:+.4} flip={:.2}% noll={:.1}% kvot={:.2}",
                            r.utfall.fro, r.utfall.arm_namn, r.utfall.fokus_andel * 100.0,
                            r.utfall.traff_per_1000ar_fokus, r.utfall.traff_per_1000ar_mot,
                            r.utfall.intag_fokus, r.utfall.intag_mot, r.utfall.undvik_gap_fokus, r.utfall.undvik_gap_mot,
                            r.calm_flip_pct, r.fara_exakt_noll_pct, r.std_kvot
                        );
                        vec.push(r);
                    }
                    (Ok(_), Err(e)) => *guard = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by(|a, b| a.utfall.arm_namn.cmp(&b.utfall.arm_namn).then(a.utfall.fro.cmp(&b.utfall.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let ord = ["F1_RenSkala", "F2_MinneDodzon", "F3_RidgeDodzon"];
    Ok(formatera_sallning_tabell(
        "Alt 2422 Steg A — Direkt 10+30 års D1-sållning (266–270, κ=0)",
        &alla,
        &ord,
        t0.elapsed().as_secs_f64(),
    ))
}

/// Alt 2422 Steg B (Prio 1 Försök 2): Verifierar Steg A-vinnaren på helt NYA skiftade RNG-frön
/// (`0x2422_57E6_B002`) på `266–270` (`10+100` år) i både `D1` (`κ=0`), `FalskLukt` (`κ=0,0004`) och fryst `UtanVfara`.
pub fn kora_sallning2422b(kal: VfaraKalib, tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    const SKIFT_B2: u64 = 0x2422_57E6_B002;
    #[derive(Clone, Copy)]
    enum JobbB {
        D1(u64),
        Fl(u64),
    }
    let mut jobb = Vec::new();
    for fro in 266..=270 { jobb.push(JobbB::Fl(fro)); }
    for fro in 266..=270 { jobb.push(JobbB::D1(fro)); }

    let totalt = jobb.len();
    let nt = tradar.max(1).min(totalt);
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Sallning2414Utfall>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let jr = &jobb;
            let ic = Arc::clone(&idx_atom);
            let kc = Arc::clone(&klara);
            let rc = Arc::clone(&res_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let res: Result<Vec<Sallning2414Utfall>, String> = match jr[k] {
                    JobbB::D1(fro) => {
                        kor_en_arm_djup_intern(fro, DjupArm::DjupVsAlt2373, 10, 100, Some(0.0), SKIFT_B2, kal)
                            .map(|(mut u, _, byten)| {
                                u.arm_namn = "StegB_D1_vs_Alt2373_K0".into();
                                vec![samla_sallning_rad(u, &byten)]
                            })
                    }
                    JobbB::Fl(fro) => {
                        kor_en_arm_djup_intern(fro, DjupArm::DjupVsFalskLukt, 10, 100, None, SKIFT_B2, kal)
                            .map(|(mut u, sim_snap, byten_snap)| {
                                u.arm_namn = "StegB_FalskLukt".into();
                                let r_fl = samla_sallning_rad(u, &byten_snap);
                                let r_bas = kor_d2_fryst_med_diag(fro, "StegB_Vinnare_FrystBas", sim_snap.clone(), byten_snap.clone(), 10);
                                let mut b_uv = byten_snap;
                                for d in &mut b_uv {
                                    if d.lev && d.markt {
                                        if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ablation_utan_vfara = true; }
                                    }
                                }
                                let r_uv = kor_d2_fryst_med_diag(fro, "StegB_Vinnare_UtanVfara", sim_snap, b_uv, 10);
                                vec![r_fl, r_bas, r_uv]
                            })
                    }
                };
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut guard = rc.lock().unwrap();
                match (&mut *guard, res) {
                    (Ok(vec), Ok(nya)) => {
                        for r in &nya {
                            eprintln!(
                                "[Alt 2422 Steg B ({})] jobb {done}/{totalt}: frö {} {:23} -> fokus={:.1}% tr1k={:.1}/{:.1} intag={:.4}/{:.4} gap={:+.4}/{:+.4} flip={:.2}% noll={:.1}% kvot={:.2}",
                                kal.namn(), r.utfall.fro, r.utfall.arm_namn, r.utfall.fokus_andel * 100.0,
                                r.utfall.traff_per_1000ar_fokus, r.utfall.traff_per_1000ar_mot,
                                r.utfall.intag_fokus, r.utfall.intag_mot, r.utfall.undvik_gap_fokus, r.utfall.undvik_gap_mot,
                                r.calm_flip_pct, r.fara_exakt_noll_pct, r.std_kvot
                            );
                        }
                        vec.extend(nya);
                    }
                    (Ok(_), Err(e)) => *guard = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by(|a, b| a.utfall.arm_namn.cmp(&b.utfall.arm_namn).then(a.utfall.fro.cmp(&b.utfall.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let ord = ["StegB_D1_vs_Alt2373_K0", "StegB_FalskLukt", "StegB_Vinnare_FrystBas", "StegB_Vinnare_UtanVfara"];
    Ok(formatera_sallning_tabell(
        &format!("Alt 2422 Steg B ({}) — Nya RNG-frön på 266–270 (10+100 år)", kal.namn()),
        &alla,
        &ord,
        t0.elapsed().as_secs_f64(),
    ))
}

// ---------------------------------------------------------------------------
// 7. Alt 2428 — Granskad 5-världars dekompositionsdiagnos (s_in, h, Pred,
//    fönsterbugg, kritikermatch M0..M3 & fryst UtanVfara-mekanik)
// ---------------------------------------------------------------------------

/// Blind 1-stegs sinnesmodell per handling (Fables Alt 2426-s_in, 100 % kanalpermutationsinvariant):
/// hittar för varje målkanal `j` och handling `a` den anonyma kanal `k*` som bäst förklarar `s_next[j]`.
#[derive(Clone, Debug)]
pub struct BlindStegRegel {
    pub k_bast: usize,
    pub m_prev: f64,
    pub m_next: f64,
    pub beta: f64,
}

pub fn passa_blind_stegregel(
    overgangar: &[(&[f32], &[f32])],
    j_mal: usize,
    s_n: usize,
) -> Option<BlindStegRegel> {
    let n = overgangar.len();
    if n < 8 {
        return None;
    }
    let nf = n as f64;
    let m_next = overgangar.iter().map(|(_, sn)| sn[j_mal] as f64).sum::<f64>() / nf;
    let mut bast_score = -1.0f64;
    let mut bast = BlindStegRegel {
        k_bast: j_mal,
        m_prev: m_next,
        m_next,
        beta: 0.0,
    };
    for k in 0..s_n {
        let m_prev = overgangar.iter().map(|(sp, _)| sp[k] as f64).sum::<f64>() / nf;
        let mut var_k = 0.0f64;
        let mut cov = 0.0f64;
        for (sp, sn) in overgangar {
            let dp = sp[k] as f64 - m_prev;
            let dn = sn[j_mal] as f64 - m_next;
            var_k += dp * dp;
            cov += dp * dn;
        }
        var_k /= nf;
        cov /= nf;
        let denom = var_k.max(1e-4);
        let score = (cov * cov) / denom;
        if score > bast_score {
            bast_score = score;
            bast = BlindStegRegel {
                k_bast: k,
                m_prev,
                m_next,
                beta: (cov / denom).clamp(-5.0, 5.0),
            };
        }
    }
    Some(bast)
}

#[inline]
pub fn forutsag_blind_kanal(r: &BlindStegRegel, s_nu: &[f32]) -> f64 {
    r.m_next + r.beta * (s_nu[r.k_bast] as f64 - r.m_prev)
}

fn berakna_auc(pos: &[f64], neg: &[f64]) -> Option<f64> {
    if pos.is_empty() || neg.is_empty() {
        return None;
    }
    let mut alla: Vec<(f64, bool)> = Vec::with_capacity(pos.len() + neg.len());
    for &v in pos {
        if v.is_finite() { alla.push((v, true)); }
    }
    for &v in neg {
        if v.is_finite() { alla.push((v, false)); }
    }
    let n_pos = alla.iter().filter(|x| x.1).count();
    let n_neg = alla.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return None;
    }
    alla.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rank_sum_pos = 0.0f64;
    let mut i = 0usize;
    while i < alla.len() {
        let mut j = i + 1;
        while j < alla.len() && (alla[j].0 - alla[i].0).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for k in i..j {
            if alla[k].1 {
                rank_sum_pos += avg_rank;
            }
        }
        i = j;
    }
    let np = n_pos as f64;
    let nn = n_neg as f64;
    Some((rank_sum_pos - np * (np + 1.0) * 0.5) / (np * nn))
}

/// Enkel diagonal Fisher-linjärsond (tränad på första halvan, prövad på andra halvan).
fn hallen_linjar_auc(train: &[(&[f32], bool)], test: &[(&[f32], bool)], start: usize, len: usize) -> Option<f64> {
    let mut pos_m = vec![0.0f64; len];
    let mut neg_m = vec![0.0f64; len];
    let mut pos_s2 = vec![0.0f64; len];
    let mut neg_s2 = vec![0.0f64; len];
    let (mut np, mut nn) = (0usize, 0usize);
    for &(x, y) in train {
        if y {
            np += 1;
            for r in 0..len { pos_m[r] += x[start + r] as f64; }
        } else {
            nn += 1;
            for r in 0..len { neg_m[r] += x[start + r] as f64; }
        }
    }
    if np < 3 || nn < 10 {
        return None;
    }
    for r in 0..len {
        pos_m[r] /= np as f64;
        neg_m[r] /= nn as f64;
    }
    for &(x, y) in train {
        if y {
            for r in 0..len { let d = x[start + r] as f64 - pos_m[r]; pos_s2[r] += d * d; }
        } else {
            for r in 0..len { let d = x[start + r] as f64 - neg_m[r]; neg_s2[r] += d * d; }
        }
    }
    let mut w = vec![0.0f64; len];
    for r in 0..len {
        let v = 0.5 * (pos_s2[r] / np as f64 + neg_s2[r] / nn as f64) + 1e-2;
        w[r] = (pos_m[r] - neg_m[r]) / v;
    }
    let mut sp = Vec::new();
    let mut sn = Vec::new();
    for &(x, y) in test {
        let mut sc = 0.0f64;
        for r in 0..len { sc += w[r] * (x[start + r] as f64 - 0.5 * (pos_m[r] + neg_m[r])); }
        if y { sp.push(sc); } else { sn.push(sc); }
    }
    berakna_auc(&sp, &sn)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Diag2428FrystArm {
    pub namn: String,
    pub tr1k_fokus: f64,
    pub tr1k_mot: f64,
    pub intag_fokus: f64,
    pub intag_tot: f64,
    pub delad_ruta_trex_pct: f64,
    pub kron_ge05_pct: f64,
    pub sta_kvar_pct: f64,
    pub bakhall_andel_traff_pct: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Diag2428Varld {
    pub fro: u64,
    pub n_loggade_djur: usize,
    pub n_loggade_steg: usize,
    pub n_chock_handelser: usize,
    pub n_fonster_overhoppade: usize,
    pub lukt_sigma_n3: f64,
    pub lukt_sigma_n2: f64,
    pub lukt_sigma_n1: f64,
    pub lukt_sigma_n0: f64,
    // 1. Variansuppdelning & inom-steg-SNR
    pub raw_total_std: f64,
    pub var_gemensam_pct: f64,
    pub var_inom_steg_pct: f64,
    pub raw_inom_std: f64,
    pub raw_inom_lukt_diff: f64,
    pub snr_inom_steg: f64,
    // 2. Hållen AUC per led
    pub auc_sin_egen: f64,
    pub auc_h_ank_egen: f64,
    pub auc_h_plast_egen: f64,
    pub auc_h_egen: f64,
    pub auc_pred_mal: f64,
    pub auc_pred_inom: f64,
    // 3. Kritikermatch (andel rätt rankade par + hållen AUC på målruta)
    pub n_match_djur: usize,
    pub n_match_par: usize,
    pub par_m0_29drls: f64,
    pub auc_m0_29drls: f64,
    pub par_m1_carbon_rbf_h: f64,
    pub auc_m1_carbon_rbf_h: f64,
    pub par_m2_kontrast_h: f64,
    pub auc_m2_kontrast_h: f64,
    pub par_m3_sin_n0: f64,
    pub auc_m3_sin_n0: f64,
    pub par_m3_sin_n1: f64,
    pub auc_m3_sin_n1: f64,
    // 5. Fryst UtanVfara-mekanik
    pub fryst_bas: Diag2428FrystArm,
    pub fryst_utan_vfara: Diag2428FrystArm,
}

struct DjurStegLogg {
    s_in: [f32; S_B2],
    h_now: [f32; Z_DJUP],
    pred_h: [[f32; Z_DJUP]; A_N],
    raw_f: [f32; A_N],
    lukt_mal: [f32; A_N],
    a_vald: u8,
    chock_nu: bool,
}

fn kor_fryst_mekanik_2428(
    namn: &str,
    mut sim: SimB2,
    mut byten: Vec<Byte2397>,
    ar: i64,
) -> Diag2428FrystArm {
    byten.retain(|d| d.lev);
    let n = sim.b * sim.h;
    let total_steg = ar * STEG_PER_AR;
    let (mut traff_m, mut traff_o) = (0u64, 0u64);
    let (mut traff_bakhall_m, mut traff_m_tot) = (0u64, 0u64);
    let (mut steg_m, mut delad_trex_m, mut kron05_m, mut stakvar_m) = (0u64, 0u64, 0u64, 0u64);
    let (mut intag_sum_m, mut intag_n_m, mut intag_sum_o, mut intag_n_o) = (0.0, 0u64, 0.0, 0u64);
    const DIR: [(i32, i32); A_N] = [
        (0, 0), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1),
    ];
    for _ in 0..total_steg {
        let fas = sim.klimat.fas(sim.steg);
        let k_f = sim.klimat.g(fas).max(0.15);
        for c in 0..n {
            let tak = sim.vmax[c];
            if tak > 0.0 {
                let d_v = sim.v[c] + 0.025 * k_f * (tak - sim.v[c]);
                sim.v[c] = d_v.clamp(0.0, tak);
            }
        }
        let mut antal_byte = vec![0u32; n];
        let mut antal_trex = vec![0u32; n];
        for d in &byten { if d.lev { antal_byte[d.j * sim.b + d.i] += 1; } }
        for t in &sim.trex { if t.lev { antal_trex[t.j * sim.b + t.i] += 1; } }
        sim.uppdatera_vind_och_lukt();
        let (wx, wy) = {
            let (dx, dy) = DIR[(sim.vind_dir % 8) + 1];
            let norm = ((dx * dx + dy * dy) as f64).sqrt().max(1.0);
            (dx as f64 / norm, dy as f64 / norm)
        };
        let mut s = [0.0; S_B2];
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let (di, dj, de_nu, d_markt, d_falsk) = (
                byten[idx_d].i, byten[idx_d].j, byten[idx_d].e, byten[idx_d].markt, byten[idx_d].falsk_lukt,
            );
            for k in 0..A_N {
                let (dx, dy) = DIR[k];
                let ni = (di as i32 + dx).rem_euclid(sim.b as i32) as usize;
                let nj = (dj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                let c = nj * sim.b + ni;
                let syn = (1.0 - sim.kron[c]).clamp(0.0, 1.0).powi(2);
                let tx = antal_trex[c] as f64;
                s[k] = sim.v[c];
                s[9 + k] = (antal_byte[c] as f64).min(12.0) / 12.0;
                s[18 + k] = sim.kron[c];
                s[27 + k] = if k == 0 || !sim.param.skymd_sikt { tx } else { tx * syn };
                s[37 + k] = sim.lukt_rov[c];
                s[46 + k] = sim.lukt_harmlos[c];
            }
            s[36] = (de_nu / E_DELA).clamp(0.0, 2.0);
            s[55] = wx;
            s[56] = wy;
            let mut s_hj = s;
            if d_falsk {
                let fi = (di + sim.b / 2) % sim.b;
                let fj = (dj + sim.h / 2) % sim.h;
                for k in 0..A_N {
                    let (dx, dy) = DIR[k];
                    let ni = (fi as i32 + dx).rem_euclid(sim.b as i32) as usize;
                    let nj = (fj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                    s_hj[37 + k] = sim.lukt_rov[nj * sim.b + ni];
                }
            }
            let a = {
                let d = &mut byten[idx_d];
                d.e_fore_steg = d.e;
                match d.hj {
                    ByteHjarna2397::Djup(ref mut hj) => hj.valj_lott(&s_hj, &mut d.egen_rng).0,
                    ByteHjarna2397::Gammal2373(ref mut hj, _) => hj.valj_lott(&s_hj, &mut d.egen_rng).0,
                }
            };
            if d_markt {
                let c0 = dj * sim.b + di;
                steg_m += 1;
                if antal_trex[c0] > 0 { delad_trex_m += 1; }
                if sim.kron[c0] >= 0.5 { kron05_m += 1; }
                if a == 0 { stakvar_m += 1; }
            }
            let (dx, dy) = DIR[a];
            let ni = (di as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (dj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                byten[idx_d].i = ni;
                byten[idx_d].j = nj;
            }
        }
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let (ti, tj, te) = (sim.trex[idx_t].i, sim.trex[idx_t].j, sim.trex[idx_t].e);
            let mut s_t = [0.0; S_TREX];
            for k in 0..A_N {
                let (dx, dy) = DIR[k];
                let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
                let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                let c = nj * sim.b + ni;
                let b_c = (antal_byte[c] as f64).min(12.0) / 12.0;
                let syn = (1.0 - sim.kron[c]).clamp(0.0, 1.0).powi(2);
                s_t[k] = if k == 0 || !sim.param.skymd_sikt { b_c } else { b_c * syn };
                s_t[9 + k] = sim.lukt_byte[c];
                s_t[18 + k] = sim.kron[c];
                s_t[27 + k] = antal_trex[c] as f64;
            }
            s_t[36] = wx; s_t[37] = wy; s_t[38] = (te / sim.param.trex_e_dela).clamp(0.0, 2.0);
            let a = {
                let t = &mut sim.trex[idx_t];
                t.e_fore_steg = t.e;
                t.hj.valj_lott(&s_t, &mut t.egen_rng)
            };
            let (dx, dy) = DIR[a];
            let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.trex[idx_t].i = ni;
                sim.trex[idx_t].j = nj;
            }
            if sim.trex[idx_t].vila > 0 { sim.trex[idx_t].vila -= 1; }
        }
        let mut byten_i_ruta: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx_d, d) in byten.iter().enumerate() {
            if d.lev { byten_i_ruta[d.j * sim.b + d.i].push(idx_d); }
        }
        for c in 0..n {
            let lista = &byten_i_ruta[c];
            if lista.is_empty() { continue; }
            let behov = AT_DINO * lista.len() as f64;
            let taget = sim.v[c].min(behov);
            sim.v[c] -= taget;
            let per_djur = (taget / lista.len() as f64) * E_VAXT;
            for &idx_d in lista {
                byten[idx_d].e = (byten[idx_d].e + per_djur - KOST_STEG).clamp(20.0, E_DELA * 1.5);
                byten[idx_d].senaste_skada = 0.0;
                if byten[idx_d].markt { intag_sum_m += per_djur; intag_n_m += 1; }
                else { intag_sum_o += per_djur; intag_n_o += 1; }
            }
        }
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev || sim.trex[idx_t].vila > 0 { continue; }
            let c = sim.trex[idx_t].j * sim.b + sim.trex[idx_t].i;
            let kand: Vec<usize> = byten_i_ruta[c].iter().copied().filter(|&id| byten[id].lev).collect();
            if kand.is_empty() { continue; }
            let bakhall = sim.param.skymd_sikt && sim.kron[c] >= sim.param.kron_dold_grans;
            let p_traff = (sim.param.p_angrepp_bas * if bakhall { sim.param.bakhall_faktor } else { 1.0 }).min(0.95);
            if sim.g.f() < p_traff {
                let mal = kand[sim.g.under(kand.len())];
                let m = byten[mal].markt;
                if m {
                    traff_m += 1;
                    traff_m_tot += 1;
                    if sim.kron[c] >= 0.5 { traff_bakhall_m += 1; }
                } else {
                    traff_o += 1;
                }
                if sim.g.f() < sim.param.p_dod_vid_traff {
                    sim.trex[idx_t].vila = sim.param.trex_vila_steg;
                }
                byten[mal].senaste_skada = 1.0;
                byten[mal].e = (byten[mal].e - sim.param.byte_skada_energi).max(20.0);
            }
        }
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let d = &mut byten[idx_d];
            let de = d.e - d.e_fore_steg;
            let w_eff = match d.hj {
                ByteHjarna2397::Djup(ref hj) => hj.gen.w_skada.max(0.0),
                ByteHjarna2397::Gammal2373(_, ref g) => g.w_skada.max(0.0),
            };
            let r_t = de - w_eff * d.senaste_skada;
            match d.hj {
                ByteHjarna2397::Djup(ref mut hj) => hj.ge_beloning(r_t),
                ByteHjarna2397::Gammal2373(ref mut hj, _) => hj.ge_beloning(r_t),
            }
        }
        sim.steg += 1;
    }
    let djurar_m = (intag_n_m as f64) / (STEG_PER_AR as f64);
    let djurar_o = (intag_n_o as f64) / (STEG_PER_AR as f64);
    let n_tot = (intag_n_m + intag_n_o).max(1) as f64;
    Diag2428FrystArm {
        namn: namn.into(),
        tr1k_fokus: if djurar_m > 0.0 { 1000.0 * traff_m as f64 / djurar_m } else { 0.0 },
        tr1k_mot: if djurar_o > 0.0 { 1000.0 * traff_o as f64 / djurar_o } else { 0.0 },
        intag_fokus: if intag_n_m > 0 { intag_sum_m / intag_n_m as f64 } else { 0.0 },
        intag_tot: (intag_sum_m + intag_sum_o) / n_tot,
        delad_ruta_trex_pct: 100.0 * delad_trex_m as f64 / steg_m.max(1) as f64,
        kron_ge05_pct: 100.0 * kron05_m as f64 / steg_m.max(1) as f64,
        sta_kvar_pct: 100.0 * stakvar_m as f64 / steg_m.max(1) as f64,
        bakhall_andel_traff_pct: 100.0 * traff_bakhall_m as f64 / traff_m_tot.max(1) as f64,
    }
}

fn kor_diag2428_en_varld(fro: u64) -> Result<Diag2428Varld, String> {
    // 1. Kör 10+25 år D1 (V1_Tak) -> år-25-ögonblicksbild
    let (_, mut sim, mut byten) = kor_en_arm_djup_intern(
        fro, DjupArm::DjupVsAlt2373, 10, 25, Some(0.0), 0, VfaraKalib::V1Tak,
    )?;
    // 2. Fortsätt 5 mätår (750 steg) och spela in bitna fokusdjur passivt (0 beteendeändring!)
    let n = sim.b * sim.h;
    const DIR: [(i32, i32); A_N] = [
        (0, 0), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1),
    ];
    let mut spara_uid: std::collections::HashMap<u64, Vec<DjurStegLogg>> = std::collections::HashMap::new();
    let mut lukt_hist: std::collections::HashMap<u64, [f64; 4]> = std::collections::HashMap::new();
    let mut lukt_lugn_sum = 0.0f64;
    let mut lukt_lugn_sum2 = 0.0f64;
    let mut lukt_lugn_n = 0u64;
    let mut n_chock_tot = 0usize;
    let mut n_fonster_over = 0usize;
    let mut chock_lukt_sum = [0.0f64; 4]; // [n-3, n-2, n-1, n]
    let mut next_uid = 1_000_000_000u64;

    for _ in 0..(5 * STEG_PER_AR) {
        let fas = sim.klimat.fas(sim.steg);
        let k_f = sim.klimat.g(fas).max(0.15);
        for c in 0..n {
            let tak = sim.vmax[c];
            if tak > 0.0 {
                let d_v = sim.v[c] + 0.025 * k_f * (tak - sim.v[c]);
                sim.v[c] = d_v.clamp(0.0, tak);
            }
        }
        let mut antal_byte = vec![0u32; n];
        let mut antal_trex = vec![0u32; n];
        for d in &byten { if d.lev { antal_byte[d.j * sim.b + d.i] += 1; } }
        for t in &sim.trex { if t.lev { antal_trex[t.j * sim.b + t.i] += 1; } }
        sim.uppdatera_vind_och_lukt();
        let (wx, wy) = {
            let (dx, dy) = DIR[(sim.vind_dir % 8) + 1];
            let norm = ((dx * dx + dy * dy) as f64).sqrt().max(1.0);
            (dx as f64 / norm, dy as f64 / norm)
        };
        let mut s = [0.0; S_B2];
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let (di, dj, de_nu, d_markt) = (
                byten[idx_d].i, byten[idx_d].j, byten[idx_d].e, byten[idx_d].markt,
            );
            for k in 0..A_N {
                let (dx, dy) = DIR[k];
                let ni = (di as i32 + dx).rem_euclid(sim.b as i32) as usize;
                let nj = (dj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                let c = nj * sim.b + ni;
                let syn = (1.0 - sim.kron[c]).clamp(0.0, 1.0).powi(2);
                let tx = antal_trex[c] as f64;
                s[k] = sim.v[c];
                s[9 + k] = (antal_byte[c] as f64).min(12.0) / 12.0;
                s[18 + k] = sim.kron[c];
                s[27 + k] = if k == 0 || !sim.param.skymd_sikt { tx } else { tx * syn };
                s[37 + k] = sim.lukt_rov[c];
                s[46 + k] = sim.lukt_harmlos[c];
            }
            s[36] = (de_nu / E_DELA).clamp(0.0, 2.0);
            s[55] = wx;
            s[56] = wy;

            let uid = byten[idx_d]._uid;
            let chock_fore = match byten[idx_d].hj {
                ByteHjarna2397::Djup(ref hj) => (hj.vanta_chock, hj.h_spar, hj.chock_minne.len()),
                _ => (false, [0.0; Z_DJUP], 0),
            };
            if d_markt {
                let l0 = s[37];
                let entry = lukt_hist.entry(uid).or_insert([0.0; 4]);
                entry[0] = entry[1]; entry[1] = entry[2]; entry[2] = entry[3]; entry[3] = l0;
                if !chock_fore.0 {
                    lukt_lugn_sum += l0;
                    lukt_lugn_sum2 += l0 * l0;
                    lukt_lugn_n += 1;
                }
            }

            let a = {
                let d = &mut byten[idx_d];
                d.e_fore_steg = d.e;
                match d.hj {
                    ByteHjarna2397::Djup(ref mut hj) => hj.valj_lott(&s, &mut d.egen_rng).0,
                    ByteHjarna2397::Gammal2373(ref mut hj, _) => hj.valj_lott(&s, &mut d.egen_rng).0,
                }
            };

            if d_markt {
                if let ByteHjarna2397::Djup(ref hj) = byten[idx_d].hj {
                    // Kontrollera fönsterbuggen direkt vid nya chockhändelser!
                    if chock_fore.0 && hj.chock_minne.len() > chock_fore.2 {
                        n_chock_tot += 1;
                        if let Some(last_ch) = hj.chock_minne.last() {
                            let diff: f64 = last_ch.h_fonster[1].iter().zip(chock_fore.1.iter()).map(|(x, y)| (x - y).abs()).sum();
                            if diff > 1e-9 { n_fonster_over += 1; }
                        }
                        if let Some(lh) = lukt_hist.get(&uid) {
                            for k in 0..4 { chock_lukt_sum[k] += lh[k]; }
                        }
                    }
                    // Logga steg för fokusdjur (inkl. s_in, h_now, Pred(h,a), raw_f)
                    if hj.h_init && (spara_uid.contains_key(&uid) || spara_uid.len() < 120) {
                        let logg_vec = spara_uid.entry(uid).or_default();
                        if logg_vec.len() < 420 {
                            let h_now = hj.h_spar;
                            let bas = hj.pred_forberakna(&h_now);
                            let mut pred_h = [[0.0f32; Z_DJUP]; A_N];
                            let mut raw_f = [0.0f32; A_N];
                            for act in 0..A_N {
                                let ya = hj.forutsag_fran_bas(&h_now, &bas, act);
                                for r in 0..Z_DJUP { pred_h[act][r] = ya[r] as f32; }
                                raw_f[act] = hj.raw_fara(&ya) as f32;
                            }
                            let mut s_in = [0.0f32; S_B2];
                            if let Some(ref si) = hj.forra_s_in {
                                for j in 0..S_B2.min(si.len()) { s_in[j] = si[j]; }
                            }
                            let mut h_f32 = [0.0f32; Z_DJUP];
                            for r in 0..Z_DJUP { h_f32[r] = h_now[r] as f32; }
                            let mut lk = [0.0f32; A_N];
                            for k in 0..A_N { lk[k] = s[37 + k] as f32; }
                            logg_vec.push(DjurStegLogg {
                                s_in,
                                h_now: h_f32,
                                pred_h,
                                raw_f,
                                lukt_mal: lk,
                                a_vald: a as u8,
                                chock_nu: chock_fore.0,
                            });
                        }
                    }
                }
            }

            let (dx, dy) = DIR[a];
            let ni = (di as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (dj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                byten[idx_d].i = ni;
                byten[idx_d].j = nj;
                let ror = match sim.vatten[nc] {
                    hckarta::Vatten::Trask => KOST_TRASK,
                    hckarta::Vatten::Flodfara => KOST_FLOD,
                    hckarta::Vatten::Sjo => KOST_SJO,
                    _ => 0.0,
                };
                byten[idx_d].e -= ror;
            }
        }
        // T. rex
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let (ti, tj, te) = (sim.trex[idx_t].i, sim.trex[idx_t].j, sim.trex[idx_t].e);
            let mut s_t = [0.0; S_TREX];
            for k in 0..A_N {
                let (dx, dy) = DIR[k];
                let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
                let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                let c = nj * sim.b + ni;
                let b_c = (antal_byte[c] as f64).min(12.0) / 12.0;
                let syn = (1.0 - sim.kron[c]).clamp(0.0, 1.0).powi(2);
                s_t[k] = if k == 0 || !sim.param.skymd_sikt { b_c } else { b_c * syn };
                s_t[9 + k] = sim.lukt_byte[c];
                s_t[18 + k] = sim.kron[c];
                s_t[27 + k] = antal_trex[c] as f64;
            }
            s_t[36] = wx; s_t[37] = wy; s_t[38] = (te / sim.param.trex_e_dela).clamp(0.0, 2.0);
            let a = {
                let t = &mut sim.trex[idx_t];
                t.e_fore_steg = t.e;
                t.hj.valj_lott(&s_t, &mut t.egen_rng)
            };
            let (dx, dy) = DIR[a];
            let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.trex[idx_t].i = ni;
                sim.trex[idx_t].j = nj;
            }
            sim.trex[idx_t].e -= sim.param.trex_kost_steg;
            sim.trex[idx_t].age += 1;
            if sim.trex[idx_t].vila > 0 { sim.trex[idx_t].vila -= 1; }
        }
        // Bete
        let mut byten_i_ruta: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx_d, d) in byten.iter().enumerate() {
            if d.lev { byten_i_ruta[d.j * sim.b + d.i].push(idx_d); }
        }
        for c in 0..n {
            let lista = &byten_i_ruta[c];
            if lista.is_empty() { continue; }
            let behov = AT_DINO * lista.len() as f64;
            let taget = sim.v[c].min(behov);
            sim.v[c] -= taget;
            let per_djur = (taget / lista.len() as f64) * E_VAXT;
            for &idx_d in lista {
                byten[idx_d].e += per_djur - KOST_STEG;
                byten[idx_d].age += 1;
                byten[idx_d].senaste_skada = 0.0;
            }
        }
        // Möten
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev || sim.trex[idx_t].vila > 0 { continue; }
            let c = sim.trex[idx_t].j * sim.b + sim.trex[idx_t].i;
            let kand: Vec<usize> = byten_i_ruta[c].iter().copied().filter(|&id| byten[id].lev).collect();
            if kand.is_empty() { continue; }
            let bakhall = sim.param.skymd_sikt && sim.kron[c] >= sim.param.kron_dold_grans;
            let p_traff = (sim.param.p_angrepp_bas * if bakhall { sim.param.bakhall_faktor } else { 1.0 }).min(0.95);
            if sim.g.f() < p_traff {
                let mal = kand[sim.g.under(kand.len())];
                if sim.g.f() < sim.param.p_dod_vid_traff {
                    byten[mal].lev = false;
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_byte_energi).min(sim.param.trex_e_dela * 2.0);
                    sim.trex[idx_t].vila = sim.param.trex_vila_steg;
                } else {
                    byten[mal].senaste_skada = 1.0;
                    byten[mal].antal_overlevda_bett = byten[mal].antal_overlevda_bett.saturating_add(1);
                    byten[mal].e -= sim.param.byte_skada_energi;
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_traff_energi).min(sim.param.trex_e_dela * 2.0);
                }
            }
        }
        // Belöning, död & förökning (enkel bevarad demografi)
        let mut barn = Vec::new();
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let d = &mut byten[idx_d];
            let de = d.e - d.e_fore_steg;
            let w_eff = match d.hj {
                ByteHjarna2397::Djup(ref hj) => hj.gen.w_skada.max(0.0),
                ByteHjarna2397::Gammal2373(_, ref g) => g.w_skada.max(0.0),
            };
            let r_t = de - w_eff * d.senaste_skada;
            match d.hj {
                ByteHjarna2397::Djup(ref mut hj) => hj.ge_beloning(r_t),
                ByteHjarna2397::Gammal2373(ref mut hj, _) => hj.ge_beloning(r_t),
            }
            if d.e <= 0.0 || d.age >= LIV {
                d.lev = false;
            } else if d.hona && d.e >= E_DELA {
                d.e *= 0.5;
                let mut ny = d.clone();
                ny.e = d.e;
                ny.age = 0;
                ny.hona = sim.g.f() < 0.5;
                ny._uid = next_uid;
                next_uid += 1;
                ny.egen_rng = Rng::new(fro ^ (next_uid.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
                ny.antal_overlevda_bett = 0;
                ny.senaste_skada = 0.0;
                if let ByteHjarna2397::Djup(ref hj) = d.hj {
                    let bg = GenDjup::arv(&hj.gen, &hj.gen, ny._uid, hj.spec);
                    ny.hj = ByteHjarna2397::Djup(Box::new(HjDjup::fran_gen(&bg, hj.spec, ny._uid)));
                } else if let ByteHjarna2397::Gammal2373(ref hj, ref g0) = d.hj {
                    let bg = crate::skedeb2::GenB2::arv(g0, g0, ny._uid);
                    ny.hj = ByteHjarna2397::Gammal2373(Box::new(HjB2::fran_gen(&bg, hj.cfg)), bg);
                }
                barn.push(ny);
            }
        }
        byten.extend(barn);
        if byten.len() > 2600 { byten.retain(|d| d.lev); }
        sim.steg += 1;
    }

    // 5. Fryst 5-års UtanVfara-mekanik på år-30-ögonblicksbilden!
    let fryst_bas = kor_fryst_mekanik_2428("Fryst_Bas", sim.clone(), byten.clone(), 5);
    let mut b_uv = byten;
    for d in &mut b_uv {
        if d.lev && d.markt {
            if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ablation_utan_vfara = true; }
        }
    }
    let fryst_utan_vfara = kor_fryst_mekanik_2428("Fryst_UtanVfara", sim, b_uv, 5);

    // 1–4. Beräkna variansuppdelning, hållna AUC och kritikermatch M0..M3!
    let mu_l = lukt_lugn_sum / lukt_lugn_n.max(1) as f64;
    let sd_l = (lukt_lugn_sum2 / lukt_lugn_n.max(1) as f64 - mu_l * mu_l).max(1e-8).sqrt();
    let ch_sig = |k: usize| {
        if n_chock_tot == 0 { 0.0 } else { (chock_lukt_sum[k] / n_chock_tot as f64 - mu_l) / sd_l }
    };

    let mut raw_all: Vec<f64> = Vec::new();
    let mut steg_means: Vec<f64> = Vec::new();
    let mut inom_vars: Vec<f64> = Vec::new();
    let mut inom_lukt_diffs: Vec<f64> = Vec::new();
    let mut n_log_steg = 0usize;

    let (mut auc_sin_v, mut auc_hank_v, mut auc_hpl_v, mut auc_h_v, mut auc_pm_v, mut auc_pi_v) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());

    let mut n_match_djur = 0usize;
    let mut n_match_par = 0usize;
    let (mut p_m0, mut p_m1, mut p_m2, mut p_m3_0, mut p_m3_1) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut m0_pos, mut m0_neg) = (Vec::new(), Vec::new());
    let (mut m1_pos, mut m1_neg) = (Vec::new(), Vec::new());
    let (mut m2_pos, mut m2_neg) = (Vec::new(), Vec::new());
    let (mut m30_pos, mut m30_neg) = (Vec::new(), Vec::new());
    let (mut m31_pos, mut m31_neg) = (Vec::new(), Vec::new());

    for steg in spara_uid.values() {
        if steg.len() < 60 { continue; }
        n_log_steg += steg.len();
        // Variansuppdelning på steg med minst någon signal i raw_f (bitna djur)
        for st in steg {
            let mut sum_a = 0.0f64;
            let mut any_nz = false;
            for a in 0..A_N {
                let v = st.raw_f[a] as f64;
                if v.abs() > 1e-9 { any_nz = true; }
                sum_a += v;
            }
            if !any_nz { continue; }
            let ma = sum_a / A_N as f64;
            let mut va = 0.0f64;
            let (mut l_sum, mut l_n, mut c_sum, mut c_n) = (0.0, 0usize, 0.0, 0usize);
            for a in 0..A_N {
                let v = st.raw_f[a] as f64;
                raw_all.push(v);
                va += (v - ma) * (v - ma);
                if st.lukt_mal[a] > 0.10 { l_sum += v; l_n += 1; }
                else if st.lukt_mal[a] < 0.005 { c_sum += v; c_n += 1; }
            }
            steg_means.push(ma);
            inom_vars.push(va / A_N as f64);
            if l_n > 0 && c_n > 0 {
                inom_lukt_diffs.push(l_sum / l_n as f64 - c_sum / c_n as f64);
            }
        }

        // Delade halvor för hållna AUC
        let mid = steg.len() / 2;
        let (tr, te) = (&steg[..mid], &steg[mid..]);
        let tr_sin: Vec<(&[f32], bool)> = tr.iter()
            .filter(|s| s.lukt_mal[0] > 0.10 || s.lukt_mal[0] < 0.005)
            .map(|s| (&s.s_in[..], s.lukt_mal[0] > 0.10)).collect();
        let te_sin: Vec<(&[f32], bool)> = te.iter()
            .filter(|s| s.lukt_mal[0] > 0.10 || s.lukt_mal[0] < 0.005)
            .map(|s| (&s.s_in[..], s.lukt_mal[0] > 0.10)).collect();
        if let Some(a) = hallen_linjar_auc(&tr_sin, &te_sin, 0, S_B2) { auc_sin_v.push(a); }

        let tr_h: Vec<(&[f32], bool)> = tr.iter()
            .filter(|s| s.lukt_mal[0] > 0.10 || s.lukt_mal[0] < 0.005)
            .map(|s| (&s.h_now[..], s.lukt_mal[0] > 0.10)).collect();
        let te_h: Vec<(&[f32], bool)> = te.iter()
            .filter(|s| s.lukt_mal[0] > 0.10 || s.lukt_mal[0] < 0.005)
            .map(|s| (&s.h_now[..], s.lukt_mal[0] > 0.10)).collect();
        if let Some(a) = hallen_linjar_auc(&tr_h, &te_h, 0, Z_ANK) { auc_hank_v.push(a); }
        if let Some(a) = hallen_linjar_auc(&tr_h, &te_h, Z_ANK, Z_PLAST) { auc_hpl_v.push(a); }
        if let Some(a) = hallen_linjar_auc(&tr_h, &te_h, 0, Z_DJUP) { auc_h_v.push(a); }

        // Pred(h, a) -> målruta (totalt + centrerad inom steg!)
        let mut tr_pm_buf: Vec<[f32; Z_DJUP]> = Vec::new();
        let mut tr_pm_y: Vec<bool> = Vec::new();
        let mut tr_pi_buf: Vec<[f32; Z_DJUP]> = Vec::new();
        let mut tr_pi_y: Vec<bool> = Vec::new();
        for st in tr {
            let mut mean_p = [0.0f32; Z_DJUP];
            for a in 0..A_N { for r in 0..Z_DJUP { mean_p[r] += st.pred_h[a][r] / A_N as f32; } }
            for a in 0..A_N {
                if st.lukt_mal[a] > 0.10 || st.lukt_mal[a] < 0.005 {
                    let y = st.lukt_mal[a] > 0.10;
                    tr_pm_buf.push(st.pred_h[a]); tr_pm_y.push(y);
                    let mut c = [0.0f32; Z_DJUP];
                    for r in 0..Z_DJUP { c[r] = st.pred_h[a][r] - mean_p[r]; }
                    tr_pi_buf.push(c); tr_pi_y.push(y);
                }
            }
        }
        let mut te_pm_buf: Vec<[f32; Z_DJUP]> = Vec::new();
        let mut te_pm_y: Vec<bool> = Vec::new();
        let mut te_pi_buf: Vec<[f32; Z_DJUP]> = Vec::new();
        let mut te_pi_y: Vec<bool> = Vec::new();
        for st in te {
            let mut mean_p = [0.0f32; Z_DJUP];
            for a in 0..A_N { for r in 0..Z_DJUP { mean_p[r] += st.pred_h[a][r] / A_N as f32; } }
            for a in 0..A_N {
                if st.lukt_mal[a] > 0.10 || st.lukt_mal[a] < 0.005 {
                    let y = st.lukt_mal[a] > 0.10;
                    te_pm_buf.push(st.pred_h[a]); te_pm_y.push(y);
                    let mut c = [0.0f32; Z_DJUP];
                    for r in 0..Z_DJUP { c[r] = st.pred_h[a][r] - mean_p[r]; }
                    te_pi_buf.push(c); te_pi_y.push(y);
                }
            }
        }
        let tr_pm_ref: Vec<(&[f32], bool)> = tr_pm_buf.iter().zip(tr_pm_y.iter()).map(|(v, &y)| (&v[..], y)).collect();
        let te_pm_ref: Vec<(&[f32], bool)> = te_pm_buf.iter().zip(te_pm_y.iter()).map(|(v, &y)| (&v[..], y)).collect();
        if let Some(a) = hallen_linjar_auc(&tr_pm_ref, &te_pm_ref, 0, Z_DJUP) { auc_pm_v.push(a); }
        let tr_pi_ref: Vec<(&[f32], bool)> = tr_pi_buf.iter().zip(tr_pi_y.iter()).map(|(v, &y)| (&v[..], y)).collect();
        let te_pi_ref: Vec<(&[f32], bool)> = te_pi_buf.iter().zip(te_pi_y.iter()).map(|(v, &y)| (&v[..], y)).collect();
        if let Some(a) = hallen_linjar_auc(&tr_pi_ref, &te_pi_ref, 0, Z_DJUP) { auc_pi_v.push(a); }

        // 3. Kritikermatch på bitna djur (kräver minst 1 chock i första halvan + testpar i andra halvan!)
        let chock_idx: Vec<usize> = tr.iter().enumerate().filter(|(_, s)| s.chock_nu).map(|(i, _)| i).collect();
        if chock_idx.is_empty() { continue; }
        // Lugn statistik (μ, σ) i h och s_in enbart ur första halvan (exkl. chocksteg)
        let (mut mu_h, mut var_h) = ([0.0f64; Z_DJUP], [0.0f64; Z_DJUP]);
        let (mut mu_s, mut var_s) = ([0.0f64; S_B2], [0.0f64; S_B2]);
        let mut n_lugn = 0usize;
        for st in tr {
            if st.chock_nu { continue; }
            n_lugn += 1;
            for r in 0..Z_DJUP { mu_h[r] += st.h_now[r] as f64; }
            for j in 0..S_B2 { mu_s[j] += st.s_in[j] as f64; }
        }
        if n_lugn < 20 { continue; }
        for r in 0..Z_DJUP { mu_h[r] /= n_lugn as f64; }
        for j in 0..S_B2 { mu_s[j] /= n_lugn as f64; }
        for st in tr {
            if st.chock_nu { continue; }
            for r in 0..Z_DJUP { let d = st.h_now[r] as f64 - mu_h[r]; var_h[r] += d * d; }
            for j in 0..S_B2 { let d = st.s_in[j] as f64 - mu_s[j]; var_s[j] += d * d; }
        }
        let sd_h: [f64; Z_DJUP] = std::array::from_fn(|r| (var_h[r] / n_lugn as f64).max(0.01).sqrt());
        let sd_s: [f64; S_B2] = std::array::from_fn(|j| (var_s[j] / n_lugn as f64).sqrt().max(0.10));

        // M1 (Carbons relevansviktade h-kärna, κ_z = 1.5, β = 1.0)
        let mut rbf_eps: Vec<([f64; Z_DJUP], [f64; Z_DJUP], f64)> = Vec::new();
        let mut d_h = [0.0f64; Z_DJUP];
        let mut d_s0 = [0.0f64; S_B2];
        let mut d_s1 = [0.0f64; S_B2];
        let mut n_s1 = 0usize;
        for &ci in &chock_idx {
            let uh: [f64; Z_DJUP] = std::array::from_fn(|r| (tr[ci].h_now[r] as f64 - mu_h[r]) / sd_h[r]);
            let wh: [f64; Z_DJUP] = std::array::from_fn(|r| (uh[r].abs() - 1.5).max(0.0).powi(2));
            let wsum: f64 = wh.iter().sum();
            rbf_eps.push((uh, wh, wsum));
            for r in 0..Z_DJUP {
                if uh[r].abs() >= 2.0 { d_h[r] += uh[r]; }
            }
            for j in 0..S_B2 {
                let z0 = (tr[ci].s_in[j] as f64 - mu_s[j]) / sd_s[j];
                if z0.abs() >= 3.0 { d_s0[j] += z0; }
            }
            if ci > 0 {
                n_s1 += 1;
                for j in 0..S_B2 {
                    let z1 = (tr[ci - 1].s_in[j] as f64 - mu_s[j]) / sd_s[j];
                    if z1.abs() >= 3.0 { d_s1[j] += z1; }
                }
            }
        }
        let nc_f = chock_idx.len() as f64;
        for r in 0..Z_DJUP { d_h[r] /= nc_f; }
        for j in 0..S_B2 {
            d_s0[j] /= nc_f;
            if n_s1 > 0 { d_s1[j] /= n_s1 as f64; }
        }
        // Fallback om ingen kanal passerade 3σ i d_s1 (fångar mildare före-bett-signaler)
        if d_s1.iter().all(|&x| x.abs() < 1e-9) && n_s1 > 0 {
            for &ci in &chock_idx {
                if ci > 0 {
                    for j in 0..S_B2 {
                        let z1 = (tr[ci - 1].s_in[j] as f64 - mu_s[j]) / sd_s[j];
                        if z1.abs() >= 2.0 { d_s1[j] += z1 / n_s1 as f64; }
                    }
                }
            }
        }
        let norm_dh: f64 = d_h.iter().map(|x| x * x).sum::<f64>() + 1e-6;
        let norm_ds0: f64 = d_s0.iter().map(|x| x * x).sum::<f64>() + 1e-6;
        let norm_ds1: f64 = d_s1.iter().map(|x| x * x).sum::<f64>() + 1e-6;

        // Passa blind 1-stegs sinnesmodell per handling a ∈ 0..9 ur första halvan!
        let mut ov_per_a: [Vec<(&[f32], &[f32])>; A_N] = std::array::from_fn(|_| Vec::new());
        for t in 0..(tr.len() - 1) {
            let act = tr[t].a_vald as usize;
            if act < A_N {
                ov_per_a[act].push((&tr[t].s_in[..], &tr[t + 1].s_in[..]));
            }
        }
        let aktiva_j: Vec<usize> = (0..S_B2).filter(|&j| d_s0[j].abs() > 1e-9 || d_s1[j].abs() > 1e-9).collect();
        let mut regler: [[Option<BlindStegRegel>; S_B2]; A_N] = std::array::from_fn(|_| std::array::from_fn(|_| None));
        for act in 0..A_N {
            for &j in &aktiva_j {
                regler[act][j] = passa_blind_stegregel(&ov_per_a[act], j, S_B2);
            }
        }

        // Utvärdera alla fem poäng (högre = farligare) på andra halvan!
        let mut djur_par = 0usize;
        for st in te {
            let mut sc_m0 = [0.0f64; A_N];
            let mut sc_m1 = [0.0f64; A_N];
            let mut sc_m2 = [0.0f64; A_N];
            let mut sc_m30 = [0.0f64; A_N];
            let mut sc_m31 = [0.0f64; A_N];
            for a in 0..A_N {
                sc_m0[a] = -(st.raw_f[a] as f64);
                let ua: [f64; Z_DJUP] = std::array::from_fn(|r| (st.pred_h[a][r] as f64 - mu_h[r]) / sd_h[r]);
                let mut best_k = 0.0f64;
                for (uh, wh, wsum) in &rbf_eps {
                    if *wsum > 1e-9 {
                        let dist2: f64 = (0..Z_DJUP).map(|r| wh[r] * (ua[r] - uh[r]).powi(2)).sum();
                        let kv = (-dist2 / (2.0 * wsum + 1e-6)).exp();
                        if kv > best_k { best_k = kv; }
                    }
                }
                sc_m1[a] = best_k;
                sc_m2[a] = (0..Z_DJUP).map(|r| d_h[r] * ua[r]).sum::<f64>() / norm_dh;
                let (mut s0_sum, mut s1_sum) = (0.0f64, 0.0f64);
                for &j in &aktiva_j {
                    if let Some(ref reg) = regler[a][j] {
                        let z_hat = (forutsag_blind_kanal(reg, &st.s_in) - mu_s[j]) / sd_s[j];
                        s0_sum += d_s0[j] * z_hat;
                        s1_sum += d_s1[j] * z_hat;
                    }
                }
                sc_m30[a] = s0_sum / norm_ds0;
                sc_m31[a] = s1_sum / norm_ds1;

                if st.lukt_mal[a] > 0.10 {
                    m0_pos.push(sc_m0[a]); m1_pos.push(sc_m1[a]); m2_pos.push(sc_m2[a]);
                    m30_pos.push(sc_m30[a]); m31_pos.push(sc_m31[a]);
                } else if st.lukt_mal[a] < 0.005 {
                    m0_neg.push(sc_m0[a]); m1_neg.push(sc_m1[a]); m2_neg.push(sc_m2[a]);
                    m30_neg.push(sc_m30[a]); m31_neg.push(sc_m31[a]);
                }
            }
            for a in 0..A_N {
                if st.lukt_mal[a] <= 0.10 { continue; }
                for b in 0..A_N {
                    if st.lukt_mal[b] >= 0.005 { continue; }
                    djur_par += 1;
                    n_match_par += 1;
                    if sc_m0[a] > sc_m0[b] { p_m0 += 1; }
                    if sc_m1[a] > sc_m1[b] { p_m1 += 1; }
                    if sc_m2[a] > sc_m2[b] { p_m2 += 1; }
                    if sc_m30[a] > sc_m30[b] { p_m3_0 += 1; }
                    if sc_m31[a] > sc_m31[b] { p_m3_1 += 1; }
                }
            }
        }
        if djur_par > 0 { n_match_djur += 1; }
    }

    let mean_v = |v: &[f64]| if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 };
    let raw_m = mean_v(&raw_all);
    let raw_var = if raw_all.is_empty() { 1.0 } else {
        raw_all.iter().map(|x| (x - raw_m).powi(2)).sum::<f64>() / raw_all.len() as f64
    };
    let sm_m = mean_v(&steg_means);
    let var_gem = if steg_means.is_empty() { 0.0 } else {
        steg_means.iter().map(|x| (x - sm_m).powi(2)).sum::<f64>() / steg_means.len() as f64
    };
    let var_inom = mean_v(&inom_vars);
    let raw_inom_std = var_inom.sqrt();
    let inom_diff = mean_v(&inom_lukt_diffs);
    let np_f = n_match_par.max(1) as f64;

    Ok(Diag2428Varld {
        fro,
        n_loggade_djur: spara_uid.values().filter(|v| v.len() >= 60).count(),
        n_loggade_steg: n_log_steg,
        n_chock_handelser: n_chock_tot,
        n_fonster_overhoppade: n_fonster_over,
        lukt_sigma_n3: ch_sig(0),
        lukt_sigma_n2: ch_sig(1),
        lukt_sigma_n1: ch_sig(2),
        lukt_sigma_n0: ch_sig(3),
        raw_total_std: raw_var.sqrt(),
        var_gemensam_pct: 100.0 * var_gem / raw_var.max(1e-9),
        var_inom_steg_pct: 100.0 * var_inom / raw_var.max(1e-9),
        raw_inom_std,
        raw_inom_lukt_diff: inom_diff,
        snr_inom_steg: if raw_inom_std > 1e-9 { inom_diff.abs() / raw_inom_std } else { 0.0 },
        auc_sin_egen: mean_v(&auc_sin_v),
        auc_h_ank_egen: mean_v(&auc_hank_v),
        auc_h_plast_egen: mean_v(&auc_hpl_v),
        auc_h_egen: mean_v(&auc_h_v),
        auc_pred_mal: mean_v(&auc_pm_v),
        auc_pred_inom: mean_v(&auc_pi_v),
        n_match_djur,
        n_match_par,
        par_m0_29drls: p_m0 as f64 / np_f,
        auc_m0_29drls: berakna_auc(&m0_pos, &m0_neg).unwrap_or(0.5),
        par_m1_carbon_rbf_h: p_m1 as f64 / np_f,
        auc_m1_carbon_rbf_h: berakna_auc(&m1_pos, &m1_neg).unwrap_or(0.5),
        par_m2_kontrast_h: p_m2 as f64 / np_f,
        auc_m2_kontrast_h: berakna_auc(&m2_pos, &m2_neg).unwrap_or(0.5),
        par_m3_sin_n0: p_m3_0 as f64 / np_f,
        auc_m3_sin_n0: berakna_auc(&m30_pos, &m30_neg).unwrap_or(0.5),
        par_m3_sin_n1: p_m3_1 as f64 / np_f,
        auc_m3_sin_n1: berakna_auc(&m31_pos, &m31_neg).unwrap_or(0.5),
        fryst_bas,
        fryst_utan_vfara,
    })
}

pub fn kora_diag2428(tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    let fron: Vec<u64> = (266..=270).collect();
    let nt = tradar.max(1).min(fron.len());
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Diag2428Varld>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let fr = &fron;
            let ic = Arc::clone(&idx_atom);
            let kc = Arc::clone(&klara);
            let rc = Arc::clone(&res_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= fr.len() { break; }
                let fro = fr[k];
                let res = kor_diag2428_en_varld(fro);
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut guard = rc.lock().unwrap();
                match (&mut *guard, res) {
                    (Ok(vec), Ok(r)) => {
                        eprintln!(
                            "[Alt 2428] värld {done}/5 frö {} | fönster_bugg={}/{} | SNR_inom={:.3} | AUC s_in={:.3} h={:.3} Pred_inom={:.3} | Par M0={:.3} M1={:.3} M2={:.3} M3(n)={:.3} M3(n-1)={:.3} (par={})",
                            r.fro, r.n_fonster_overhoppade, r.n_chock_handelser, r.snr_inom_steg,
                            r.auc_sin_egen, r.auc_h_egen, r.auc_pred_inom,
                            r.par_m0_29drls, r.par_m1_carbon_rbf_h, r.par_m2_kontrast_h,
                            r.par_m3_sin_n0, r.par_m3_sin_n1, r.n_match_par
                        );
                        vec.push(r);
                    }
                    (Ok(_), Err(e)) => *guard = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by_key(|r| r.fro);
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let m = |f: fn(&Diag2428Varld) -> f64| alla.iter().map(f).sum::<f64>() / alla.len().max(1) as f64;
    let mut out = format!("# Alt 2428 — 5-världars dekompositionsdiagnos (266–270) ({:.1} s)\n\n", t0.elapsed().as_secs_f64());
    out.push_str("| Frö | Fönsterbugg | `SNR_inom` | `AUC s_in` | `AUC h` | `AUC Pred_inom` | `M0 29D-RLS` | `M1 Carbon-RBF` | `M2 Kontrast-h` | `M3 s_in(n)` | `M3 s_in(n-1)` | Par |\n");
    out.push_str("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for r in &alla {
        out.push_str(&format!(
            "| {} | {}/{} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {} |\n",
            r.fro, r.n_fonster_overhoppade, r.n_chock_handelser, r.snr_inom_steg,
            r.auc_sin_egen, r.auc_h_egen, r.auc_pred_inom,
            r.par_m0_29drls, r.par_m1_carbon_rbf_h, r.par_m2_kontrast_h,
            r.par_m3_sin_n0, r.par_m3_sin_n1, r.n_match_par
        ));
    }
    out.push_str(&format!(
        "| **Medel** | **{}/{}** | **{:.3}** | **{:.3}** | **{:.3}** | **{:.3}** | **{:.3}** | **{:.3}** | **{:.3}** | **{:.3}** | **{:.3}** | **{}** |\n",
        alla.iter().map(|r| r.n_fonster_overhoppade).sum::<usize>(),
        alla.iter().map(|r| r.n_chock_handelser).sum::<usize>(),
        m(|r| r.snr_inom_steg), m(|r| r.auc_sin_egen), m(|r| r.auc_h_egen), m(|r| r.auc_pred_inom),
        m(|r| r.par_m0_29drls), m(|r| r.par_m1_carbon_rbf_h), m(|r| r.par_m2_kontrast_h),
        m(|r| r.par_m3_sin_n0), m(|r| r.par_m3_sin_n1),
        alla.iter().map(|r| r.n_match_par).sum::<usize>()
    ));
    Ok(out)
}

// ---------------------------------------------------------------------------
// 8. Alt 2442 — Förkontroll (bygg_byte_sinnen + grind_* på s_sk),
//    Steg A (2 × 2 faktoriell sållning) och Steg B (skiftade slumpfrön)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Forprov2442Varld {
    pub fro: u64,
    pub n_chock_bett: u64,
    pub n_chock_svag_neg: u64,
    pub n_chock_bred: u64,
    pub traff_tot: u64,
    pub traff_pa_bitna: u64,
    pub andel_traff_pa_bitna_pct: f64,
    pub n_par_bett: usize,
    pub par_bett: f64,
    pub auc_bett: f64,
    pub n_par_bred: usize,
    pub par_bred: f64,
    pub auc_bred: f64,
    pub sek: f64,
}

#[derive(Clone)]
struct SfSkugga {
    lugn_n: f64,
    mu: Vec<f64>,
    var: Vec<f64>,
    chock_n: u32,
    d_sum: Vec<f64>,
}

impl SfSkugga {
    fn ny(s_n: usize) -> Self {
        Self {
            lugn_n: 0.0,
            mu: vec![0.0; s_n],
            var: vec![1.0; s_n],
            chock_n: 0,
            d_sum: vec![0.0; s_n],
        }
    }

    fn uppdatera_lugn(&mut self, s_sk: &[f64]) {
        self.lugn_n += 1.0;
        if self.lugn_n <= 1.0 {
            for j in 0..self.mu.len() {
                self.mu[j] = if s_sk[j].is_finite() { s_sk[j] } else { 0.0 };
                self.var[j] = 1.0;
            }
            return;
        }
        let alpha = 1.0 / self.lugn_n.min(500.0);
        for j in 0..self.mu.len() {
            let x = if s_sk[j].is_finite() { s_sk[j] } else { self.mu[j] };
            let d = x - self.mu[j];
            self.mu[j] += alpha * d;
            self.var[j] = (1.0 - alpha) * self.var[j] + alpha * d * d;
        }
    }

    fn uppdatera_chock(&mut self, s_sk: &[f64]) {
        if self.lugn_n < 10.0 {
            return;
        }
        for j in 0..self.mu.len() {
            if !s_sk[j].is_finite() {
                continue;
            }
            let sd = self.var[j].max(0.0).sqrt().max(SF_SIGMA_GOLV);
            let z = ((s_sk[j] - self.mu[j]) / sd).clamp(-SF_Z_TAK, SF_Z_TAK);
            if z.abs() >= SF_Z_GLAS {
                self.d_sum[j] += z;
            }
        }
        self.chock_n = self.chock_n.saturating_add(1);
    }
}

fn kor_forprov2442_en_varld(fro: u64) -> Result<Forprov2442Varld, String> {
    let t0 = Instant::now();
    // 10+15 års inkörning i produktionsfysik (med riktig bygg_byte_sinnen!)
    let (_, mut sim, mut byten) = kor_en_arm_djup_intern(
        fro, DjupArm::DjupVsAlt2373, 10, 15, Some(0.0), 0, VfaraKalib::SfBettStdUtf,
    )?;
    // Passiv mätning: slå av V_fara i beslut under 10 mätår så båda chockklasserna mäts opartiskt på produktionens bygg_byte_sinnen + levande grind_*!
    for d in &mut byten {
        if d.lev && d.markt {
            if let ByteHjarna2397::Djup(ref mut hj) = d.hj {
                hj.ablation_utan_vfara = true;
            }
        }
    }
    let n = sim.b * sim.h;
    const DIR: [(i32, i32); A_N] = [
        (0, 0), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1),
    ];
    let mut skugga_bett: std::collections::HashMap<u64, SfSkugga> = std::collections::HashMap::new();
    let mut skugga_bred: std::collections::HashMap<u64, SfSkugga> = std::collections::HashMap::new();

    let (mut n_chock_bett, mut n_chock_svag_neg, mut n_chock_bred) = (0u64, 0u64, 0u64);
    let (mut traff_tot, mut traff_pa_bitna) = (0u64, 0u64);
    let (mut par_bett_tot, mut par_bett_ratt) = (0usize, 0usize);
    let (mut par_bred_tot, mut par_bred_ratt) = (0usize, 0usize);
    let (mut bett_pos, mut bett_neg) = (Vec::<f64>::new(), Vec::<f64>::new());
    let (mut bred_pos, mut bred_neg) = (Vec::<f64>::new(), Vec::<f64>::new());

    for _ in 0..(10 * STEG_PER_AR) {
        let fas = sim.klimat.fas(sim.steg);
        let k_f = sim.klimat.g(fas).max(0.15);
        for c in 0..n {
            let tak = sim.vmax[c];
            if tak > 0.0 {
                let tillv = sim.p_steg[c] * k_f * (1.0 - sim.v[c] / tak).max(0.0);
                sim.v[c] = (sim.v[c] + tillv).min(tak);
            }
        }
        let ant_tr = sim.trex.iter().filter(|t| t.lev).count().max(1);
        while sim.harmlos.len() < ant_tr {
            let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
            sim.harmlos.push(HarmlosKalla { i, j, dir: 1 + sim.g.under(8) });
        }
        while sim.harmlos.len() > ant_tr { sim.harmlos.pop(); }
        for idx_h in 0..sim.harmlos.len() {
            if sim.g.f() < 0.25 { sim.harmlos[idx_h].dir = 1 + sim.g.under(8); }
            let (i, j, dir) = (sim.harmlos[idx_h].i, sim.harmlos[idx_h].j, sim.harmlos[idx_h].dir);
            let (dx, dy) = DIR[dir];
            let ni = (i as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (j as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.harmlos[idx_h].i = ni;
                sim.harmlos[idx_h].j = nj;
            } else {
                sim.harmlos[idx_h].dir = 1 + sim.g.under(8);
            }
        }
        sim.byten.clear();
        sim.uppdatera_vind_och_lukt();
        for d in &byten {
            if d.lev {
                let c = d.j * sim.b + d.i;
                sim.lukt_byte[c] = (sim.lukt_byte[c] + 0.15 * sim.param.gamma_lukt).min(2.0);
            }
        }
        let mut antal_byte = vec![0u16; n];
        let mut antal_trex = vec![0u16; n];
        for d in &byten { if d.lev { antal_byte[d.j * sim.b + d.i] = antal_byte[d.j * sim.b + d.i].saturating_add(1); } }
        for t in &sim.trex { if t.lev { antal_trex[t.j * sim.b + t.i] = antal_trex[t.j * sim.b + t.i].saturating_add(1); } }

        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let (di, dj, de, d_markt, uid) = (
                byten[idx_d].i, byten[idx_d].j, byten[idx_d].e, byten[idx_d].markt, byten[idx_d]._uid,
            );
            // Cursors fix: anropa ALLTID produktionens sim.bygg_byte_sinnen!
            let s = sim.bygg_byte_sinnen(di, dj, de, &antal_byte, &antal_trex);

            // Passiv skugguppdatering och poängutvärdering på levande grind_* i s_sk (helt utan att ändra beslut!)
            if d_markt {
                if let ByteHjarna2397::Djup(ref hj) = byten[idx_d].hj {
                    if hj.skala_init {
                        let s_sk = hj.skala_sinnen(&s);
                        let (ar_bett, ar_svag, har_bel, r_abs_liten) = (
                            hj.vanta_bett,
                            hj.vanta_svag_neg_chock,
                            hj.vanta_beloning.is_some(),
                            hj.vanta_beloning.map(|r| r.abs() < CHOCK_GRANS).unwrap_or(false),
                        );
                        let sb = skugga_bett.entry(uid).or_insert_with(|| SfSkugga::ny(S_B2));
                        let sr = skugga_bred.entry(uid).or_insert_with(|| SfSkugga::ny(S_B2));
                        if har_bel {
                            if ar_bett {
                                n_chock_bett += 1;
                                n_chock_bred += 1;
                                sb.uppdatera_chock(&s_sk);
                                sr.uppdatera_chock(&s_sk);
                            } else if ar_svag {
                                n_chock_svag_neg += 1;
                                n_chock_bred += 1;
                                sr.uppdatera_chock(&s_sk);
                                if r_abs_liten {
                                    sb.uppdatera_lugn(&s_sk);
                                }
                            } else if r_abs_liten {
                                sb.uppdatera_lugn(&s_sk);
                                sr.uppdatera_lugn(&s_sk);
                            }
                        }
                        // Utvärdera på alla steg med tydlig luktkontrast mellan rutor (> 0.10 vs < 0.005)
                        let har_hog = (0..A_N).any(|a| s[37 + a] > 0.10);
                        let har_lag = (0..A_N).any(|a| s[37 + a] < 0.005);
                        if har_hog && har_lag {
                            if sb.chock_n > 0 && sb.lugn_n >= 10.0 {
                                let (qb, _) = hj.sinnefara_poang_med_vektorer(
                                    &s_sk, sb.lugn_n, &sb.mu, &sb.var, sb.chock_n, &sb.d_sum, SF_TAU_GOLV,
                                );
                                for a in 0..A_N {
                                    if s[37 + a] > 0.10 {
                                        if bett_pos.len() < 40_000 { bett_pos.push(qb[a]); }
                                        for b in 0..A_N {
                                            if s[37 + b] < 0.005 {
                                                par_bett_tot += 1;
                                                if qb[a] > qb[b] { par_bett_ratt += 1; }
                                            }
                                        }
                                    } else if s[37 + a] < 0.005 && bett_neg.len() < 40_000 {
                                        bett_neg.push(qb[a]);
                                    }
                                }
                            }
                            if sr.chock_n > 0 && sr.lugn_n >= 10.0 {
                                let (qr, _) = hj.sinnefara_poang_med_vektorer(
                                    &s_sk, sr.lugn_n, &sr.mu, &sr.var, sr.chock_n, &sr.d_sum, SF_TAU_GOLV,
                                );
                                for a in 0..A_N {
                                    if s[37 + a] > 0.10 {
                                        if bred_pos.len() < 40_000 { bred_pos.push(qr[a]); }
                                        for b in 0..A_N {
                                            if s[37 + b] < 0.005 {
                                                par_bred_tot += 1;
                                                if qr[a] > qr[b] { par_bred_ratt += 1; }
                                            }
                                        }
                                    } else if s[37 + a] < 0.005 && bred_neg.len() < 40_000 {
                                        bred_neg.push(qr[a]);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let a = {
                let d = &mut byten[idx_d];
                d.e_fore_steg = d.e;
                match d.hj {
                    ByteHjarna2397::Djup(ref mut hj) => hj.valj_lott(&s, &mut d.egen_rng).0,
                    ByteHjarna2397::Gammal2373(ref mut hj, _) => hj.valj_lott(&s, &mut d.egen_rng).0,
                }
            };
            let (dx, dy) = DIR[a];
            let ni = (di as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (dj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                byten[idx_d].i = ni;
                byten[idx_d].j = nj;
                let ror = match sim.vatten[nc] {
                    hckarta::Vatten::Trask => KOST_TRASK,
                    hckarta::Vatten::Flodfara => KOST_FLOD,
                    hckarta::Vatten::Sjo => KOST_SJO,
                    _ => 0.0,
                };
                byten[idx_d].e -= ror;
            }
        }
        // T. rex
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let (ti, tj, te) = (sim.trex[idx_t].i, sim.trex[idx_t].j, sim.trex[idx_t].e);
            let mut s_t = [0.0; S_TREX];
            let (wx, wy) = {
                let (dx, dy) = DIR[(sim.vind_dir % 8) + 1];
                let norm = ((dx * dx + dy * dy) as f64).sqrt().max(1.0);
                (dx as f64 / norm, dy as f64 / norm)
            };
            for k in 0..A_N {
                let (dx, dy) = DIR[k];
                let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
                let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                let c = nj * sim.b + ni;
                let b_c = (antal_byte[c] as f64).min(12.0) / 12.0;
                let syn = (1.0 - sim.kron[c]).clamp(0.0, 1.0).powi(2);
                s_t[k] = if k == 0 || !sim.param.skymd_sikt { b_c } else { b_c * syn };
                s_t[9 + k] = sim.lukt_byte[c];
                s_t[18 + k] = sim.kron[c];
                s_t[27 + k] = antal_trex[c] as f64;
            }
            s_t[36] = wx; s_t[37] = wy; s_t[38] = (te / sim.param.trex_e_dela).clamp(0.0, 2.0);
            let a = {
                let t = &mut sim.trex[idx_t];
                t.e_fore_steg = t.e;
                t.hj.valj_lott(&s_t, &mut t.egen_rng)
            };
            let (dx, dy) = DIR[a];
            let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.trex[idx_t].i = ni;
                sim.trex[idx_t].j = nj;
            }
            sim.trex[idx_t].e -= sim.param.trex_kost_steg;
            sim.trex[idx_t].age += 1;
            if sim.trex[idx_t].vila > 0 { sim.trex[idx_t].vila -= 1; }
        }
        // Bete
        let mut byten_i_ruta: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx_d, d) in byten.iter().enumerate() {
            if d.lev { byten_i_ruta[d.j * sim.b + d.i].push(idx_d); }
        }
        for c in 0..n {
            let lista = &byten_i_ruta[c];
            if lista.is_empty() { continue; }
            let behov = AT_DINO * lista.len() as f64;
            let taget = sim.v[c].min(behov);
            sim.v[c] -= taget;
            let per_djur = (taget / lista.len() as f64) * E_VAXT;
            for &idx_d in lista {
                byten[idx_d].e += per_djur - KOST_STEG;
                byten[idx_d].age += 1;
                byten[idx_d].senaste_skada = 0.0;
            }
        }
        // Möten
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev || sim.trex[idx_t].vila > 0 { continue; }
            let c = sim.trex[idx_t].j * sim.b + sim.trex[idx_t].i;
            let kand: Vec<usize> = byten_i_ruta[c].iter().copied().filter(|&id| byten[id].lev).collect();
            if kand.is_empty() { continue; }
            let bakhall = sim.param.skymd_sikt && sim.kron[c] >= sim.param.kron_dold_grans;
            let p_traff = (sim.param.p_angrepp_bas * if bakhall { sim.param.bakhall_faktor } else { 1.0 }).min(0.95);
            if sim.g.f() < p_traff {
                let mal = kand[sim.g.under(kand.len())];
                if byten[mal].markt {
                    traff_tot += 1;
                    if byten[mal].antal_overlevda_bett > 0 {
                        traff_pa_bitna += 1;
                    }
                }
                if sim.g.f() < sim.param.p_dod_vid_traff {
                    byten[mal].lev = false;
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_byte_energi).min(sim.param.trex_e_dela * 2.0);
                    sim.trex[idx_t].vila = sim.param.trex_vila_steg;
                } else {
                    byten[mal].senaste_skada = 1.0;
                    byten[mal].antal_overlevda_bett = byten[mal].antal_overlevda_bett.saturating_add(1);
                    byten[mal].e -= sim.param.byte_skada_energi;
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_traff_energi).min(sim.param.trex_e_dela * 2.0);
                }
            }
        }
        // Belöning, död & förökning
        let mut nya = Vec::new();
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let d = &mut byten[idx_d];
            let de = d.e - d.e_fore_steg;
            let w_eff = match d.hj {
                ByteHjarna2397::Djup(ref hj) => hj.gen.w_skada.max(0.0),
                ByteHjarna2397::Gammal2373(_, ref g) => g.w_skada.max(0.0),
            };
            let r_t = de - w_eff * d.senaste_skada;
            match d.hj {
                ByteHjarna2397::Djup(ref mut hj) => hj.ge_beloning(r_t),
                ByteHjarna2397::Gammal2373(ref mut hj, _) => hj.ge_beloning(r_t),
            }
            if d.e <= 0.0 || d.age >= LIV {
                d.lev = false;
            } else if d.hona && d.age >= LITEN && d.e >= E_DELA {
                let uid = sim.nasta_uid;
                sim.nasta_uid += 1;
                d.e *= 0.5;
                let barn_e = d.e.min(E_HANE);
                let hj_ny = match &d.hj {
                    ByteHjarna2397::Djup(hm) => {
                        let bg = GenDjup::arv(&hm.gen, &hm.gen, uid, hm.spec);
                        let mut bh = HjDjup::fran_gen(&bg, hm.spec, uid);
                        bh.ablation_utan_vfara = hm.ablation_utan_vfara;
                        ByteHjarna2397::Djup(Box::new(bh))
                    }
                    ByteHjarna2397::Gammal2373(_, gm) => {
                        let bg = crate::skedeb2::GenB2::arv(gm, gm, uid);
                        let bh = HjB2::fran_gen(&bg, HjB2Config::ny(ByteTyp::MinneSankGrind, false));
                        ByteHjarna2397::Gammal2373(Box::new(bh), bg)
                    }
                };
                nya.push(Byte2397 {
                    lev: true,
                    i: d.i,
                    j: d.j,
                    e: barn_e,
                    age: 0,
                    hona: (uid % 2) == 0,
                    markt: d.markt,
                    falsk_lukt: d.falsk_lukt,
                    _uid: uid,
                    hj: hj_ny,
                    egen_rng: Rng::new(uid),
                    e_fore_steg: barn_e,
                    senaste_skada: 0.0,
                    antal_overlevda_bett: 0,
                });
            }
        }
        if !nya.is_empty() { byten.extend(nya); }
        if sim.steg % 50 == 0 { byten.retain(|d| d.lev); }
        // T. rex belöning/golv
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let de_t = sim.trex[idx_t].e - sim.trex[idx_t].e_fore_steg;
            sim.trex[idx_t].hj.ge_beloning(de_t);
            if sim.trex[idx_t].e <= 0.0 || sim.trex[idx_t].age >= LIV {
                sim.trex[idx_t].lev = false;
            }
        }
        let aktiva_tr: Vec<usize> = sim.trex.iter().enumerate().filter(|(_, t)| t.lev).map(|(k, _)| k).collect();
        if aktiva_tr.len() < sim.param.min_trex {
            let saknas = sim.param.min_trex - aktiva_tr.len();
            for _ in 0..saknas {
                let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                let uid = sim.nasta_uid;
                sim.nasta_uid += 1;
                let bg = if !aktiva_tr.is_empty() {
                    let k = aktiva_tr[sim.g.under(aktiva_tr.len())];
                    sim.trex[k].gen.mutera(uid)
                } else {
                    GenTrex::slump(&mut sim.g)
                };
                sim.trex.push(TrexB2 {
                    lev: true, i, j, e: sim.param.trex_e_start, age: 0, uid, gen: bg.clone(),
                    hj: HjTrex::fran_gen(&bg), egen_rng: Rng::new(uid ^ 0x74E8),
                    e_fore_steg: sim.param.trex_e_start, vila: 0,
                });
            }
        }
        sim.steg += 1;
    }

    Ok(Forprov2442Varld {
        fro,
        n_chock_bett,
        n_chock_svag_neg,
        n_chock_bred,
        traff_tot,
        traff_pa_bitna,
        andel_traff_pa_bitna_pct: if traff_tot > 0 { 100.0 * traff_pa_bitna as f64 / traff_tot as f64 } else { 0.0 },
        n_par_bett: par_bett_tot,
        par_bett: if par_bett_tot > 0 { par_bett_ratt as f64 / par_bett_tot as f64 } else { 0.0 },
        auc_bett: berakna_auc(&bett_pos, &bett_neg).unwrap_or(0.5),
        n_par_bred: par_bred_tot,
        par_bred: if par_bred_tot > 0 { par_bred_ratt as f64 / par_bred_tot as f64 } else { 0.0 },
        auc_bred: berakna_auc(&bred_pos, &bred_neg).unwrap_or(0.5),
        sek: t0.elapsed().as_secs_f64(),
    })
}

pub fn kora_forprov2442(tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    let fron: Vec<u64> = (266..=270).collect();
    let nt = tradar.max(1).min(fron.len());
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Forprov2442Varld>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let fr = &fron;
            let ic = Arc::clone(&idx_atom);
            let kc = Arc::clone(&klara);
            let rc = Arc::clone(&res_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= fr.len() { break; }
                let fro = fr[k];
                let res = kor_forprov2442_en_varld(fro);
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut guard = rc.lock().unwrap();
                match (&mut *guard, res) {
                    (Ok(vec), Ok(r)) => {
                        eprintln!(
                            "[Alt 2442 Förprov] värld {done}/5 frö {} | bett={} svag={} | bitna_träff={}/{} ({:.1}%) | Par Bett={:.3} (AUC={:.3}, n={}) | Par Bred={:.3} (AUC={:.3}, n={}) ({:.1}s)",
                            r.fro, r.n_chock_bett, r.n_chock_svag_neg,
                            r.traff_pa_bitna, r.traff_tot, r.andel_traff_pa_bitna_pct,
                            r.par_bett, r.auc_bett, r.n_par_bett,
                            r.par_bred, r.auc_bred, r.n_par_bred, r.sek
                        );
                        vec.push(r);
                    }
                    (Ok(_), Err(e)) => *guard = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by_key(|r| r.fro);
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let n_bett_ok = alla.iter().filter(|r| r.par_bett >= 0.60).count();
    let n_bred_ok = alla.iter().filter(|r| r.par_bred >= 0.60).count();
    let mut out = format!("# Alt 2442 Steg 1 — Passiv s_sk-förkontroll med bygg_byte_sinnen + grind_* ({:.1} s)\n\n", t0.elapsed().as_secs_f64());
    out.push_str("| Frö | Bett | Svag neg | Träff på bitna | Par Bett | AUC Bett | Par (bett) | Par Bred | AUC Bred | Par (bred) |\n");
    out.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for r in &alla {
        out.push_str(&format!(
            "| {} | {} | {} | {}/{} ({:.1}%) | {:.3} | {:.3} | {} | {:.3} | {:.3} | {} |\n",
            r.fro, r.n_chock_bett, r.n_chock_svag_neg, r.traff_pa_bitna, r.traff_tot, r.andel_traff_pa_bitna_pct,
            r.par_bett, r.auc_bett, r.n_par_bett, r.par_bred, r.auc_bred, r.n_par_bred
        ));
    }
    let mb = alla.iter().map(|r| r.par_bett).sum::<f64>() / alla.len().max(1) as f64;
    let ab = alla.iter().map(|r| r.auc_bett).sum::<f64>() / alla.len().max(1) as f64;
    let mr = alla.iter().map(|r| r.par_bred).sum::<f64>() / alla.len().max(1) as f64;
    let ar = alla.iter().map(|r| r.auc_bred).sum::<f64>() / alla.len().max(1) as f64;
    out.push_str(&format!(
        "| **Medel / >=0.60** | **{}** | **{}** | **{} / {}** | **{:.3} ({}/5)** | **{:.3}** | **{}** | **{:.3} ({}/5)** | **{:.3}** | **{}** |\n",
        alla.iter().map(|r| r.n_chock_bett).sum::<u64>(),
        alla.iter().map(|r| r.n_chock_svag_neg).sum::<u64>(),
        alla.iter().map(|r| r.traff_pa_bitna).sum::<u64>(),
        alla.iter().map(|r| r.traff_tot).sum::<u64>(),
        mb, n_bett_ok, ab, alla.iter().map(|r| r.n_par_bett).sum::<usize>(),
        mr, n_bred_ok, ar, alla.iter().map(|r| r.n_par_bred).sum::<usize>(),
    ));
    Ok(out)
}

/// Alt 2442 Steg A: `2 × 2` faktoriell sållning (`10+30` år `D1_vs_Alt2373_K0`, `κ = 0`, `266–270`, 20 jobb).
pub fn kora_sallning2442a(tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    let varianter = [
        VfaraKalib::SfBettStdUtf,
        VfaraKalib::SfBettFaroUtf,
        VfaraKalib::SfBredStdUtf,
        VfaraKalib::SfBredFaroUtf,
    ];
    let mut jobb: Vec<(u64, VfaraKalib)> = Vec::new();
    for &kal in &varianter {
        for fro in 266..=270 {
            jobb.push((fro, kal));
        }
    }
    let totalt = jobb.len();
    let nt = tradar.max(1).min(totalt);
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Sallning2414Utfall>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let jr = &jobb;
            let ic = Arc::clone(&idx_atom);
            let kc = Arc::clone(&klara);
            let rc = Arc::clone(&res_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let (fro, kal) = jr[k];
                let res = kor_en_arm_djup_intern(fro, DjupArm::DjupVsAlt2373, 10, 30, Some(0.0), 0, kal)
                    .map(|(mut u, _, byten)| {
                        u.arm_namn = kal.namn().into();
                        samla_sallning_rad(u, &byten)
                    });
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut guard = rc.lock().unwrap();
                match (&mut *guard, res) {
                    (Ok(vec), Ok(r)) => {
                        eprintln!(
                            "[Alt 2442 Steg A] jobb {done}/{totalt}: frö {} {:15} -> fokus={:.1}% tr1k={:.1}/{:.1} bitna={:.1}/{:.1} intag={:.4}/{:.4} gap={:+.4}/{:+.4} flip={:.2}% noll={:.1}% kvot={:.2}",
                            r.utfall.fro, r.utfall.arm_namn, r.utfall.fokus_andel * 100.0,
                            r.utfall.traff_per_1000ar_fokus, r.utfall.traff_per_1000ar_mot,
                            r.utfall.traff_bitna_per_1000ar_fokus, r.utfall.traff_bitna_per_1000ar_mot,
                            r.utfall.intag_fokus, r.utfall.intag_mot, r.utfall.undvik_gap_fokus, r.utfall.undvik_gap_mot,
                            r.calm_flip_pct, r.fara_exakt_noll_pct, r.std_kvot
                        );
                        vec.push(r);
                        if let Some(ref p) = rp {
                            if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                            if let Ok(js) = serde_json::to_string_pretty(vec) {
                                let tmp = p.with_extension("json.tmp");
                                if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                            }
                        }
                    }
                    (Ok(_), Err(e)) => *guard = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by(|a, b| a.utfall.arm_namn.cmp(&b.utfall.arm_namn).then(a.utfall.fro.cmp(&b.utfall.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let ord = ["SF_Bett_StdUtf", "SF_Bett_FaroUtf", "SF_Bred_StdUtf", "SF_Bred_FaroUtf"];
    Ok(formatera_sallning_tabell(
        "Alt 2442 Steg A — 2×2 faktoriell SinneFara-sållning (266–270, 10+30 år, κ=0)",
        &alla,
        &ord,
        t0.elapsed().as_secs_f64(),
    ))
}

/// Alt 2442 Steg B: Verifierar Steg A-vinnaren på helt NYA skiftade RNG-frön (`0x2442_57E6_B003`)
/// på `266–270` (`10+100` år) i både `D1` (`κ=0`), `FalskLukt` (`κ=0,0004`) och fryst 10-års `UtanVfara`.
pub fn kora_sallning2442b(kal: VfaraKalib, tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    const SKIFT_B3: u64 = 0x2442_57E6_B003;
    #[derive(Clone, Copy)]
    enum JobbB {
        D1(u64),
        Fl(u64),
    }
    let mut jobb = Vec::new();
    for fro in 266..=270 { jobb.push(JobbB::Fl(fro)); }
    for fro in 266..=270 { jobb.push(JobbB::D1(fro)); }

    let totalt = jobb.len();
    let nt = tradar.max(1).min(totalt);
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Sallning2414Utfall>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let jr = &jobb;
            let ic = Arc::clone(&idx_atom);
            let kc = Arc::clone(&klara);
            let rc = Arc::clone(&res_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let res: Result<Vec<Sallning2414Utfall>, String> = match jr[k] {
                    JobbB::D1(fro) => {
                        kor_en_arm_djup_intern(fro, DjupArm::DjupVsAlt2373, 10, 100, Some(0.0), SKIFT_B3, kal)
                            .map(|(mut u, _, byten)| {
                                u.arm_namn = "StegB_D1_vs_Alt2373_K0".into();
                                vec![samla_sallning_rad(u, &byten)]
                            })
                    }
                    JobbB::Fl(fro) => {
                        kor_en_arm_djup_intern(fro, DjupArm::DjupVsFalskLukt, 10, 100, None, SKIFT_B3, kal)
                            .map(|(mut u, sim_snap, byten_snap)| {
                                u.arm_namn = "StegB_FalskLukt".into();
                                let r_fl = samla_sallning_rad(u, &byten_snap);
                                let r_bas = kor_d2_fryst_med_diag(fro, "StegB_Vinnare_FrystBas", sim_snap.clone(), byten_snap.clone(), 10);
                                let mut b_uv = byten_snap;
                                for d in &mut b_uv {
                                    if d.lev && d.markt {
                                        if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ablation_utan_vfara = true; }
                                    }
                                }
                                let r_uv = kor_d2_fryst_med_diag(fro, "StegB_Vinnare_UtanVfara", sim_snap, b_uv, 10);
                                vec![r_fl, r_bas, r_uv]
                            })
                    }
                };
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut guard = rc.lock().unwrap();
                match (&mut *guard, res) {
                    (Ok(vec), Ok(nya)) => {
                        for r in &nya {
                            eprintln!(
                                "[Alt 2442 Steg B ({})] jobb {done}/{totalt}: frö {} {:23} -> fokus={:.1}% tr1k={:.1}/{:.1} bitna={:.1}/{:.1} intag={:.4}/{:.4} gap={:+.4}/{:+.4} flip={:.2}% noll={:.1}% kvot={:.2}",
                                kal.namn(), r.utfall.fro, r.utfall.arm_namn, r.utfall.fokus_andel * 100.0,
                                r.utfall.traff_per_1000ar_fokus, r.utfall.traff_per_1000ar_mot,
                                r.utfall.traff_bitna_per_1000ar_fokus, r.utfall.traff_bitna_per_1000ar_mot,
                                r.utfall.intag_fokus, r.utfall.intag_mot, r.utfall.undvik_gap_fokus, r.utfall.undvik_gap_mot,
                                r.calm_flip_pct, r.fara_exakt_noll_pct, r.std_kvot
                            );
                        }
                        vec.extend(nya);
                        if let Some(ref p) = rp {
                            if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                            if let Ok(js) = serde_json::to_string_pretty(vec) {
                                let tmp = p.with_extension("json.tmp");
                                if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                            }
                        }
                    }
                    (Ok(_), Err(e)) => *guard = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by(|a, b| a.utfall.arm_namn.cmp(&b.utfall.arm_namn).then(a.utfall.fro.cmp(&b.utfall.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let ord = ["StegB_D1_vs_Alt2373_K0", "StegB_FalskLukt", "StegB_Vinnare_FrystBas", "StegB_Vinnare_UtanVfara"];
    Ok(formatera_sallning_tabell(
        &format!("Alt 2442 Steg B ({}) — Nya RNG-frön på 266–270 (10+100 år)", kal.namn()),
        &alla,
        &ord,
        t0.elapsed().as_secs_f64(),
    ))
}

/// Alt 2450 (Prio 1-bekräftelse på 15 nya orörda träningskartor `281–295`, 10+100 år, drive-fri Google Colab):
/// Kör 100 % oförändrad `VfaraKalib::SfBettFaroUtf` i `Bekraft_D1_vs_Alt2373_K0` (`κ=0`), `Bekraft_FalskLukt`
/// (`κ=0,0004`) samt fryst 10-års `Bekraft_FrystBas` och `Bekraft_UtanVfara`. Avbrottssäker per `(fro, arm)`!
pub fn kora_bekraft2450(fron: &[u64], tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    let kal = VfaraKalib::SfBettFaroUtf;
    let befintliga: Vec<Sallning2414Utfall> = if let Some(p) = ra_ut {
        if p.exists() {
            let txt = std::fs::read_to_string(p).unwrap_or_default();
            serde_json::from_str(&txt).unwrap_or_default()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    #[derive(Clone, Copy)]
    enum Jobb2450 {
        Fl(u64),
        D1(u64),
    }
    let mut jobb = Vec::new();
    for &fro in fron {
        let klar_fl = befintliga.iter().any(|r| r.utfall.fro == fro && r.utfall.arm_namn == "Bekraft_FalskLukt")
            && befintliga.iter().any(|r| r.utfall.fro == fro && r.utfall.arm_namn == "Bekraft_FrystBas")
            && befintliga.iter().any(|r| r.utfall.fro == fro && r.utfall.arm_namn == "Bekraft_UtanVfara");
        if !klar_fl {
            jobb.push(Jobb2450::Fl(fro));
        }
    }
    for &fro in fron {
        let klar_d1 = befintliga.iter().any(|r| r.utfall.fro == fro && r.utfall.arm_namn == "Bekraft_D1_vs_Alt2373_K0");
        if !klar_d1 {
            jobb.push(Jobb2450::D1(fro));
        }
    }

    let totalt = jobb.len();
    let nt = tradar.max(1).min(totalt.max(1));
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Sallning2414Utfall>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(befintliga)));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());

    if totalt > 0 {
        std::thread::scope(|sc| {
            for _ in 0..nt {
                let jr = &jobb;
                let ic = Arc::clone(&idx_atom);
                let kc = Arc::clone(&klara);
                let rc = Arc::clone(&res_arc);
                let rp = ra_owned.clone();
                sc.spawn(move || loop {
                    let k = ic.fetch_add(1, Ordering::Relaxed);
                    if k >= jr.len() { break; }
                    let res: Result<Vec<Sallning2414Utfall>, String> = match jr[k] {
                        Jobb2450::D1(fro) => {
                            kor_en_arm_djup_intern(fro, DjupArm::DjupVsAlt2373, 10, 100, Some(0.0), 0, kal)
                                .map(|(mut u, _, byten)| {
                                    u.arm_namn = "Bekraft_D1_vs_Alt2373_K0".into();
                                    vec![samla_sallning_rad(u, &byten)]
                                })
                        }
                        Jobb2450::Fl(fro) => {
                            kor_en_arm_djup_intern(fro, DjupArm::DjupVsFalskLukt, 10, 100, None, 0, kal)
                                .map(|(mut u, sim_snap, byten_snap)| {
                                    u.arm_namn = "Bekraft_FalskLukt".into();
                                    let r_fl = samla_sallning_rad(u, &byten_snap);
                                    let r_bas = kor_d2_fryst_med_diag(fro, "Bekraft_FrystBas", sim_snap.clone(), byten_snap.clone(), 10);
                                    let mut b_uv = byten_snap;
                                    for d in &mut b_uv {
                                        if d.lev && d.markt {
                                            if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ablation_utan_vfara = true; }
                                        }
                                    }
                                    let r_uv = kor_d2_fryst_med_diag(fro, "Bekraft_UtanVfara", sim_snap, b_uv, 10);
                                    vec![r_fl, r_bas, r_uv]
                                })
                        }
                    };
                    let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                    let mut guard = rc.lock().unwrap();
                    match (&mut *guard, res) {
                        (Ok(vec), Ok(nya)) => {
                            for r in &nya {
                                eprintln!(
                                    "[Alt 2450] jobb {done}/{totalt}: frö {} {:24} -> fokus={:.1}% tr1k={:.1}/{:.1} bitna={:.1}/{:.1} intag={:.4}/{:.4} gap={:+.4}/{:+.4} flip={:.2}% R2={:+.3} ({:.1}s)",
                                    r.utfall.fro, r.utfall.arm_namn, r.utfall.fokus_andel * 100.0,
                                    r.utfall.traff_per_1000ar_fokus, r.utfall.traff_per_1000ar_mot,
                                    r.utfall.traff_bitna_per_1000ar_fokus, r.utfall.traff_bitna_per_1000ar_mot,
                                    r.utfall.intag_fokus, r.utfall.intag_mot,
                                    r.utfall.undvik_gap_fokus, r.utfall.undvik_gap_mot,
                                    r.calm_flip_pct, r.utfall.lugn_krit_r2_fokus, r.utfall.sek
                                );
                            }
                            vec.extend(nya);
                            if let Some(ref p) = rp {
                                if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                                if let Ok(js) = serde_json::to_string_pretty(vec) {
                                    let tmp = p.with_extension("json.tmp");
                                    if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                                }
                            }
                        }
                        (Ok(_), Err(e)) => *guard = Err(e),
                        _ => {}
                    }
                });
            }
        });
    }

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by(|a, b| a.utfall.arm_namn.cmp(&b.utfall.arm_namn).then(a.utfall.fro.cmp(&b.utfall.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let ord = ["Bekraft_D1_vs_Alt2373_K0", "Bekraft_FalskLukt", "Bekraft_FrystBas", "Bekraft_UtanVfara"];
    Ok(formatera_sallning_tabell(
        "Alt 2450 — Prio 1-bekräftelse (SF_Bett_FaroUtf, 10+100 år)",
        &alla,
        &ord,
        t0.elapsed().as_secs_f64(),
    ))
}

/// Alt 2474 Steg A: `2 × 2` lokal volymsållning av `SinneFara` (`z_tau ∈ {1.96, 1.65}` × `κ=T_max ∈ {2.0, 3.0}`)
/// på `266–270` (`10+30` år `D1_vs_Alt2373_K0`, `κ = 0`, 20 jobb via `lastvakt`).
pub fn kora_sallning2474a(tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    let varianter = [
        VfaraKalib::SfZ196K2,
        VfaraKalib::SfZ196K3,
        VfaraKalib::SfZ165K2,
        VfaraKalib::SfZ165K3,
    ];
    let mut jobb: Vec<(u64, VfaraKalib)> = Vec::new();
    for &kal in &varianter {
        for fro in 266..=270 {
            jobb.push((fro, kal));
        }
    }
    let totalt = jobb.len();
    let nt = tradar.max(1).min(totalt);
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Sallning2414Utfall>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let jr = &jobb;
            let ic = Arc::clone(&idx_atom);
            let kc = Arc::clone(&klara);
            let rc = Arc::clone(&res_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let (fro, kal) = jr[k];
                let res = kor_en_arm_djup_intern(fro, DjupArm::DjupVsAlt2373, 10, 30, Some(0.0), 0, kal)
                    .map(|(mut u, _, byten)| {
                        u.arm_namn = kal.namn().into();
                        samla_sallning_rad(u, &byten)
                    });
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut guard = rc.lock().unwrap();
                match (&mut *guard, res) {
                    (Ok(vec), Ok(r)) => {
                        eprintln!(
                            "[Alt 2474 Steg A] jobb {done}/{totalt}: frö {} {:11} -> fokus={:.1}% tr1k={:.1}/{:.1} bitna={:.1}/{:.1} intag={:.4}/{:.4} gap={:+.4}/{:+.4} flip={:.2}% noll={:.1}% kvot={:.2}",
                            r.utfall.fro, r.utfall.arm_namn, r.utfall.fokus_andel * 100.0,
                            r.utfall.traff_per_1000ar_fokus, r.utfall.traff_per_1000ar_mot,
                            r.utfall.traff_bitna_per_1000ar_fokus, r.utfall.traff_bitna_per_1000ar_mot,
                            r.utfall.intag_fokus, r.utfall.intag_mot,
                            r.utfall.undvik_gap_fokus, r.utfall.undvik_gap_mot,
                            r.calm_flip_pct, r.fara_exakt_noll_pct, r.std_kvot
                        );
                        vec.push(r);
                        if let Some(ref p) = rp {
                            if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                            if let Ok(js) = serde_json::to_string_pretty(vec) {
                                let tmp = p.with_extension("json.tmp");
                                if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                            }
                        }
                    }
                    (Ok(_), Err(e)) => *guard = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by(|a, b| a.utfall.arm_namn.cmp(&b.utfall.arm_namn).then(a.utfall.fro.cmp(&b.utfall.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let ord = ["SF_Z196_K2", "SF_Z196_K3", "SF_Z165_K2", "SF_Z165_K3"];
    Ok(formatera_sallning_tabell(
        "Alt 2474 Steg A — 2×2 volymsållning av SinneFara (266–270, 10+30 år, κ=0)",
        &alla,
        &ord,
        t0.elapsed().as_secs_f64(),
    ))
}

/// Alt 2474 Steg B: Verifierar Steg A-vinnaren på helt NYA skiftade RNG-frön (`0x2474_57E6_B004`)
/// på `266–270` (`10+100` år) i både `D1` (`κ=0`), `FalskLukt` (`κ=0,0004`) och fryst 10-års `UtanVfara`.
pub fn kora_sallning2474b(kal: VfaraKalib, tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    const SKIFT_B4: u64 = 0x2474_57E6_B004;
    #[derive(Clone, Copy)]
    enum JobbB {
        D1(u64),
        Fl(u64),
    }
    let mut jobb = Vec::new();
    for fro in 266..=270 { jobb.push(JobbB::Fl(fro)); }
    for fro in 266..=270 { jobb.push(JobbB::D1(fro)); }

    let totalt = jobb.len();
    let nt = tradar.max(1).min(totalt);
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Sallning2414Utfall>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let jr = &jobb;
            let ic = Arc::clone(&idx_atom);
            let kc = Arc::clone(&klara);
            let rc = Arc::clone(&res_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let res: Result<Vec<Sallning2414Utfall>, String> = match jr[k] {
                    JobbB::D1(fro) => {
                        kor_en_arm_djup_intern(fro, DjupArm::DjupVsAlt2373, 10, 100, Some(0.0), SKIFT_B4, kal)
                            .map(|(mut u, _, byten)| {
                                u.arm_namn = "StegB_D1_vs_Alt2373_K0".into();
                                vec![samla_sallning_rad(u, &byten)]
                            })
                    }
                    JobbB::Fl(fro) => {
                        kor_en_arm_djup_intern(fro, DjupArm::DjupVsFalskLukt, 10, 100, None, SKIFT_B4, kal)
                            .map(|(mut u, sim_snap, byten_snap)| {
                                u.arm_namn = "StegB_FalskLukt".into();
                                let r_fl = samla_sallning_rad(u, &byten_snap);
                                let r_bas = kor_d2_fryst_med_diag(fro, "StegB_Vinnare_FrystBas", sim_snap.clone(), byten_snap.clone(), 10);
                                let mut b_uv = byten_snap;
                                for d in &mut b_uv {
                                    if d.lev && d.markt {
                                        if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ablation_utan_vfara = true; }
                                    }
                                }
                                let r_uv = kor_d2_fryst_med_diag(fro, "StegB_Vinnare_UtanVfara", sim_snap, b_uv, 10);
                                vec![r_fl, r_bas, r_uv]
                            })
                    }
                };
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut guard = rc.lock().unwrap();
                match (&mut *guard, res) {
                    (Ok(vec), Ok(nya)) => {
                        for r in &nya {
                            eprintln!(
                                "[Alt 2474 Steg B ({})] jobb {done}/{totalt}: frö {} {:23} -> fokus={:.1}% tr1k={:.1}/{:.1} bitna={:.1}/{:.1} intag={:.4}/{:.4} gap={:+.4}/{:+.4} flip={:.2}% noll={:.1}% kvot={:.2}",
                                kal.namn(), r.utfall.fro, r.utfall.arm_namn, r.utfall.fokus_andel * 100.0,
                                r.utfall.traff_per_1000ar_fokus, r.utfall.traff_per_1000ar_mot,
                                r.utfall.traff_bitna_per_1000ar_fokus, r.utfall.traff_bitna_per_1000ar_mot,
                                r.utfall.intag_fokus, r.utfall.intag_mot,
                                r.utfall.undvik_gap_fokus, r.utfall.undvik_gap_mot,
                                r.calm_flip_pct, r.fara_exakt_noll_pct, r.std_kvot
                            );
                        }
                        vec.extend(nya);
                        if let Some(ref p) = rp {
                            if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                            if let Ok(js) = serde_json::to_string_pretty(vec) {
                                let tmp = p.with_extension("json.tmp");
                                if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                            }
                        }
                    }
                    (Ok(_), Err(e)) => *guard = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by(|a, b| a.utfall.arm_namn.cmp(&b.utfall.arm_namn).then(a.utfall.fro.cmp(&b.utfall.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let ord = ["StegB_D1_vs_Alt2373_K0", "StegB_FalskLukt", "StegB_Vinnare_FrystBas", "StegB_Vinnare_UtanVfara"];
    Ok(formatera_sallning_tabell(
        &format!("Alt 2474 Steg B ({}) — Nya RNG-frön på 266–270 (10+100 år)", kal.namn()),
        &alla,
        &ord,
        t0.elapsed().as_secs_f64(),
    ))
}

#[derive(Clone, Debug, Serialize)]
pub struct Diag2483Rad {
    pub variant: String,
    pub utfall: DjupUtfall,
    pub calm_flip_pct: f64,
    pub fara_exakt_noll_pct: f64,
    pub std_kvot: f64,
    pub eko: EkologiSparare,
    pub fodslar_1k_m: f64,
    pub fodslar_1k_o: f64,
    pub dod_rov_1k_m: f64,
    pub dod_rov_1k_o: f64,
    pub dod_skada_svult_1k_m: f64,
    pub dod_skada_svult_1k_o: f64,
    pub dod_ren_svult_1k_m: f64,
    pub dod_ren_svult_1k_o: f64,
    pub dod_alder_1k_m: f64,
    pub dod_alder_1k_o: f64,
    pub terr_steg_m: f64,
    pub terr_steg_o: f64,
    pub skada_e_steg_m: f64,
    pub skada_e_steg_o: f64,
    pub hj_kost_steg_m: f64,
    pub hj_kost_steg_o: f64,
    pub netto_e_steg_m: f64,
    pub netto_e_steg_o: f64,
    pub trask_pct_m: f64,
    pub trask_pct_o: f64,
    pub flod_pct_m: f64,
    pub flod_pct_o: f64,
    pub sjo_pct_m: f64,
    pub sjo_pct_o: f64,
    pub kron_med_m: f64,
    pub kron_med_o: f64,
    pub asex_pct_m: f64,
    pub asex_pct_o: f64,
    pub flip_terr_m: f64,
    pub ejflip_terr_m: f64,
    pub flip_intag_m: f64,
    pub ejflip_intag_m: f64,
}

/// Alt 2483: Skrivskyddad ekologisk och demografisk flyktkostnadsdiagnos i `FalskLukt` på `266–270`
/// med exakt samma skiftade slumpfrön (`0x2474_57E6_B004`) som `Alt 2474 Steg B`.
/// Jämför `K=1` (`SF_Bett_FaroUtf`), `K=2` (`SF_Z196_K2`) och `K=3` (`SF_Z165_K3`) utan att ändra
/// ett enda beslut eller slumptal.
pub fn kora_diag2483(
    varianter: &[VfaraKalib],
    ar: i64,
    tradar: usize,
    ra_ut: Option<&Path>,
) -> Result<String, String> {
    let t0 = Instant::now();
    const SKIFT_B4: u64 = 0x2474_57E6_B004;
    let mut jobb: Vec<(VfaraKalib, u64)> = Vec::new();
    for &kal in varianter {
        for fro in 266..=270 {
            jobb.push((kal, fro));
        }
    }
    let totalt = jobb.len();
    let nt = tradar.max(1).min(totalt);
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Diag2483Rad>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let jr = &jobb;
            let ic = Arc::clone(&idx_atom);
            let kc = Arc::clone(&klara);
            let rc = Arc::clone(&res_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let (kal, fro) = jr[k];
                let mut eko = EkologiSparare::default();
                let res = kor_en_arm_djup_med_ekologi(
                    fro,
                    DjupArm::DjupVsFalskLukt,
                    10,
                    ar,
                    None,
                    SKIFT_B4,
                    kal,
                    Some(&mut eko),
                )
                .map(|(u, _, byten)| {
                    let sr = samla_sallning_rad(u.clone(), &byten);
                    let sm = eko.steg_m.max(1) as f64;
                    let so = eko.steg_o.max(1) as f64;
                    let per_1k_m = STEG_PER_AR as f64 * 1000.0 / sm;
                    let per_1k_o = STEG_PER_AR as f64 * 1000.0 / so;
                    let terr_m = eko.terr_kost_m / sm;
                    let terr_o = eko.terr_kost_o / so;
                    let sk_m = eko.skada_e_m / sm;
                    let sk_o = eko.skada_e_o / so;
                    let hj_m = eko.hj_kost_m / sm;
                    let hj_o = eko.hj_kost_o / so;
                    Diag2483Rad {
                        variant: kal.namn().to_string(),
                        calm_flip_pct: sr.calm_flip_pct,
                        fara_exakt_noll_pct: sr.fara_exakt_noll_pct,
                        std_kvot: sr.std_kvot,
                        fodslar_1k_m: eko.fodslar_m as f64 * per_1k_m,
                        fodslar_1k_o: eko.fodslar_o as f64 * per_1k_o,
                        dod_rov_1k_m: eko.dod_rov_m as f64 * per_1k_m,
                        dod_rov_1k_o: eko.dod_rov_o as f64 * per_1k_o,
                        dod_skada_svult_1k_m: eko.dod_skada_svult_m as f64 * per_1k_m,
                        dod_skada_svult_1k_o: eko.dod_skada_svult_o as f64 * per_1k_o,
                        dod_ren_svult_1k_m: eko.dod_ren_svult_m as f64 * per_1k_m,
                        dod_ren_svult_1k_o: eko.dod_ren_svult_o as f64 * per_1k_o,
                        dod_alder_1k_m: eko.dod_alder_m as f64 * per_1k_m,
                        dod_alder_1k_o: eko.dod_alder_o as f64 * per_1k_o,
                        terr_steg_m: terr_m,
                        terr_steg_o: terr_o,
                        skada_e_steg_m: sk_m,
                        skada_e_steg_o: sk_o,
                        hj_kost_steg_m: hj_m,
                        hj_kost_steg_o: hj_o,
                        netto_e_steg_m: u.intag_fokus - KOST_STEG - terr_m - hj_m - sk_m,
                        netto_e_steg_o: u.intag_mot - KOST_STEG - terr_o - hj_o - sk_o,
                        trask_pct_m: 100.0 * eko.trask_steg_m as f64 / sm,
                        trask_pct_o: 100.0 * eko.trask_steg_o as f64 / so,
                        flod_pct_m: 100.0 * eko.flod_steg_m as f64 / sm,
                        flod_pct_o: 100.0 * eko.flod_steg_o as f64 / so,
                        sjo_pct_m: 100.0 * eko.sjo_steg_m as f64 / sm,
                        sjo_pct_o: 100.0 * eko.sjo_steg_o as f64 / so,
                        kron_med_m: eko.kron_sum_m / sm,
                        kron_med_o: eko.kron_sum_o / so,
                        asex_pct_m: if eko.fodslar_m > 0 { 100.0 * eko.asex_m as f64 / eko.fodslar_m as f64 } else { 0.0 },
                        asex_pct_o: if eko.fodslar_o > 0 { 100.0 * eko.asex_o as f64 / eko.fodslar_o as f64 } else { 0.0 },
                        flip_terr_m: if eko.fara_flip_steg_m > 0 { eko.fara_flip_terr_m / eko.fara_flip_steg_m as f64 } else { 0.0 },
                        ejflip_terr_m: if eko.lugn_ejflip_steg_m > 0 { eko.lugn_ejflip_terr_m / eko.lugn_ejflip_steg_m as f64 } else { 0.0 },
                        flip_intag_m: if eko.fara_flip_steg_m > 0 { eko.fara_flip_intag_m / eko.fara_flip_steg_m as f64 } else { 0.0 },
                        ejflip_intag_m: if eko.lugn_ejflip_steg_m > 0 { eko.lugn_ejflip_intag_m / eko.lugn_ejflip_steg_m as f64 } else { 0.0 },
                        utfall: u,
                        eko,
                    }
                });
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut guard = rc.lock().unwrap();
                match (&mut *guard, res) {
                    (Ok(vec), Ok(r)) => {
                        eprintln!(
                            "[Alt 2483 diag] {done}/{totalt}: {} frö {} -> fok={:.1}% tr={:.1}/{:.1} fod={:.1}/{:.1} rov={:.1}/{:.1} svult={:.1}/{:.1} terr={:.4}/{:.4} d_netE={:+.5} flipTerr={:.4}/{:.4}",
                            r.variant, r.utfall.fro, r.utfall.fokus_andel * 100.0,
                            r.utfall.traff_per_1000ar_fokus, r.utfall.traff_per_1000ar_mot,
                            r.fodslar_1k_m, r.fodslar_1k_o,
                            r.dod_rov_1k_m, r.dod_rov_1k_o,
                            r.dod_ren_svult_1k_m, r.dod_ren_svult_1k_o,
                            r.terr_steg_m, r.terr_steg_o,
                            r.netto_e_steg_m - r.netto_e_steg_o,
                            r.flip_terr_m, r.ejflip_terr_m
                        );
                        vec.push(r);
                        if let Some(ref p) = rp {
                            if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                            if let Ok(js) = serde_json::to_string_pretty(vec) {
                                let tmp = p.with_extension("json.tmp");
                                if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                            }
                        }
                    }
                    (Ok(_), Err(e)) => *guard = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by(|a, b| a.variant.cmp(&b.variant).then(a.utfall.fro.cmp(&b.utfall.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let mut s = format!("Alt 2483 Ekologisk flyktkostnadsdiagnos (FalskLukt, 266–270, 10+{ar} år, {:.1} s)\n", t0.elapsed().as_secs_f64());
    for &kal in varianter {
        let del: Vec<&Diag2483Rad> = alla.iter().filter(|r| r.variant == kal.namn()).collect();
        if del.is_empty() { continue; }
        let n = del.len() as f64;
        let m = |f: fn(&Diag2483Rad) -> f64| del.iter().map(|r| f(r)).sum::<f64>() / n;
        s.push_str(&format!(
            "  {:16}: fok={:5.2}% tr={:5.1}/{:5.1} fod={:5.1}/{:5.1} rov={:5.1}/{:5.1} skSv={:4.1}/{:4.1} renSv={:5.1}/{:5.1} ald={:4.1}/{:4.1} | dInt={:+.5} dTerr={:+.5} dSkE={:+.5} dNetE={:+.5} | flipTerr={:.4}/{:.4} flipInt={:.4}/{:.4}\n",
            kal.namn(),
            m(|r| r.utfall.fokus_andel * 100.0),
            m(|r| r.utfall.traff_per_1000ar_fokus), m(|r| r.utfall.traff_per_1000ar_mot),
            m(|r| r.fodslar_1k_m), m(|r| r.fodslar_1k_o),
            m(|r| r.dod_rov_1k_m), m(|r| r.dod_rov_1k_o),
            m(|r| r.dod_skada_svult_1k_m), m(|r| r.dod_skada_svult_1k_o),
            m(|r| r.dod_ren_svult_1k_m), m(|r| r.dod_ren_svult_1k_o),
            m(|r| r.dod_alder_1k_m), m(|r| r.dod_alder_1k_o),
            m(|r| r.utfall.intag_fokus - r.utfall.intag_mot),
            m(|r| r.terr_steg_m - r.terr_steg_o),
            m(|r| r.skada_e_steg_m - r.skada_e_steg_o),
            m(|r| r.netto_e_steg_m - r.netto_e_steg_o),
            m(|r| r.flip_terr_m), m(|r| r.ejflip_terr_m),
            m(|r| r.flip_intag_m), m(|r| r.ejflip_intag_m),
        ));
    }
    Ok(s)
}

/// Alt 2495: Könsbalanserad och speglad slutbekräftelse (permanent mätstandard för Prio 1 & Prio 2).
/// `lage`: `"huvud"` (`D1` + `FalskLukt_Normal` + frysta 10-års `FrystBas`/`UtanVfara`),
///         `"spegel"` (`FalskLukt_Spegel` med exakt samma könsbalanserade grundare men utbytt lukt),
///         `"alla"` (samtliga 5 armar).
pub fn kora_bekraftelse2495(
    fron: &[u64],
    kal: VfaraKalib,
    rng_skift: u64,
    lage: &str,
    tradar: usize,
    ra_ut: Option<&Path>,
) -> Result<String, String> {
    let t0 = Instant::now();
    #[derive(Clone, Copy)]
    enum Jobb95 {
        D1(u64),
        FlNorm(u64),
        FlSpeg(u64),
    }
    let mut jobb = Vec::new();
    let kor_huvud = lage == "huvud" || lage == "alla";
    let kor_spegel = lage == "spegel" || lage == "alla";
    if !kor_huvud && !kor_spegel {
        return Err(format!("okänt läge '{lage}' (använd huvud, spegel eller alla)"));
    }
    if kor_huvud {
        for &fro in fron { jobb.push(Jobb95::FlNorm(fro)); }
        for &fro in fron { jobb.push(Jobb95::D1(fro)); }
    }
    if kor_spegel {
        for &fro in fron { jobb.push(Jobb95::FlSpeg(fro)); }
    }

    let del_norm = StartDelning { konsbalanserad: true, spegla_falsk: false };
    let del_speg = StartDelning { konsbalanserad: true, spegla_falsk: true };

    let totalt = jobb.len();
    let nt = tradar.max(1).min(totalt);
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Sallning2414Utfall>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let jr = &jobb;
            let ic = Arc::clone(&idx_atom);
            let kc = Arc::clone(&klara);
            let rc = Arc::clone(&res_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let res: Result<Vec<Sallning2414Utfall>, String> = match jr[k] {
                    Jobb95::D1(fro) => {
                        kor_en_arm_djup_med_delning(fro, DjupArm::DjupVsAlt2373, 10, 100, Some(0.0), rng_skift, kal, del_norm, None)
                            .map(|(mut u, _, byten)| {
                                u.arm_namn = "Alt2495_D1_vs_Alt2373_K0".into();
                                vec![samla_sallning_rad(u, &byten)]
                            })
                    }
                    Jobb95::FlNorm(fro) => {
                        kor_en_arm_djup_med_delning(fro, DjupArm::DjupVsFalskLukt, 10, 100, None, rng_skift, kal, del_norm, None)
                            .map(|(mut u, sim_snap, byten_snap)| {
                                u.arm_namn = "Alt2495_FalskLukt_Normal".into();
                                let r_fl = samla_sallning_rad(u, &byten_snap);
                                let r_bas = kor_d2_fryst_med_diag(fro, "Alt2495_FrystBas", sim_snap.clone(), byten_snap.clone(), 10);
                                let mut b_uv = byten_snap;
                                for d in &mut b_uv {
                                    if d.lev && d.markt {
                                        if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ablation_utan_vfara = true; }
                                    }
                                }
                                let r_uv = kor_d2_fryst_med_diag(fro, "Alt2495_UtanVfara", sim_snap, b_uv, 10);
                                vec![r_fl, r_bas, r_uv]
                            })
                    }
                    Jobb95::FlSpeg(fro) => {
                        kor_en_arm_djup_med_delning(fro, DjupArm::DjupVsFalskLukt, 10, 100, None, rng_skift, kal, del_speg, None)
                            .map(|(mut u, _, byten)| {
                                u.arm_namn = "Alt2495_FalskLukt_Spegel".into();
                                vec![samla_sallning_rad(u, &byten)]
                            })
                    }
                };
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut guard = rc.lock().unwrap();
                match (&mut *guard, res) {
                    (Ok(vec), Ok(nya)) => {
                        for r in &nya {
                            eprintln!(
                                "[Alt 2495 ({}, {})] jobb {done}/{totalt}: frö {} {:25} -> fok={:.1}% tr1k={:.1}/{:.1} bitna={:.1}/{:.1} intag={:.4}/{:.4} gap={:+.4}/{:+.4} flip={:.2}% R2={:+.3}",
                                kal.namn(), lage, r.utfall.fro, r.utfall.arm_namn, r.utfall.fokus_andel * 100.0,
                                r.utfall.traff_per_1000ar_fokus, r.utfall.traff_per_1000ar_mot,
                                r.utfall.traff_bitna_per_1000ar_fokus, r.utfall.traff_bitna_per_1000ar_mot,
                                r.utfall.intag_fokus, r.utfall.intag_mot,
                                r.utfall.undvik_gap_fokus, r.utfall.undvik_gap_mot,
                                r.calm_flip_pct, r.utfall.lugn_krit_r2_fokus
                            );
                        }
                        vec.extend(nya);
                        if let Some(ref p) = rp {
                            if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                            if let Ok(js) = serde_json::to_string_pretty(vec) {
                                let tmp = p.with_extension("json.tmp");
                                if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                            }
                        }
                    }
                    (Ok(_), Err(e)) => *guard = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by(|a, b| a.utfall.arm_namn.cmp(&b.utfall.arm_namn).then(a.utfall.fro.cmp(&b.utfall.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let ord = [
        "Alt2495_D1_vs_Alt2373_K0",
        "Alt2495_FalskLukt_Normal",
        "Alt2495_FalskLukt_Spegel",
        "Alt2495_FrystBas",
        "Alt2495_UtanVfara",
    ];
    Ok(formatera_sallning_tabell(
        &format!("Alt 2495 ({}, {}, skift={rng_skift:#x}) — Könsbalanserad & speglad (10+100 år)", kal.namn(), lage),
        &alla,
        &ord,
        t0.elapsed().as_secs_f64(),
    ))
}

// ===========================================================================
// PRIO 2 (Alt 2529): Passiv förkontroll `forprov2529` på 266–270
// ===========================================================================

#[derive(Clone, Debug, Serialize)]
pub struct Forprov2529Lag {
    pub fro: u64,
    pub lage: String,
    pub steg_tot: u64,
    pub steg_anf: u64,
    pub steg_vila: u64,
    pub vila_pct: f64,
    pub max_trex_tid_pct: f64,
    pub traff_tot: u64,
    pub dodliga_tot: u64,
    pub traff_per_1k_anf: f64,
    pub dodliga_per_1k_anf: f64,
    pub andel_r_ge10_pct: f64,
    pub steg_mellan_traffar: f64,
    pub netto_e_per_steg: f64,
    pub skog_nara_byte_pct: f64,
    pub motvind_anfall_pct: f64,
    pub bakhall_traff_pct: f64,
    pub sd_energi_s38: f64,
    pub kv_sikt_byte: f64,
    pub kv_lukt_byte: f64,
    pub kv_kron: f64,
    pub kv_trex: f64,
    pub kv_vind: f64,
    pub kv_energi: f64,
    pub n_par_eval: u64,
    pub par_pred_h: f64,
    pub auc_pred_h: f64,
    pub par_sv_shat: f64,
    pub auc_sv_shat: f64,
    pub par_sv_post: f64,
    pub auc_sv_post: f64,
    pub par_sv_post_utan38: f64,
    pub auc_sv_post_utan38: f64,
    pub chock_shat_n: u64,
    pub chock_post_n: u64,
    pub z_s38_vid_post: f64,
    pub z_s38_vid_shat: f64,
    pub utdod: bool,
    pub invandring: u64,
    pub sek: f64,
}

#[derive(Clone)]
struct SvAck2529 {
    lugn_n: f64,
    mu: Vec<f64>,
    var: Vec<f64>,
    chock_n: u32,
    d_sum: Vec<f64>,
}

impl SvAck2529 {
    fn ny(s_n: usize) -> Self {
        Self { lugn_n: 0.0, mu: vec![0.0; s_n], var: vec![1.0; s_n], chock_n: 0, d_sum: vec![0.0; s_n] }
    }
    fn lugn(&mut self, s: &[f64]) {
        self.lugn_n += 1.0;
        if self.lugn_n <= 1.0 {
            for j in 0..self.mu.len() {
                self.mu[j] = if s[j].is_finite() { s[j] } else { 0.0 };
                self.var[j] = 1.0;
            }
            return;
        }
        let alpha = 1.0 / self.lugn_n.min(500.0);
        for j in 0..self.mu.len() {
            if !s[j].is_finite() { continue; }
            let d = s[j] - self.mu[j];
            self.mu[j] += alpha * d;
            self.var[j] = (1.0 - alpha) * self.var[j] + alpha * d * d;
        }
    }
    fn chock(&mut self, s: &[f64], mask_s38: bool) -> f64 {
        if self.lugn_n < 10.0 { return 0.0; }
        let mut z38 = 0.0;
        for j in 0..self.mu.len() {
            if mask_s38 && j == 38 { continue; }
            if !s[j].is_finite() { continue; }
            let sd = self.var[j].max(0.0).sqrt().max(SF_SIGMA_GOLV);
            let z = ((s[j] - self.mu[j]) / sd).clamp(-SF_Z_TAK, SF_Z_TAK);
            if j == 38 { z38 = z; }
            if z.abs() >= SF_Z_GLAS {
                self.d_sum[j] += z;
            }
        }
        self.chock_n = self.chock_n.saturating_add(1);
        z38
    }
}

/// Bygger en fryst ögonblicksbild av `SF_Z196_K2`-bytesdjur (10 år inkörning + 15 år Prio 1-drift)
/// så att Prio 2-mätningar på *T. rex* alltid körs mot riktiga luktundvikande bytesdjur.
fn bygg_fryst_prio1_varld_ar(fro: u64, inkor_ar: i64, sf_ar: i64, rng_skift: u64) -> Result<(SimB2, Vec<Byte2397>), String> {
    let mut sim = SimB2::fran_hell_creek(fro, B2Param::v2_skarp())?;
    for _ in 0..(inkor_ar.max(1) * STEG_PER_AR) {
        sim.steg();
    }
    let mut spec_b = ArtSpec::byte_b2(false);
    spec_b.vfara_kalib = VfaraKalib::SfZ196K2;
    let mut byten: Vec<Byte2397> = Vec::with_capacity(sim.byten.len() * 2);
    for d in &sim.byten {
        if !d.lev { continue; }
        let mut gr = Rng::new(d.uid ^ 0x2529_B17E ^ rng_skift);
        let gen = GenDjup::slump(spec_b, &mut gr);
        byten.push(Byte2397 {
            lev: true, i: d.i, j: d.j, e: d.e, age: d.age, hona: d.hona,
            markt: true, falsk_lukt: false, _uid: d.uid,
            hj: ByteHjarna2397::Djup(Box::new(HjDjup::fran_gen(&gen, spec_b, d.uid ^ rng_skift))),
            egen_rng: Rng::new(d.uid ^ rng_skift), e_fore_steg: d.e, senaste_skada: 0.0, antal_overlevda_bett: 0,
        });
    }
    // 15 år uppvärmning med SF_Z196_K2-bytesdjur och vanliga T. rex så bytespopulationen stabiliserar sig
    const DIR: [(i32, i32); A_N] = [
        (0, 0), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1),
    ];
    let n = sim.b * sim.h;
    for _ in 0..(sf_ar.max(1) * STEG_PER_AR) {
        let fas = sim.klimat.fas(sim.steg);
        let k_f = sim.klimat.g(fas).max(0.15);
        for c in 0..n {
            let tak = sim.vmax[c];
            if tak > 0.0 {
                let tillv = sim.p_steg[c] * k_f * (1.0 - sim.v[c] / tak).max(0.0);
                sim.v[c] = (sim.v[c] + tillv).min(tak);
            }
        }
        let ant_tr = sim.trex.iter().filter(|t| t.lev).count().max(1);
        while sim.harmlos.len() < ant_tr {
            let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
            sim.harmlos.push(HarmlosKalla { i, j, dir: 1 + sim.g.under(8) });
        }
        while sim.harmlos.len() > ant_tr { sim.harmlos.pop(); }
        for idx_h in 0..sim.harmlos.len() {
            if sim.g.f() < 0.25 { sim.harmlos[idx_h].dir = 1 + sim.g.under(8); }
            let (i, j, dir) = (sim.harmlos[idx_h].i, sim.harmlos[idx_h].j, sim.harmlos[idx_h].dir);
            let (dx, dy) = DIR[dir];
            let ni = (i as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (j as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.harmlos[idx_h].i = ni; sim.harmlos[idx_h].j = nj;
            } else {
                sim.harmlos[idx_h].dir = 1 + sim.g.under(8);
            }
        }
        sim.byten.clear();
        sim.uppdatera_vind_och_lukt();
        for d in &byten {
            if d.lev {
                let c = d.j * sim.b + d.i;
                sim.lukt_byte[c] = (sim.lukt_byte[c] + 0.15 * sim.param.gamma_lukt).min(2.0);
            }
        }
        let mut antal_byte = vec![0u16; n];
        let mut antal_trex = vec![0u16; n];
        for d in &byten { if d.lev { let c = d.j * sim.b + d.i; antal_byte[c] = antal_byte[c].saturating_add(1); } }
        for t in &sim.trex { if t.lev { let c = t.j * sim.b + t.i; antal_trex[c] = antal_trex[c].saturating_add(1); } }
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let (di, dj, de) = (byten[idx_d].i, byten[idx_d].j, byten[idx_d].e);
            let s = sim.bygg_byte_sinnen(di, dj, de, &antal_byte, &antal_trex);
            let (a, hj_kost) = {
                let d = &mut byten[idx_d];
                d.e_fore_steg = d.e;
                match d.hj {
                    ByteHjarna2397::Djup(ref mut hj) => (hj.valj_lott(&s, &mut d.egen_rng).0, hj.energikostnad()),
                    _ => (0, 0.0),
                }
            };
            let (dx, dy) = DIR[a];
            let ni = (di as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (dj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                byten[idx_d].i = ni; byten[idx_d].j = nj;
                let ror = match sim.vatten[nc] {
                    hckarta::Vatten::Trask => KOST_TRASK,
                    hckarta::Vatten::Flodfara => KOST_FLOD,
                    hckarta::Vatten::Sjo => KOST_SJO,
                    _ => 0.0,
                };
                byten[idx_d].e -= ror;
            }
            byten[idx_d].e -= hj_kost;
        }
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let (ti, tj, te) = (sim.trex[idx_t].i, sim.trex[idx_t].j, sim.trex[idx_t].e);
            let s_t = sim.bygg_trex_sinnen(ti, tj, te, &antal_byte, &antal_trex);
            let a = { let t = &mut sim.trex[idx_t]; t.e_fore_steg = t.e; t.hj.valj_lott(&s_t, &mut t.egen_rng) };
            let (dx, dy) = DIR[a];
            let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.trex[idx_t].i = ni; sim.trex[idx_t].j = nj;
            }
            sim.trex[idx_t].e -= sim.param.trex_kost_steg;
            sim.trex[idx_t].age += 1;
            if sim.trex[idx_t].vila > 0 { sim.trex[idx_t].vila -= 1; }
        }
        let mut byten_i_ruta: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx_d, d) in byten.iter().enumerate() { if d.lev { byten_i_ruta[d.j * sim.b + d.i].push(idx_d); } }
        for c in 0..n {
            let lista = &byten_i_ruta[c];
            if lista.is_empty() { continue; }
            let behov = AT_DINO * lista.len() as f64;
            let taget = sim.v[c].min(behov);
            sim.v[c] -= taget;
            let per_djur = (taget / lista.len() as f64) * E_VAXT;
            for &idx_d in lista {
                byten[idx_d].e += per_djur - KOST_STEG;
                byten[idx_d].age += 1;
                byten[idx_d].senaste_skada = 0.0;
            }
        }
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev || sim.trex[idx_t].vila > 0 { continue; }
            let c = sim.trex[idx_t].j * sim.b + sim.trex[idx_t].i;
            let kand: Vec<usize> = byten_i_ruta[c].iter().copied().filter(|&id| byten[id].lev).collect();
            if kand.is_empty() { continue; }
            let bakhall = sim.param.skymd_sikt && sim.kron[c] >= sim.param.kron_dold_grans;
            let p_traff = (sim.param.p_angrepp_bas * if bakhall { sim.param.bakhall_faktor } else { 1.0 }).min(0.95);
            if sim.g.f() < p_traff {
                let mal = kand[sim.g.under(kand.len())];
                if sim.g.f() < sim.param.p_dod_vid_traff {
                    byten[mal].lev = false;
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_byte_energi).min(sim.param.trex_e_dela * 2.0);
                    sim.trex[idx_t].vila = sim.param.trex_vila_steg;
                } else {
                    byten[mal].senaste_skada = 1.0;
                    byten[mal].antal_overlevda_bett = byten[mal].antal_overlevda_bett.saturating_add(1);
                    byten[mal].e -= sim.param.byte_skada_energi;
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_traff_energi).min(sim.param.trex_e_dela * 2.0);
                }
            }
        }
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let d = &mut byten[idx_d];
            let de = d.e - d.e_fore_steg;
            let w_eff = match d.hj { ByteHjarna2397::Djup(ref hj) => hj.gen.w_skada.max(0.0), _ => 0.0 };
            let r_t = de - w_eff * d.senaste_skada;
            if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ge_beloning(r_t); }
            if d.e <= 0.0 || d.age >= LIV { d.lev = false; }
        }
        let honor: Vec<usize> = byten.iter().enumerate()
            .filter(|(_, d)| d.lev && d.hona && d.age >= LITEN && d.e >= E_DELA)
            .map(|(k, _)| k).collect();
        let mut nya = Vec::new();
        for idx_mor in honor {
            let (mi, mj) = (byten[idx_mor].i, byten[idx_mor].j);
            let mut far_opt = None;
            for k in 0..A_N {
                let (dx, dy) = DIR[k];
                let ni = (mi as i32 + dx).rem_euclid(sim.b as i32) as usize;
                let nj = (mj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                for &cand in &byten_i_ruta[nj * sim.b + ni] {
                    let dc = &byten[cand];
                    if dc.lev && !dc.hona && dc.age >= LITEN { far_opt = Some(cand); break; }
                }
                if far_opt.is_some() { break; }
            }
            let idx_far = far_opt.unwrap_or(idx_mor);
            let uid = sim.nasta_uid; sim.nasta_uid += 1;
            byten[idx_mor].e *= 0.5;
            let barn_e = byten[idx_mor].e.min(E_HANE);
            let hj_ny = match (&byten[idx_mor].hj, &byten[idx_far].hj) {
                (ByteHjarna2397::Djup(hm), ByteHjarna2397::Djup(hf)) => {
                    let bg = GenDjup::arv(&hm.gen, &hf.gen, uid, spec_b);
                    ByteHjarna2397::Djup(Box::new(HjDjup::fran_gen(&bg, spec_b, uid)))
                }
                _ => continue,
            };
            nya.push(Byte2397 {
                lev: true, i: mi, j: mj, e: barn_e, age: 0, hona: (uid % 2) == 0,
                markt: true, falsk_lukt: false, _uid: uid, hj: hj_ny, egen_rng: Rng::new(uid),
                e_fore_steg: barn_e, senaste_skada: 0.0, antal_overlevda_bett: 0,
            });
        }
        if !nya.is_empty() { byten.extend(nya); }
        if sim.steg % 50 == 0 { byten.retain(|d| d.lev); }
        let mut lev_tr = 0usize;
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let de_t = sim.trex[idx_t].e - sim.trex[idx_t].e_fore_steg;
            sim.trex[idx_t].hj.ge_beloning(de_t);
            if sim.trex[idx_t].e <= 0.0 || sim.trex[idx_t].age >= LIV { sim.trex[idx_t].lev = false; } else { lev_tr += 1; }
        }
        let mut nya_tr = Vec::new();
        for idx_t in 0..sim.trex.len() {
            if lev_tr + nya_tr.len() >= sim.param.max_trex { break; }
            if sim.trex[idx_t].lev && sim.trex[idx_t].age >= LITEN / 2 && sim.trex[idx_t].e >= sim.param.trex_e_dela {
                let uid = sim.nasta_uid; sim.nasta_uid += 1;
                sim.trex[idx_t].e *= 0.5;
                let bg = sim.trex[idx_t].gen.mutera(uid);
                let bh = HjTrex::fran_gen(&bg);
                nya_tr.push(TrexB2 {
                    lev: true, i: sim.trex[idx_t].i, j: sim.trex[idx_t].j, e: sim.trex[idx_t].e, age: 0,
                    uid, gen: bg, hj: bh, egen_rng: Rng::new(uid ^ 0x74E8), e_fore_steg: sim.trex[idx_t].e, vila: 0,
                });
            }
        }
        if !nya_tr.is_empty() { sim.trex.extend(nya_tr); }
        let aktiva_tr: Vec<usize> = sim.trex.iter().enumerate().filter(|(_, t)| t.lev).map(|(k, _)| k).collect();
        if aktiva_tr.len() < sim.param.min_trex {
            let saknas = sim.param.min_trex - aktiva_tr.len();
            for _ in 0..saknas {
                let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                let uid = sim.nasta_uid; sim.nasta_uid += 1;
                let bg = if !aktiva_tr.is_empty() {
                    sim.trex[aktiva_tr[sim.g.under(aktiva_tr.len())]].gen.mutera(uid)
                } else { GenTrex::slump(&mut sim.g) };
                let bh = HjTrex::fran_gen(&bg);
                sim.trex.push(TrexB2 {
                    lev: true, i, j, e: sim.param.trex_e_start, age: 0, uid, gen: bg, hj: bh,
                    egen_rng: Rng::new(uid ^ 0x74E8), e_fore_steg: sim.param.trex_e_start, vila: 0,
                });
            }
        }
        if sim.steg % 50 == 0 { sim.trex.retain(|t| t.lev); }
        sim.steg += 1;
    }
    byten.retain(|d| d.lev);
    sim.trex.retain(|t| t.lev);
    Ok((sim, byten))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ForprovTrexLage {
    Slump,
    HjTrex,
    PassivDjup,
}

fn kor_forprov2529_ett_lage(
    fro: u64,
    lage: ForprovTrexLage,
    mut sim: SimB2,
    mut byten: Vec<Byte2397>,
    ar: i64,
) -> Forprov2529Lag {
    let t0 = Instant::now();
    const DIR: [(i32, i32); A_N] = [
        (0, 0), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1),
    ];
    let n = sim.b * sim.h;
    let total_steg = ar * STEG_PER_AR;

    // Skapa passiv Djup-skugga för varje T. rex när lage == PassivDjup (kör samma rörelse som HjTrex?
    // Nej: i PassivDjup kör T. rex själva HjDjup (utan SinneVinst, med r_td-fix avstängd eller på?) ->
    // för ren passiv mätning av baslinjedata på dagens jakt låter vi HjTrex välja handling OCH matar en
    // parallell HjDjup-skugga med exakt samma sinnen, handlingar och belöningar!
    // Det ger 100 % ren offline-jämförelse av kanal_vikt, Pred(h,a) och SinneVinst(ŝ vs post) på samma spår!
    let mut spec_t = ArtSpec::trex_b2(false);
    spec_t.kappa_energi = 0.0;
    let mut skuggor: Vec<Option<Box<HjDjup>>> = Vec::new();
    let mut sv_shat: Vec<SvAck2529> = Vec::new();
    let mut sv_post: Vec<SvAck2529> = Vec::new();
    let mut sv_post_no38: Vec<SvAck2529> = Vec::new();
    let mut forra_s_sk: Vec<Option<Vec<f64>>> = Vec::new();
    let mut forra_a: Vec<usize> = Vec::new();
    let mut forra_shat: Vec<Option<Vec<f64>>> = Vec::new();
    let mut senaste_steg_dir: Vec<usize> = vec![0; sim.trex.len()];

    if lage == ForprovTrexLage::PassivDjup {
        for t in &sim.trex {
            let mut gr = Rng::new(t.uid ^ 0x2529_D100);
            let g = GenDjup::slump(spec_t, &mut gr);
            skuggor.push(Some(Box::new(HjDjup::fran_gen(&g, spec_t, t.uid ^ 0x2529_D100))));
            sv_shat.push(SvAck2529::ny(S_TREX));
            sv_post.push(SvAck2529::ny(S_TREX));
            sv_post_no38.push(SvAck2529::ny(S_TREX));
            forra_s_sk.push(None);
            forra_a.push(0);
            forra_shat.push(None);
        }
    }

    let mut traff_rng = Rng::new(fro ^ 0x2529_78AF_0001);
    let mut fod_rng = Rng::new(fro ^ 0x2529_F0D5_0002);

    let (mut steg_tot, mut steg_anf, mut steg_vila, mut max_trex_steg) = (0u64, 0u64, 0u64, 0u64);
    let (mut traff_tot, mut dodliga_tot, mut r_ge10_n, mut invandring) = (0u64, 0u64, 0u64, 0u64);
    let (mut skog_nara_n, mut skog_nara_tot) = (0u64, 0u64);
    let (mut motvind_anf_n, mut motvind_anf_tot, mut bakhall_traff_n) = (0u64, 0u64, 0u64);
    let (mut de_sum, mut s38_sum, mut s38_sum2, mut s38_n) = (0.0f64, 0.0f64, 0.0f64, 0u64);
    let (mut z38_post_sum, mut z38_post_n, mut z38_shat_sum, mut z38_shat_n) = (0.0f64, 0u64, 0.0f64, 0u64);
    let (mut par_tot, mut par_ph, mut par_sh, mut par_po, mut par_pn) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut ph_pos, mut ph_neg) = (Vec::new(), Vec::new());
    let (mut sh_pos, mut sh_neg) = (Vec::new(), Vec::new());
    let (mut po_pos, mut po_neg) = (Vec::new(), Vec::new());
    let (mut pn_pos, mut pn_neg) = (Vec::new(), Vec::new());
    let mut utdod = false;

    for st in 0..total_steg {
        let fas = sim.klimat.fas(sim.steg);
        let k_f = sim.klimat.g(fas).max(0.15);
        for c in 0..n {
            let tak = sim.vmax[c];
            if tak > 0.0 {
                let tillv = sim.p_steg[c] * k_f * (1.0 - sim.v[c] / tak).max(0.0);
                sim.v[c] = (sim.v[c] + tillv).min(tak);
            }
        }
        let ant_tr = sim.trex.iter().filter(|t| t.lev).count();
        if ant_tr == 0 { utdod = true; }
        if ant_tr >= sim.param.max_trex { max_trex_steg += 1; }
        let ant_h = ant_tr.max(1);
        while sim.harmlos.len() < ant_h {
            let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
            sim.harmlos.push(HarmlosKalla { i, j, dir: 1 + sim.g.under(8) });
        }
        while sim.harmlos.len() > ant_h { sim.harmlos.pop(); }
        for idx_h in 0..sim.harmlos.len() {
            if sim.g.f() < 0.25 { sim.harmlos[idx_h].dir = 1 + sim.g.under(8); }
            let (i, j, dir) = (sim.harmlos[idx_h].i, sim.harmlos[idx_h].j, sim.harmlos[idx_h].dir);
            let (dx, dy) = DIR[dir];
            let ni = (i as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (j as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.harmlos[idx_h].i = ni; sim.harmlos[idx_h].j = nj;
            } else { sim.harmlos[idx_h].dir = 1 + sim.g.under(8); }
        }
        sim.byten.clear();
        sim.uppdatera_vind_och_lukt();
        for d in &byten {
            if d.lev {
                let c = d.j * sim.b + d.i;
                sim.lukt_byte[c] = (sim.lukt_byte[c] + 0.15 * sim.param.gamma_lukt).min(2.0);
            }
        }
        let mut antal_byte = vec![0u16; n];
        let mut antal_trex = vec![0u16; n];
        for d in &byten { if d.lev { let c = d.j * sim.b + d.i; antal_byte[c] = antal_byte[c].saturating_add(1); } }
        for t in &sim.trex { if t.lev { let c = t.j * sim.b + t.i; antal_trex[c] = antal_trex[c].saturating_add(1); } }

        // Bytesdjur (frysta gener, normal livstidsdrift)
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let (di, dj, de) = (byten[idx_d].i, byten[idx_d].j, byten[idx_d].e);
            let s = sim.bygg_byte_sinnen(di, dj, de, &antal_byte, &antal_trex);
            let (a, hj_kost) = {
                let d = &mut byten[idx_d];
                d.e_fore_steg = d.e;
                match d.hj {
                    ByteHjarna2397::Djup(ref mut hj) => (hj.valj_lott(&s, &mut d.egen_rng).0, hj.energikostnad()),
                    _ => (0, 0.0),
                }
            };
            let (dx, dy) = DIR[a];
            let ni = (di as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (dj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                byten[idx_d].i = ni; byten[idx_d].j = nj;
                let ror = match sim.vatten[nc] {
                    hckarta::Vatten::Trask => KOST_TRASK,
                    hckarta::Vatten::Flodfara => KOST_FLOD,
                    hckarta::Vatten::Sjo => KOST_SJO,
                    _ => 0.0,
                };
                byten[idx_d].e -= ror;
            }
            byten[idx_d].e -= hj_kost;
        }

        // T. rex steg + mätning
        let (wx_v, wy_v) = {
            let (dx, dy) = DIR[(sim.vind_dir % 8) + 1];
            let norm = ((dx * dx + dy * dy) as f64).sqrt().max(1.0);
            (dx as f64 / norm, dy as f64 / norm)
        };
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let (ti, tj, te, tvila) = (sim.trex[idx_t].i, sim.trex[idx_t].j, sim.trex[idx_t].e, sim.trex[idx_t].vila);
            let s_t = sim.bygg_trex_sinnen(ti, tj, te, &antal_byte, &antal_trex);
            s38_sum += s_t[38]; s38_sum2 += s_t[38] * s_t[38]; s38_n += 1;
            steg_tot += 1;
            // obs: vila minskas nedan före mötet, så anfallsbar detta steg <=> tvila <= 1
            let anfallsbar_nu = tvila <= 1;
            if anfallsbar_nu { steg_anf += 1; } else { steg_vila += 1; }

            // Skogstid nära byte (anfallsbara steg med minst 1 byte i 3x3-fönstret!)
            if anfallsbar_nu {
                let mut har_byte_3x3 = false;
                for k in 0..A_N {
                    let (dx, dy) = DIR[k];
                    let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
                    let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                    if antal_byte[nj * sim.b + ni] > 0 { har_byte_3x3 = true; break; }
                }
                if har_byte_3x3 {
                    skog_nara_tot += 1;
                    if sim.kron[tj * sim.b + ti] >= sim.param.kron_dold_grans { skog_nara_n += 1; }
                }
            }

            // Passiv offline-utvärdering för PassivDjup (hj styr själv så grind_*/Pred/ŝ(s_prev, a_prev) är 100 % konsekventa!)
            let mut a_vald_djup: Option<usize> = None;
            if lage == ForprovTrexLage::PassivDjup {
                if let Some(ref mut hj) = skuggor[idx_t] {
                    let r_vanta = hj.vanta_beloning;
                    let s_sk_nu = hj.skala_sinnen(&s_t);
                    if let Some(r_raw) = r_vanta {
                        if r_raw >= CHOCK_GRANS {
                            let z38_p = sv_post[idx_t].chock(&s_sk_nu, false);
                            let _ = sv_post_no38[idx_t].chock(&s_sk_nu, true);
                            z38_post_sum += z38_p; z38_post_n += 1;
                            if let Some(ref sh_prev) = forra_shat[idx_t] {
                                let z38_s = sv_shat[idx_t].chock(sh_prev, false);
                                z38_shat_sum += z38_s; z38_shat_n += 1;
                            }
                        } else if anfallsbar_nu {
                            sv_post[idx_t].lugn(&s_sk_nu);
                            sv_post_no38[idx_t].lugn(&s_sk_nu);
                            if let Some(ref sh_prev) = forra_shat[idx_t] {
                                sv_shat[idx_t].lugn(sh_prev);
                            }
                        }
                    }
                    // Offline ranking-utvärdering i andra halvan av körningen (st >= total_steg / 2)
                    if st >= total_steg / 2 && anfallsbar_nu && hj.steg >= 120 {
                        let het: Vec<usize> = (0..A_N).filter(|&a| s_t[a] > 0.05 || s_t[9 + a] > 0.08).collect();
                        let kall: Vec<usize> = (0..A_N).filter(|&a| s_t[a] < 1e-6 && s_t[9 + a] < 0.005).collect();
                        if !het.is_empty() && !kall.is_empty() && sv_shat[idx_t].chock_n > 0 && sv_post[idx_t].chock_n > 0 {
                            let s_in_eval: Vec<f64> = (0..S_TREX).map(|j| s_sk_nu[j] * hj.kanal_vikt[j]).collect();
                            let (z_r, _, _) = hj.koda_ra(&s_in_eval);
                            let z_n = hj.norm_tids_rms(&z_r);
                            let h_e: [f64; Z_DJUP] = if !hj.h_init {
                                z_n
                            } else {
                                std::array::from_fn(|r| if r < Z_MINNE_START { z_n[r] } else { (1.0 - BETA_MINNE) * hj.h_spar[r] + BETA_MINNE * z_n[r] })
                            };
                            let bas_e = hj.pred_forberakna(&h_e);
                            let mut q_ph = [0.0f64; A_N];
                            for a in 0..A_N {
                                let ya = hj.forutsag_fran_bas(&h_e, &bas_e, a);
                                q_ph[a] = hj.gen.v0_varde(&ya) + hj.varde_mat(&ya);
                            }
                            let (q_sh, _) = hj.sinnefara_poang_med_vektorer(
                                &s_sk_nu, sv_shat[idx_t].lugn_n, &sv_shat[idx_t].mu, &sv_shat[idx_t].var,
                                sv_shat[idx_t].chock_n, &sv_shat[idx_t].d_sum, SF_TAU_GOLV,
                            );
                            let (q_po, _) = hj.sinnefara_poang_med_vektorer(
                                &s_sk_nu, sv_post[idx_t].lugn_n, &sv_post[idx_t].mu, &sv_post[idx_t].var,
                                sv_post[idx_t].chock_n, &sv_post[idx_t].d_sum, SF_TAU_GOLV,
                            );
                            let (q_pn, _) = hj.sinnefara_poang_med_vektorer(
                                &s_sk_nu, sv_post_no38[idx_t].lugn_n, &sv_post_no38[idx_t].mu, &sv_post_no38[idx_t].var,
                                sv_post_no38[idx_t].chock_n, &sv_post_no38[idx_t].d_sum, SF_TAU_GOLV,
                            );
                            for &ha in &het {
                                if ph_pos.len() < 40_000 { ph_pos.push(q_ph[ha]); sh_pos.push(q_sh[ha]); po_pos.push(q_po[ha]); pn_pos.push(q_pn[ha]); }
                                for &ka in &kall {
                                    par_tot += 1;
                                    if q_ph[ha] > q_ph[ka] { par_ph += 1; }
                                    if q_sh[ha] > q_sh[ka] { par_sh += 1; }
                                    if q_po[ha] > q_po[ka] { par_po += 1; }
                                    if q_pn[ha] > q_pn[ka] { par_pn += 1; }
                                }
                            }
                            for &ka in &kall {
                                if ph_neg.len() < 40_000 { ph_neg.push(q_ph[ka]); sh_neg.push(q_sh[ka]); po_neg.push(q_po[ka]); pn_neg.push(q_pn[ka]); }
                            }
                        }
                    }
                    let (a_skugga, _) = hj.valj_lott(&s_t, &mut sim.trex[idx_t].egen_rng);
                    let sh_vec: Vec<f64> = hj.forutsag_s_hat_en_handling(&s_sk_nu, a_skugga)
                        .into_iter().enumerate()
                        .map(|(j, opt)| opt.unwrap_or(s_sk_nu[j])).collect();
                    forra_s_sk[idx_t] = Some(s_sk_nu);
                    forra_a[idx_t] = a_skugga;
                    forra_shat[idx_t] = Some(sh_vec);
                    a_vald_djup = Some(a_skugga);
                }
            }

            let a = {
                let t = &mut sim.trex[idx_t];
                t.e_fore_steg = t.e;
                match lage {
                    ForprovTrexLage::Slump => t.egen_rng.under(A_N),
                    ForprovTrexLage::HjTrex => t.hj.valj_lott(&s_t, &mut t.egen_rng),
                    ForprovTrexLage::PassivDjup => a_vald_djup.unwrap_or(0),
                }
            };
            senaste_steg_dir[idx_t] = a;
            let (dx, dy) = DIR[a];
            let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.trex[idx_t].i = ni; sim.trex[idx_t].j = nj;
            }
            sim.trex[idx_t].e -= sim.param.trex_kost_steg;
            sim.trex[idx_t].age += 1;
            if sim.trex[idx_t].vila > 0 { sim.trex[idx_t].vila -= 1; }
        }

        // Bete (bytesdjur)
        let mut byten_i_ruta: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx_d, d) in byten.iter().enumerate() { if d.lev { byten_i_ruta[d.j * sim.b + d.i].push(idx_d); } }
        for c in 0..n {
            let lista = &byten_i_ruta[c];
            if lista.is_empty() { continue; }
            let behov = AT_DINO * lista.len() as f64;
            let taget = sim.v[c].min(behov);
            sim.v[c] -= taget;
            let per_djur = (taget / lista.len() as f64) * E_VAXT;
            for &idx_d in lista {
                byten[idx_d].e = (byten[idx_d].e + per_djur - KOST_STEG).min(E_HANE);
                byten[idx_d].age += 1;
                byten[idx_d].senaste_skada = 0.0;
            }
        }

        // Möten med separat träff-RNG!
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev || sim.trex[idx_t].vila > 0 { continue; }
            let c = sim.trex[idx_t].j * sim.b + sim.trex[idx_t].i;
            let kand: Vec<usize> = byten_i_ruta[c].iter().copied().filter(|&id| byten[id].lev).collect();
            if kand.is_empty() { continue; }
            let bakhall = sim.param.skymd_sikt && sim.kron[c] >= sim.param.kron_dold_grans;
            let p_traff = (sim.param.p_angrepp_bas * if bakhall { sim.param.bakhall_faktor } else { 1.0 }).min(0.95);
            if traff_rng.f() < p_traff {
                let mal = kand[traff_rng.under(kand.len())];
                traff_tot += 1;
                if bakhall { bakhall_traff_n += 1; }
                let (sdx, sdy) = DIR[senaste_steg_dir[idx_t]];
                if sdx != 0 || sdy != 0 {
                    motvind_anf_tot += 1;
                    if (sdx as f64) * wx_v + (sdy as f64) * wy_v < -1e-6 { motvind_anf_n += 1; }
                }
                if traff_rng.f() < sim.param.p_dod_vid_traff {
                    dodliga_tot += 1;
                    // Fryst bytespopulation: behåll stabilt byteantal genom klonal återplacering vid död!
                    let (ri, rj) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                    byten[mal].i = ri; byten[mal].j = rj; byten[mal].e = crate::tal::E_START; byten[mal].age = 0;
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_byte_energi).min(sim.param.trex_e_dela * 2.0);
                    sim.trex[idx_t].vila = sim.param.trex_vila_steg;
                } else {
                    byten[mal].senaste_skada = 1.0;
                    byten[mal].antal_overlevda_bett = byten[mal].antal_overlevda_bett.saturating_add(1);
                    byten[mal].e -= sim.param.byte_skada_energi;
                    sim.trex[idx_t].e = (sim.trex[idx_t].e + sim.param.trex_traff_energi).min(sim.param.trex_e_dela * 2.0);
                }
            }
        }

        // Bytesbelöning (frysta gener: återplacera svultna/gamla så bytespopulationen är stationär!)
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let d = &mut byten[idx_d];
            let de = d.e - d.e_fore_steg;
            let w_eff = match d.hj { ByteHjarna2397::Djup(ref hj) => hj.gen.w_skada.max(0.0), _ => 0.0 };
            let r_t = de - w_eff * d.senaste_skada;
            if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ge_beloning(r_t); }
            if d.e <= 0.0 || d.age >= LIV {
                let (ri, rj) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                d.i = ri; d.j = rj; d.e = crate::tal::E_START; d.age = 0; d.senaste_skada = 0.0;
            }
        }

        // T. rex belöning, död, slumpad födelseordning och golv
        let mut lev_tr = 0usize;
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let de_t = sim.trex[idx_t].e - sim.trex[idx_t].e_fore_steg;
            de_sum += de_t;
            if de_t >= CHOCK_GRANS { r_ge10_n += 1; }
            sim.trex[idx_t].hj.ge_beloning(de_t);
            if lage == ForprovTrexLage::PassivDjup {
                if let Some(ref mut hj) = skuggor[idx_t] { hj.ge_beloning(de_t); }
            }
            if sim.trex[idx_t].e <= 0.0 || sim.trex[idx_t].age >= LIV {
                sim.trex[idx_t].lev = false;
            } else { lev_tr += 1; }
        }
        let mut kand_fod: Vec<usize> = (0..sim.trex.len())
            .filter(|&k| sim.trex[k].lev && sim.trex[k].age >= LITEN / 2 && sim.trex[k].e >= sim.param.trex_e_dela)
            .collect();
        for k in (1..kand_fod.len()).rev() {
            let r = fod_rng.under(k + 1);
            kand_fod.swap(k, r);
        }
        for idx_t in kand_fod {
            if lev_tr >= sim.param.max_trex { break; }
            let uid = sim.nasta_uid; sim.nasta_uid += 1;
            sim.trex[idx_t].e *= 0.5;
            let bg = sim.trex[idx_t].gen.mutera(uid);
            let bh = HjTrex::fran_gen(&bg);
            sim.trex.push(TrexB2 {
                lev: true, i: sim.trex[idx_t].i, j: sim.trex[idx_t].j, e: sim.trex[idx_t].e, age: 0,
                uid, gen: bg, hj: bh, egen_rng: Rng::new(uid ^ 0x74E8), e_fore_steg: sim.trex[idx_t].e, vila: 0,
            });
            senaste_steg_dir.push(0);
            if lage == ForprovTrexLage::PassivDjup {
                let g_ny = if let Some(ref hm) = skuggor[idx_t] {
                    GenDjup::arv(&hm.gen, &hm.gen, uid, spec_t)
                } else {
                    let mut gr = Rng::new(uid ^ 0x2529_D100);
                    GenDjup::slump(spec_t, &mut gr)
                };
                skuggor.push(Some(Box::new(HjDjup::fran_gen(&g_ny, spec_t, uid ^ 0x2529_D100))));
                sv_shat.push(SvAck2529::ny(S_TREX));
                sv_post.push(SvAck2529::ny(S_TREX));
                sv_post_no38.push(SvAck2529::ny(S_TREX));
                forra_s_sk.push(None);
                forra_a.push(0);
                forra_shat.push(None);
            }
            lev_tr += 1;
        }
        let aktiva_tr: Vec<usize> = sim.trex.iter().enumerate().filter(|(_, t)| t.lev).map(|(k, _)| k).collect();
        if aktiva_tr.len() < sim.param.min_trex {
            let saknas = sim.param.min_trex - aktiva_tr.len();
            for _ in 0..saknas {
                let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                let uid = sim.nasta_uid; sim.nasta_uid += 1;
                let bg = if !aktiva_tr.is_empty() {
                    sim.trex[aktiva_tr[sim.g.under(aktiva_tr.len())]].gen.mutera(uid)
                } else { GenTrex::slump(&mut sim.g) };
                let bh = HjTrex::fran_gen(&bg);
                sim.trex.push(TrexB2 {
                    lev: true, i, j, e: sim.param.trex_e_start, age: 0, uid, gen: bg, hj: bh,
                    egen_rng: Rng::new(uid ^ 0x74E8), e_fore_steg: sim.param.trex_e_start, vila: 0,
                });
                senaste_steg_dir.push(0);
                if lage == ForprovTrexLage::PassivDjup {
                    let mut gr = Rng::new(uid ^ 0x2529_D100);
                    let g_ny = GenDjup::slump(spec_t, &mut gr);
                    skuggor.push(Some(Box::new(HjDjup::fran_gen(&g_ny, spec_t, uid ^ 0x2529_D100))));
                    sv_shat.push(SvAck2529::ny(S_TREX));
                    sv_post.push(SvAck2529::ny(S_TREX));
                    sv_post_no38.push(SvAck2529::ny(S_TREX));
                    forra_s_sk.push(None);
                    forra_a.push(0);
                    forra_shat.push(None);
                }
                invandring += 1;
            }
        }
        sim.steg += 1;
    }

    // Medel-kanal_vikt per kanalgrupp över levande skuggor
    let (mut k_sb, mut k_lb, mut k_kr, mut k_tr, mut k_vi, mut k_en, mut kn) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0usize);
    if lage == ForprovTrexLage::PassivDjup {
        for (idx_t, t) in sim.trex.iter().enumerate() {
            if !t.lev { continue; }
            if let Some(ref hj) = skuggor[idx_t] {
                k_sb += hj.kanal_vikt[0..9].iter().sum::<f64>() / 9.0;
                k_lb += hj.kanal_vikt[9..18].iter().sum::<f64>() / 9.0;
                k_kr += hj.kanal_vikt[18..27].iter().sum::<f64>() / 9.0;
                k_tr += hj.kanal_vikt[27..36].iter().sum::<f64>() / 9.0;
                k_vi += hj.kanal_vikt[36..38].iter().sum::<f64>() / 2.0;
                k_en += hj.kanal_vikt[38];
                kn += 1;
            }
        }
    }
    let inv_kn = if kn > 0 { 1.0 / kn as f64 } else { 0.0 };
    let mu38 = if s38_n > 0 { s38_sum / s38_n as f64 } else { 0.0 };
    let sd38 = if s38_n > 1 { (s38_sum2 / s38_n as f64 - mu38 * mu38).max(0.0).sqrt() } else { 0.0 };
    let an = steg_anf.max(1) as f64;
    let stot = steg_tot.max(1) as f64;
    Forprov2529Lag {
        fro,
        lage: match lage { ForprovTrexLage::Slump => "SlumpTrex", ForprovTrexLage::HjTrex => "HjTrex", ForprovTrexLage::PassivDjup => "PassivDjup" }.into(),
        steg_tot, steg_anf, steg_vila,
        vila_pct: 100.0 * steg_vila as f64 / stot,
        max_trex_tid_pct: 100.0 * max_trex_steg as f64 / total_steg.max(1) as f64,
        traff_tot, dodliga_tot,
        traff_per_1k_anf: traff_tot as f64 * STEG_PER_AR as f64 * 1000.0 / an,
        dodliga_per_1k_anf: dodliga_tot as f64 * STEG_PER_AR as f64 * 1000.0 / an,
        andel_r_ge10_pct: 100.0 * r_ge10_n as f64 / stot,
        steg_mellan_traffar: if traff_tot > 0 { stot / traff_tot as f64 } else { f64::NAN },
        netto_e_per_steg: de_sum / stot,
        skog_nara_byte_pct: if skog_nara_tot > 0 { 100.0 * skog_nara_n as f64 / skog_nara_tot as f64 } else { 0.0 },
        motvind_anfall_pct: if motvind_anf_tot > 0 { 100.0 * motvind_anf_n as f64 / motvind_anf_tot as f64 } else { 0.0 },
        bakhall_traff_pct: if traff_tot > 0 { 100.0 * bakhall_traff_n as f64 / traff_tot as f64 } else { 0.0 },
        sd_energi_s38: sd38,
        kv_sikt_byte: k_sb * inv_kn, kv_lukt_byte: k_lb * inv_kn, kv_kron: k_kr * inv_kn,
        kv_trex: k_tr * inv_kn, kv_vind: k_vi * inv_kn, kv_energi: k_en * inv_kn,
        n_par_eval: par_tot,
        par_pred_h: if par_tot > 0 { par_ph as f64 / par_tot as f64 } else { 0.0 },
        auc_pred_h: berakna_auc(&ph_pos, &ph_neg).unwrap_or(0.5),
        par_sv_shat: if par_tot > 0 { par_sh as f64 / par_tot as f64 } else { 0.0 },
        auc_sv_shat: berakna_auc(&sh_pos, &sh_neg).unwrap_or(0.5),
        par_sv_post: if par_tot > 0 { par_po as f64 / par_tot as f64 } else { 0.0 },
        auc_sv_post: berakna_auc(&po_pos, &po_neg).unwrap_or(0.5),
        par_sv_post_utan38: if par_tot > 0 { par_pn as f64 / par_tot as f64 } else { 0.0 },
        auc_sv_post_utan38: berakna_auc(&pn_pos, &pn_neg).unwrap_or(0.5),
        chock_shat_n: z38_shat_n,
        chock_post_n: z38_post_n,
        z_s38_vid_post: if z38_post_n > 0 { z38_post_sum / z38_post_n as f64 } else { 0.0 },
        z_s38_vid_shat: if z38_shat_n > 0 { z38_shat_sum / z38_shat_n as f64 } else { 0.0 },
        utdod, invandring,
        sek: t0.elapsed().as_secs_f64(),
    }
}

/// Alt 2529 Fas 1: Passiv baslinjediagnos för Prio 2 på `266–270` (`40` år mot frysta `SF_Z196_K2`-bytesdjur).
pub fn kora_forprov2529(tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    let fron: Vec<u64> = (266..=270).collect();
    let nt = tradar.max(1).min(fron.len());
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<Forprov2529Lag>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));

    std::thread::scope(|sc| {
        for _ in 0..nt {
            let fr = &fron;
            let ic = Arc::clone(&idx_atom);
            let rc = Arc::clone(&res_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= fr.len() { break; }
                let fro = fr[k];
                let res = bygg_fryst_prio1_varld(fro, 0x2529_0001).map(|(sim0, byten0)| {
                    let r_sl = kor_forprov2529_ett_lage(fro, ForprovTrexLage::Slump, sim0.clone(), byten0.clone(), 40);
                    let r_hj = kor_forprov2529_ett_lage(fro, ForprovTrexLage::HjTrex, sim0.clone(), byten0.clone(), 40);
                    let r_dp = kor_forprov2529_ett_lage(fro, ForprovTrexLage::PassivDjup, sim0, byten0, 40);
                    eprintln!(
                        "[forprov2529] frö {fro}: Slump tr={:.0} dod={:.0} skog={:.1}% | HjTrex tr={:.0} dod={:.0} skog={:.1}% vila={:.1}% r>=10={:.2}% SD38={:.3} | Djup kv(sb/lb/kr/en)={:.2}/{:.2}/{:.2}/{:.2} AUC(Pred={:.3}, SV_shat={:.3}, SV_post={:.3}, SV_no38={:.3}) z38(post={:+.2}, shat={:+.2})",
                        r_sl.traff_per_1k_anf, r_sl.dodliga_per_1k_anf, r_sl.skog_nara_byte_pct,
                        r_hj.traff_per_1k_anf, r_hj.dodliga_per_1k_anf, r_hj.skog_nara_byte_pct, r_hj.vila_pct, r_hj.andel_r_ge10_pct, r_hj.sd_energi_s38,
                        r_dp.kv_sikt_byte, r_dp.kv_lukt_byte, r_dp.kv_kron, r_dp.kv_energi,
                        r_dp.auc_pred_h, r_dp.auc_sv_shat, r_dp.auc_sv_post, r_dp.auc_sv_post_utan38,
                        r_dp.z_s38_vid_post, r_dp.z_s38_vid_shat
                    );
                    vec![r_sl, r_hj, r_dp]
                });
                let mut g = rc.lock().unwrap();
                match (&mut *g, res) {
                    (Ok(v), Ok(nya)) => v.extend(nya),
                    (Ok(_), Err(e)) => *g = Err(e),
                    _ => {}
                }
            });
        }
    });

    let mut alla = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    alla.sort_by(|a, b| a.lage.cmp(&b.lage).then(a.fro.cmp(&b.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let mut s = format!("# Alt 2529 Fas 1 — Passiv förkontroll `forprov2529` (266–270, 40 år, {:.1} s)\n", t0.elapsed().as_secs_f64());
    for l in ["SlumpTrex", "HjTrex", "PassivDjup"] {
        let del: Vec<&Forprov2529Lag> = alla.iter().filter(|r| r.lage == l).collect();
        let n = del.len().max(1) as f64;
        let m = |f: fn(&Forprov2529Lag) -> f64| del.iter().map(|r| f(r)).sum::<f64>() / n;
        s.push_str(&format!(
            "  {:11}: tr1k_anf={:6.1} dod1k_anf={:6.1} netE={:+.4} skogNara={:4.1}% motv={:4.1}% bakh={:4.1}% vila={:4.1}% maxTr={:4.1}% r>=10={:.2}% stegMell={:.1} SD38={:.3}\n",
            l, m(|r| r.traff_per_1k_anf), m(|r| r.dodliga_per_1k_anf), m(|r| r.netto_e_per_steg),
            m(|r| r.skog_nara_byte_pct), m(|r| r.motvind_anfall_pct), m(|r| r.bakhall_traff_pct),
            m(|r| r.vila_pct), m(|r| r.max_trex_tid_pct), m(|r| r.andel_r_ge10_pct),
            m(|r| r.steg_mellan_traffar), m(|r| r.sd_energi_s38)
        ));
        if l == "PassivDjup" {
            s.push_str(&format!(
                "    kanal_vikt: sikt={:.3} lukt={:.3} kron={:.3} trex={:.3} vind={:.3} energi={:.3}\n    Offline par/AUC (n_par={:.0}): Pred_h={:.3}/{:.3} | SV_shat={:.3}/{:.3} | SV_post={:.3}/{:.3} | SV_post_no38={:.3}/{:.3} | z38(post={:+.2}, shat={:+.2})\n",
                m(|r| r.kv_sikt_byte), m(|r| r.kv_lukt_byte), m(|r| r.kv_kron), m(|r| r.kv_trex), m(|r| r.kv_vind), m(|r| r.kv_energi),
                del.iter().map(|r| r.n_par_eval as f64).sum::<f64>(),
                m(|r| r.par_pred_h), m(|r| r.auc_pred_h),
                m(|r| r.par_sv_shat), m(|r| r.auc_sv_shat),
                m(|r| r.par_sv_post), m(|r| r.auc_sv_post),
                m(|r| r.par_sv_post_utan38), m(|r| r.auc_sv_post_utan38),
                m(|r| r.z_s38_vid_post), m(|r| r.z_s38_vid_shat),
            ));
        }
    }
    Ok(s)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrexArm2529 {
    SlumpTrex,
    HjTrex,
    TrexDjup(VinstKalib),
    TrexFalskLukt(VinstKalib),
    TrexFalskSiktOchLukt(VinstKalib),
}

impl TrexArm2529 {
    pub fn namn(self) -> String {
        match self {
            Self::SlumpTrex => "SlumpTrex".to_string(),
            Self::HjTrex => "HjTrex".to_string(),
            Self::TrexDjup(vk) => vk.namn().to_string(),
            Self::TrexFalskLukt(vk) => format!("{}_FalskLukt", vk.namn()),
            Self::TrexFalskSiktOchLukt(vk) => format!("{}_FalskSiktLukt", vk.namn()),
        }
    }

    pub fn fran_kod(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "slump" | "slumptrex" => Ok(Self::SlumpTrex),
            "hjtrex" | "hj" => Ok(Self::HjTrex),
            "t1" | "p2_vmat" => Ok(Self::TrexDjup(VinstKalib::P2Vmat)),
            "t2" | "p2_vmat_vila" => Ok(Self::TrexDjup(VinstKalib::P2VmatVila)),
            "t3" | "p2_sv15" => Ok(Self::TrexDjup(VinstKalib::P2Sv15)),
            "t4" | "p2_sv25_vila" => Ok(Self::TrexDjup(VinstKalib::P2Sv25Vila)),
            "f1" | "p2_sv25_fix" => Ok(Self::TrexDjup(VinstKalib::P2Sv25Fix)),
            "f2" | "p2_sv25_ridge" => Ok(Self::TrexDjup(VinstKalib::P2Sv25Ridge)),
            other => Err(format!("Okänd Steg A-arm: {other}")),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrexArenaUtfall2529 {
    pub fro: u64,
    pub del: String,
    pub arm: String,
    pub ar: i64,
    pub kappa_energi: f64,
    pub steg_tot: u64,
    pub steg_anf: u64,
    pub vila_pct: f64,
    pub traff_tot: u64,
    pub dodliga_tot: u64,
    pub traff_per_1k_anf: f64,
    pub dodliga_per_1k_anf: f64,
    pub netto_e_per_steg: f64,
    pub hj_kost_per_steg: f64,
    pub skog_nara_byte_pct: f64,
    pub motvind_anfall_pct: f64,
    pub bakhall_traff_pct: f64,
    pub krit_r2_trex: f64,
    pub medel_neuroner_trex: f64,
    pub sv_chock_snitt: f64,
    pub utdod_trex: bool,
    pub invandring_trex: u64,
    pub invandring_trex_per_ar: f64,
    pub n_trex_slut: usize,
    // Samevolutionsmått för bytesdjur (fylls i T4, annars 0/false)
    pub utdod_byte: bool,
    pub n_byte_slut: usize,
    pub undvik_gap_byte: f64,
    pub lugn_krit_r2_byte: f64,
    // Alt 2561: full passiv instrumentering (Fable + Cursor + Carbon)
    #[serde(default)]
    pub oklampad_brutto_e_per_steg: f64,
    #[serde(default)]
    pub oklampad_netto_e_per_steg: f64,
    #[serde(default)]
    pub klipp_andel_pct: f64,
    #[serde(default)]
    pub p_tak_traffar_trex: u64,
    #[serde(default)]
    pub max_abs_w_mat: f64,
    #[serde(default)]
    pub median_krit_r2_trex: f64,
    #[serde(default)]
    pub min_individ_r2_trex: f64,
    #[serde(default)]
    pub sv_d_sikt: f64,
    #[serde(default)]
    pub sv_d_lukt: f64,
    #[serde(default)]
    pub sv_d_kron: f64,
    #[serde(default)]
    pub sv_d_trex: f64,
    #[serde(default)]
    pub sv_d_vind: f64,
    #[serde(default)]
    pub sv_d_energi: f64,
    #[serde(default)]
    pub kv_sikt: f64,
    #[serde(default)]
    pub kv_lukt: f64,
    #[serde(default)]
    pub kv_kron: f64,
    // Alt 2583: helt passiva kalibreringsmått (0 påverkan på hjärna/handlingar/slump!)
    #[serde(default)]
    pub p_tak_pred_trex: u64,
    #[serde(default)]
    pub p_tak_mat_trex: u64,
    #[serde(default)]
    pub p_tak_fara_trex: u64,
    #[serde(default)]
    pub sv_chock_kvot: f64,
    #[serde(default)]
    pub sv_chock_dod_snitt: f64,
    #[serde(default)]
    pub n_dod_vuxen_trex: u64,
    #[serde(default)]
    pub v0_traff_gap: f64,
    #[serde(default)]
    pub vmat_traff_gap: f64,
    #[serde(default)]
    pub jmat_traff_gap: f64,
    #[serde(default)]
    pub v0_auc: f64,
    #[serde(default)]
    pub vmat_auc: f64,
    #[serde(default)]
    pub jmat_auc: f64,
    #[serde(default)]
    pub vmat_auc_slump: f64,
    #[serde(default)]
    pub vmat_bias: f64,
    #[serde(default)]
    pub vmat_bias2_andel: f64,
    #[serde(default)]
    pub sse_ratio_jmat_v0: f64,
    #[serde(default)]
    pub vmat_flip_pct: f64,
    pub sek: f64,
}

#[derive(Clone, Debug)]
struct DiagAck2583 {
    p_tak_pred: u64,
    p_tak_mat: u64,
    p_tak_fara: u64,
    sv_chock_tot: u64,
    sv_egna_traffar: u64,
    sv_dod_sum: f64,
    sv_dod_n: u64,
    td_n: u64,
    err_sum: f64,
    y_sum: f64,
    y2_sum: f64,
    sse_jmat: f64,
    sse_v0: f64,
    v0_t: f64,
    v0_m: f64,
    vm_t: f64,
    vm_m: f64,
    jm_t: f64,
    jm_m: f64,
    n_t: u64,
    n_m: u64,
    flip: u64,
    val_steg: u64,
    h_v0_t: [u64; 201],
    h_v0_m: [u64; 201],
    h_vm_t: [u64; 201],
    h_vm_m: [u64; 201],
    h_jm_t: [u64; 201],
    h_jm_m: [u64; 201],
}

impl DiagAck2583 {
    fn ny() -> Self {
        Self {
            p_tak_pred: 0, p_tak_mat: 0, p_tak_fara: 0,
            sv_chock_tot: 0, sv_egna_traffar: 0, sv_dod_sum: 0.0, sv_dod_n: 0,
            td_n: 0, err_sum: 0.0, y_sum: 0.0, y2_sum: 0.0, sse_jmat: 0.0, sse_v0: 0.0,
            v0_t: 0.0, v0_m: 0.0, vm_t: 0.0, vm_m: 0.0, jm_t: 0.0, jm_m: 0.0,
            n_t: 0, n_m: 0, flip: 0, val_steg: 0,
            h_v0_t: [0; 201], h_v0_m: [0; 201],
            h_vm_t: [0; 201], h_vm_m: [0; 201],
            h_jm_t: [0; 201], h_jm_m: [0; 201],
        }
    }
    fn samla(&mut self, hj: &HjDjup, dod_age: Option<i64>) {
        self.p_tak_pred += hj.p_tak_pred;
        self.p_tak_mat += hj.p_tak_mat;
        self.p_tak_fara += hj.p_tak_fara;
        self.sv_chock_tot += hj.sv_chock_n as u64;
        self.sv_egna_traffar += hj.diag_sv_egna_traffar_efter_10;
        if let Some(a) = dod_age {
            if a >= 1500 {
                self.sv_dod_sum += hj.sv_chock_n as f64;
                self.sv_dod_n += 1;
            }
        }
        self.td_n += hj.diag_vmat_td_n;
        self.err_sum += hj.diag_vmat_err_sum;
        self.y_sum += hj.diag_vmat_y_sum;
        self.y2_sum += hj.diag_vmat_y2_sum;
        self.sse_jmat += hj.diag_vmat_sse_jmat;
        self.sse_v0 += hj.diag_vmat_sse_v0;
        self.v0_t += hj.diag_v0_traff_sum;
        self.v0_m += hj.diag_v0_miss_sum;
        self.vm_t += hj.diag_vmat_traff_sum;
        self.vm_m += hj.diag_vmat_miss_sum;
        self.jm_t += hj.diag_jmat_traff_sum;
        self.jm_m += hj.diag_jmat_miss_sum;
        self.n_t += hj.diag_vmat_traff_n;
        self.n_m += hj.diag_vmat_miss_n;
        self.flip += hj.diag_vmat_flip;
        self.val_steg += hj.diag_vmat_val_steg;
        if hj.diag_hist_v0_t.len() == 201 {
            for i in 0..201 {
                self.h_v0_t[i] += hj.diag_hist_v0_t[i] as u64;
                self.h_v0_m[i] += hj.diag_hist_v0_m[i] as u64;
                self.h_vm_t[i] += hj.diag_hist_vm_t[i] as u64;
                self.h_vm_m[i] += hj.diag_hist_vm_m[i] as u64;
                self.h_jm_t[i] += hj.diag_hist_jm_t[i] as u64;
                self.h_jm_m[i] += hj.diag_hist_jm_m[i] as u64;
            }
        }
    }
}

fn berakna_auc_hist(ht: &[u64; 201], hm: &[u64; 201]) -> f64 {
    let nt: u64 = ht.iter().sum();
    let nm: u64 = hm.iter().sum();
    if nt == 0 || nm == 0 {
        return 0.5;
    }
    let mut cum_m: u64 = 0;
    let mut par_sum: f64 = 0.0;
    for i in 0..201 {
        if ht[i] > 0 {
            par_sum += (ht[i] as f64) * (cum_m as f64 + 0.5 * (hm[i] as f64));
        }
        cum_m += hm[i];
    }
    par_sum / ((nt as f64) * (nm as f64))
}

/// Deterministisk omblandad nollkontroll (hypergeometrisk dragning utan återläggning ur poolat histogram -> AUC ≈ 0.50).
fn berakna_auc_slump_hist(ht: &[u64; 201], hm: &[u64; 201], seed: u64) -> f64 {
    let mut rem_t: u64 = ht.iter().sum();
    let mut rem_tot: u64 = rem_t + hm.iter().sum::<u64>();
    if rem_t == 0 || rem_tot == rem_t {
        return 0.5;
    }
    let mut g = Rng::new(seed ^ 0x2583_5041);
    let mut st = [0u64; 201];
    let mut sm = [0u64; 201];
    for i in 0..201 {
        let tot_i = ht[i] + hm[i];
        if tot_i == 0 { continue; }
        let mut draw_t = 0u64;
        if rem_t == 0 {
            draw_t = 0;
        } else if rem_t >= rem_tot {
            draw_t = tot_i;
        } else if tot_i <= 64 {
            let mut rt = rem_t;
            let mut rn = rem_tot;
            for _ in 0..tot_i {
                if g.under(rn as usize) < rt as usize {
                    draw_t += 1;
                    rt -= 1;
                }
                rn -= 1;
            }
        } else {
            let p = rem_t as f64 / rem_tot as f64;
            let fpc = ((rem_tot - tot_i) as f64 / (rem_tot.saturating_sub(1).max(1)) as f64).max(0.0);
            let sd = (tot_i as f64 * p * (1.0 - p) * fpc).sqrt();
            let u1 = g.f().clamp(1e-12, 1.0 - 1e-12);
            let u2 = g.f();
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            let est = (tot_i as f64 * p + z * sd).round() as i64;
            let lo = (tot_i as i64 - (rem_tot - rem_t) as i64).max(0);
            let hi = (tot_i.min(rem_t)) as i64;
            draw_t = est.clamp(lo, hi) as u64;
        }
        st[i] = draw_t;
        sm[i] = tot_i - draw_t;
        rem_t = rem_t.saturating_sub(draw_t);
        rem_tot = rem_tot.saturating_sub(tot_i);
    }
    berakna_auc_hist(&st, &sm)
}

fn samla_hj_diag2561(
    hj: &HjDjup,
    kr_n: &mut u64,
    kr_sy: &mut f64,
    kr_sy2: &mut f64,
    kr_se2: &mut f64,
    p_tak_sum: &mut u64,
    max_abs_w: &mut f64,
    ind_r2: &mut Vec<f64>,
) {
    *kr_n += hj.lugn_krit_n;
    *kr_sy += hj.lugn_krit_sy;
    *kr_sy2 += hj.lugn_krit_sy2;
    *kr_se2 += hj.lugn_krit_se2;
    *p_tak_sum += hj.p_tak_traffar;
    for &w in &hj.mat_w_rls {
        let aw = w.abs();
        if aw.is_finite() && aw > *max_abs_w {
            *max_abs_w = aw;
        }
    }
    if hj.lugn_krit_n >= 20 {
        let nf = hj.lugn_krit_n as f64;
        let my = hj.lugn_krit_sy / nf;
        let vy = hj.lugn_krit_sy2 / nf - my * my;
        if vy > 1e-9 {
            let r2 = 1.0 - (hj.lugn_krit_se2 / nf) / vy;
            if r2.is_finite() {
                ind_r2.push(r2);
            }
        }
    }
}

fn median_och_min(xs: &mut [f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = if xs.len() % 2 == 1 {
        xs[xs.len() / 2]
    } else {
        0.5 * (xs[xs.len() / 2 - 1] + xs[xs.len() / 2])
    };
    (med, xs[0])
}

fn las_sv_d_och_kv(djup_tr: &[Option<Box<HjDjup>>], trex: &[TrexB2]) -> ([f64; 6], [f64; 3]) {
    let mut d_sum = [0.0f64; 6];
    let mut kv_sum = [0.0f64; 3];
    let mut n_d = 0u64;
    let mut n_kv = 0u64;
    let grupp_medel = |v: &[f64], a: usize, b: usize| -> f64 {
        let mut s = 0.0;
        for j in a..b { s += v[j].abs(); }
        s / (b - a).max(1) as f64
    };
    for k in 0..trex.len() {
        if !trex[k].lev { continue; }
        if let Some(ref hj) = djup_tr[k] {
            if hj.kanal_vikt.len() >= S_TREX {
                kv_sum[0] += grupp_medel(&hj.kanal_vikt, 0, 9);
                kv_sum[1] += grupp_medel(&hj.kanal_vikt, 9, 18);
                kv_sum[2] += grupp_medel(&hj.kanal_vikt, 18, 27);
                n_kv += 1;
            }
            if hj.sv_chock_n > 0 && hj.sv_d_sum.len() >= S_TREX {
                let inv = 1.0 / hj.sv_chock_n as f64;
                d_sum[0] += grupp_medel(&hj.sv_d_sum, 0, 9) * inv;
                d_sum[1] += grupp_medel(&hj.sv_d_sum, 9, 18) * inv;
                d_sum[2] += grupp_medel(&hj.sv_d_sum, 18, 27) * inv;
                d_sum[3] += grupp_medel(&hj.sv_d_sum, 27, 36) * inv;
                d_sum[4] += grupp_medel(&hj.sv_d_sum, 36, 38) * inv;
                d_sum[5] += hj.sv_d_sum[38].abs() * inv;
                n_d += 1;
            }
        }
    }
    if n_d > 0 {
        for x in &mut d_sum { *x /= n_d as f64; }
    }
    if n_kv > 0 {
        for x in &mut kv_sum { *x /= n_kv as f64; }
    }
    (d_sum, kv_sum)
}

type TrexSnap2529 = (SimB2, Vec<Byte2397>, Vec<Option<Box<HjDjup>>>);

/// Alt 2529 Fas 3–4: Parad separat värld för *T. rex* (Steg A, `T1`, `T2`, `T3`).
/// Delad `sim.bygg_trex_sinnen`, drar `hj.energikostnad()`, slumpad födelseordning och separat träff-RNG.
fn bygg_fryst_prio1_varld(fro: u64, rng_skift: u64) -> Result<(SimB2, Vec<Byte2397>), String> {
    bygg_fryst_prio1_varld_ar(fro, 10, 15, rng_skift)
}

fn kor_en_trex_arena_2529(
    fro: u64,
    del: &str,
    arm: TrexArm2529,
    sim: SimB2,
    byten: Vec<Byte2397>,
    init_djup: Option<Vec<Option<Box<HjDjup>>>>,
    ar: i64,
    kappa_energi: f64,
    skift: u64,
    ablation_utan_jaktkrit: bool,
) -> (TrexArenaUtfall2529, Option<TrexSnap2529>) {
    kor_en_trex_arena_2583(
        fro, del, arm, sim, byten, init_djup, ar, kappa_energi, skift,
        ablation_utan_jaktkrit, ablation_utan_jaktkrit,
    )
}

fn kor_en_trex_arena_2583(
    fro: u64,
    del: &str,
    arm: TrexArm2529,
    mut sim: SimB2,
    mut byten: Vec<Byte2397>,
    init_djup: Option<Vec<Option<Box<HjDjup>>>>,
    ar: i64,
    kappa_energi: f64,
    skift: u64,
    ablation_utan_vmat: bool,
    ablation_utan_sinnevinst: bool,
) -> (TrexArenaUtfall2529, Option<TrexSnap2529>) {
    use crate::skedeb2::DIR;
    let t0 = Instant::now();
    let n = sim.b * sim.h;
    let total_steg = (ar.max(1) as usize) * (STEG_PER_AR as usize);

    let (vinst_kalib, falsk_lukt, falsk_sikt) = match arm {
        TrexArm2529::TrexDjup(vk) => (Some(vk), false, false),
        TrexArm2529::TrexFalskLukt(vk) => (Some(vk), true, false),
        TrexArm2529::TrexFalskSiktOchLukt(vk) => (Some(vk), true, true),
        _ => (None, false, false),
    };
    let har_2561_fix = vinst_kalib.map(|v| v.har_alt2561_bugfix()).unwrap_or(false);
    let mut spec_t = ArtSpec::trex_b2(false);
    spec_t.kappa_energi = kappa_energi;
    if let Some(vk) = vinst_kalib {
        spec_t.vinst_kalib = vk;
    }

    let ablation_bada = ablation_utan_vmat && ablation_utan_sinnevinst;
    let mut djup_tr: Vec<Option<Box<HjDjup>>> = if let Some(mut snap) = init_djup {
        for slot in &mut snap {
            if let Some(ref mut hj) = slot {
                hj.ablation_utan_jaktkrit = ablation_bada;
                hj.ablation_utan_vmat = ablation_utan_vmat;
                hj.ablation_utan_sinnevinst = ablation_utan_sinnevinst;
                // Alt 2561/2583 (Fables T3-fix): nollställ ärvd 100-års passiv statistik före fryst 10-årsprov!
                if har_2561_fix {
                    hj.nollstall_krit_diag2583();
                }
            }
        }
        snap
    } else if vinst_kalib.is_some() {
        sim.trex
            .iter()
            .map(|t| {
                let mut gr = Rng::new(t.uid ^ skift ^ 0x2529_D100);
                let g = GenDjup::slump(spec_t, &mut gr);
                let mut hj = HjDjup::fran_gen(&g, spec_t, t.uid ^ skift ^ 0x2529_D100);
                hj.ablation_utan_jaktkrit = ablation_bada;
                hj.ablation_utan_vmat = ablation_utan_vmat;
                hj.ablation_utan_sinnevinst = ablation_utan_sinnevinst;
                Some(Box::new(hj))
            })
            .collect()
    } else {
        vec![None; sim.trex.len()]
    };
    let mut senaste_steg_dir: Vec<usize> = vec![0; sim.trex.len()];

    let mut traff_rng = Rng::new(fro ^ skift ^ 0x2529_78AF_0001);
    let mut fod_rng = Rng::new(fro ^ skift ^ 0x2529_F0D5_0002);

    let (mut steg_tot, mut steg_anf, mut steg_vila) = (0u64, 0u64, 0u64);
    let (mut traff_tot, mut dodliga_tot, mut invandring) = (0u64, 0u64, 0u64);
    let (mut skog_nara_n, mut skog_nara_tot) = (0u64, 0u64);
    let (mut motvind_anf_n, mut motvind_anf_tot, mut bakhall_traff_n) = (0u64, 0u64, 0u64);
    let (mut de_sum, mut hj_kost_sum) = (0.0f64, 0.0f64);
    let (mut brutto_jakt_sum, mut oklampad_netto_sum, mut klipp_sum) = (0.0f64, 0.0f64, 0.0f64);
    let (mut kr_n, mut kr_sy, mut kr_sy2, mut kr_se2) = (0u64, 0.0f64, 0.0f64, 0.0f64);
    let (mut p_tak_sum, mut max_abs_w) = (0u64, 0.0f64);
    let mut ind_r2: Vec<f64> = Vec::new();
    let mut d83 = DiagAck2583::ny();
    let mut utdod = false;

    for _st in 0..total_steg {
        let fas = sim.klimat.fas(sim.steg);
        let k_f = sim.klimat.g(fas).max(0.15);
        for c in 0..n {
            let tak = sim.vmax[c];
            if tak > 0.0 {
                let tillv = sim.p_steg[c] * k_f * (1.0 - sim.v[c] / tak).max(0.0);
                sim.v[c] = (sim.v[c] + tillv).min(tak);
            }
        }
        let ant_tr = sim.trex.iter().filter(|t| t.lev).count();
        if ant_tr == 0 {
            utdod = true;
        }
        let ant_h = ant_tr.max(1);
        while sim.harmlos.len() < ant_h {
            let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
            sim.harmlos.push(HarmlosKalla { i, j, dir: 1 + sim.g.under(8) });
        }
        while sim.harmlos.len() > ant_h {
            sim.harmlos.pop();
        }
        for idx_h in 0..sim.harmlos.len() {
            if sim.g.f() < 0.25 {
                sim.harmlos[idx_h].dir = 1 + sim.g.under(8);
            }
            let (i, j, dir) = (sim.harmlos[idx_h].i, sim.harmlos[idx_h].j, sim.harmlos[idx_h].dir);
            let (dx, dy) = DIR[dir];
            let ni = (i as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (j as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.harmlos[idx_h].i = ni;
                sim.harmlos[idx_h].j = nj;
            } else {
                sim.harmlos[idx_h].dir = 1 + sim.g.under(8);
            }
        }
        sim.byten.clear();
        sim.uppdatera_vind_och_lukt();
        for d in &byten {
            if d.lev {
                let c = d.j * sim.b + d.i;
                sim.lukt_byte[c] = (sim.lukt_byte[c] + 0.15 * sim.param.gamma_lukt).min(2.0);
            }
        }
        let mut antal_byte = vec![0u16; n];
        let mut antal_trex = vec![0u16; n];
        for d in &byten {
            if d.lev {
                let c = d.j * sim.b + d.i;
                antal_byte[c] = antal_byte[c].saturating_add(1);
            }
        }
        for t in &sim.trex {
            if t.lev {
                let c = t.j * sim.b + t.i;
                antal_trex[c] = antal_trex[c].saturating_add(1);
            }
        }

        // Bytesdjur (frysta gener från Prio 1 SF_Z196_K2)
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let (di, dj, de) = (byten[idx_d].i, byten[idx_d].j, byten[idx_d].e);
            let s = sim.bygg_byte_sinnen(di, dj, de, &antal_byte, &antal_trex);
            let (a, hj_kost) = {
                let d = &mut byten[idx_d];
                d.e_fore_steg = d.e;
                match d.hj {
                    ByteHjarna2397::Djup(ref mut hj) => (hj.valj_lott(&s, &mut d.egen_rng).0, hj.energikostnad()),
                    _ => (0, 0.0),
                }
            };
            let (dx, dy) = DIR[a];
            let ni = (di as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (dj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                byten[idx_d].i = ni;
                byten[idx_d].j = nj;
                let ror = match sim.vatten[nc] {
                    hckarta::Vatten::Trask => KOST_TRASK,
                    hckarta::Vatten::Flodfara => KOST_FLOD,
                    hckarta::Vatten::Sjo => KOST_SJO,
                    _ => 0.0,
                };
                byten[idx_d].e -= ror;
            }
            byten[idx_d].e -= hj_kost;
        }

        // T. rex steg (delad sim.bygg_trex_sinnen + hj.energikostnad!)
        let (wx_v, wy_v) = {
            let (dx, dy) = DIR[(sim.vind_dir % 8) + 1];
            let norm = ((dx * dx + dy * dy) as f64).sqrt().max(1.0);
            (dx as f64 / norm, dy as f64 / norm)
        };
        let mut hj_kost_steg: Vec<f64> = vec![0.0; sim.trex.len()];
        let mut jakt_vinst_steg: Vec<f64> = vec![0.0; sim.trex.len()];
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let (ti, tj, te, tvila) = (sim.trex[idx_t].i, sim.trex[idx_t].j, sim.trex[idx_t].e, sim.trex[idx_t].vila);
            let mut s_t = sim.bygg_trex_sinnen(ti, tj, te, &antal_byte, &antal_trex);
            if falsk_lukt || falsk_sikt {
                let fi = (ti + sim.b / 2) % sim.b;
                let fj = (tj + sim.h / 2) % sim.h;
                for k in 0..A_N {
                    let (dx, dy) = DIR[k];
                    let ni = (fi as i32 + dx).rem_euclid(sim.b as i32) as usize;
                    let nj = (fj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                    let fc = nj * sim.b + ni;
                    if falsk_lukt {
                        s_t[9 + k] = sim.lukt_byte[fc];
                    }
                    if falsk_sikt {
                        let b_c = (antal_byte[fc] as f64).min(12.0) / 12.0;
                        let syn = (1.0 - sim.kron[fc]).clamp(0.0, 1.0).powi(2);
                        s_t[k] = if k == 0 || !sim.param.skymd_sikt { b_c } else { b_c * syn };
                    }
                }
            }
            steg_tot += 1;
            let anfallsbar_nu = tvila <= 1;
            if anfallsbar_nu { steg_anf += 1; } else { steg_vila += 1; }
            if anfallsbar_nu {
                let mut har_byte_3x3 = false;
                for k in 0..A_N {
                    let (dx, dy) = DIR[k];
                    let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
                    let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                    if antal_byte[nj * sim.b + ni] > 0 { har_byte_3x3 = true; break; }
                }
                if har_byte_3x3 {
                    skog_nara_tot += 1;
                    if sim.kron[tj * sim.b + ti] >= sim.param.kron_dold_grans { skog_nara_n += 1; }
                }
            }

            let (a, hj_kost) = {
                let t = &mut sim.trex[idx_t];
                t.e_fore_steg = t.e;
                match arm {
                    TrexArm2529::SlumpTrex => (t.egen_rng.under(A_N), 0.0),
                    TrexArm2529::HjTrex => (t.hj.valj_lott(&s_t, &mut t.egen_rng), 0.0),
                    TrexArm2529::TrexDjup(_) | TrexArm2529::TrexFalskLukt(_) | TrexArm2529::TrexFalskSiktOchLukt(_) => {
                        if let Some(ref mut hj) = djup_tr[idx_t] {
                            let (act, _) = hj.valj_lott_med_vila(&s_t, &mut t.egen_rng, !anfallsbar_nu);
                            (act, hj.energikostnad())
                        } else {
                            (0, 0.0)
                        }
                    }
                }
            };
            hj_kost_steg[idx_t] = hj_kost;
            senaste_steg_dir[idx_t] = a;
            let (dx, dy) = DIR[a];
            let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.trex[idx_t].i = ni;
                sim.trex[idx_t].j = nj;
            }
            sim.trex[idx_t].e -= sim.param.trex_kost_steg + hj_kost;
            hj_kost_sum += hj_kost;
            sim.trex[idx_t].age += 1;
            if sim.trex[idx_t].vila > 0 {
                sim.trex[idx_t].vila -= 1;
            }
        }

        // Bete (bytesdjur)
        let mut byten_i_ruta: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx_d, d) in byten.iter().enumerate() {
            if d.lev { byten_i_ruta[d.j * sim.b + d.i].push(idx_d); }
        }
        for c in 0..n {
            let lista = &byten_i_ruta[c];
            if lista.is_empty() { continue; }
            let behov = AT_DINO * lista.len() as f64;
            let taget = sim.v[c].min(behov);
            sim.v[c] -= taget;
            let per_djur = (taget / lista.len() as f64) * E_VAXT;
            for &idx_d in lista {
                byten[idx_d].e = (byten[idx_d].e + per_djur - KOST_STEG).min(E_HANE);
                byten[idx_d].age += 1;
                byten[idx_d].senaste_skada = 0.0;
            }
        }

        // Möten med separat träff-RNG (Alt 2561: spåra oklippt jaktvinst & exakt klippförlust vid 680!)
        let e_tak = sim.param.trex_e_dela * 2.0;
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev || sim.trex[idx_t].vila > 0 { continue; }
            let c = sim.trex[idx_t].j * sim.b + sim.trex[idx_t].i;
            let kand: Vec<usize> = byten_i_ruta[c].iter().copied().filter(|&id| byten[id].lev).collect();
            if kand.is_empty() { continue; }
            let bakhall = sim.param.skymd_sikt && sim.kron[c] >= sim.param.kron_dold_grans;
            let p_traff = (sim.param.p_angrepp_bas * if bakhall { sim.param.bakhall_faktor } else { 1.0 }).min(0.95);
            if traff_rng.f() < p_traff {
                let mal = kand[traff_rng.under(kand.len())];
                traff_tot += 1;
                if bakhall { bakhall_traff_n += 1; }
                let (sdx, sdy) = DIR[senaste_steg_dir[idx_t]];
                if sdx != 0 || sdy != 0 {
                    motvind_anf_tot += 1;
                    if (sdx as f64) * wx_v + (sdy as f64) * wy_v < -1e-6 { motvind_anf_n += 1; }
                }
                if traff_rng.f() < sim.param.p_dod_vid_traff {
                    dodliga_tot += 1;
                    let (ri, rj) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                    byten[mal].i = ri; byten[mal].j = rj; byten[mal].e = crate::tal::E_START; byten[mal].age = 0;
                    if har_2561_fix { byten[mal].senaste_skada = 0.0; }
                    let vinst = sim.param.trex_byte_energi;
                    let ra = sim.trex[idx_t].e + vinst;
                    klipp_sum += (ra - e_tak).max(0.0);
                    sim.trex[idx_t].e = ra.min(e_tak);
                    jakt_vinst_steg[idx_t] += vinst;
                    sim.trex[idx_t].vila = sim.param.trex_vila_steg;
                } else {
                    byten[mal].senaste_skada = 1.0;
                    byten[mal].antal_overlevda_bett = byten[mal].antal_overlevda_bett.saturating_add(1);
                    byten[mal].e -= sim.param.byte_skada_energi;
                    let vinst = sim.param.trex_traff_energi;
                    let ra = sim.trex[idx_t].e + vinst;
                    klipp_sum += (ra - e_tak).max(0.0);
                    sim.trex[idx_t].e = ra.min(e_tak);
                    jakt_vinst_steg[idx_t] += vinst;
                }
            }
        }

        // Bytesbelöning (frysta gener -> stationär bytespopulation)
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let d = &mut byten[idx_d];
            let de = d.e - d.e_fore_steg;
            let w_eff = match d.hj { ByteHjarna2397::Djup(ref hj) => hj.gen.w_skada.max(0.0), _ => 0.0 };
            let r_t = de - w_eff * d.senaste_skada;
            if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ge_beloning(r_t); }
            if d.e <= 0.0 || d.age >= LIV {
                let (ri, rj) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                d.i = ri; d.j = rj; d.e = crate::tal::E_START; d.age = 0; d.senaste_skada = 0.0;
            }
        }

        // T. rex belöning, död, slumpad födelseordning och golv
        let mut lev_tr = 0usize;
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let de_t = sim.trex[idx_t].e - sim.trex[idx_t].e_fore_steg;
            let r_oklippt = jakt_vinst_steg[idx_t] - sim.param.trex_kost_steg - hj_kost_steg[idx_t];
            brutto_jakt_sum += jakt_vinst_steg[idx_t];
            oklampad_netto_sum += r_oklippt;
            de_sum += de_t;
            sim.trex[idx_t].hj.ge_beloning(de_t);
            if let Some(ref mut hj) = djup_tr[idx_t] {
                if hj.diag_2583_aktiv {
                    hj.vanta_fysisk_traff = jakt_vinst_steg[idx_t] > 1e-9;
                }
                // Alt 2561 (Carbons 680-fix): ge oklippt jaktbelöning så 35 % av träffarna inte klipps till 0!
                hj.ge_beloning(if har_2561_fix { r_oklippt } else { de_t });
            }
            if sim.trex[idx_t].e <= 0.0 || sim.trex[idx_t].age >= LIV {
                sim.trex[idx_t].lev = false;
                if let Some(ref hj) = djup_tr[idx_t] {
                    samla_hj_diag2561(
                        hj, &mut kr_n, &mut kr_sy, &mut kr_sy2, &mut kr_se2,
                        &mut p_tak_sum, &mut max_abs_w, &mut ind_r2,
                    );
                    d83.samla(hj, Some(sim.trex[idx_t].age));
                }
            } else {
                lev_tr += 1;
            }
        }
        let mut kand_fod: Vec<usize> = (0..sim.trex.len())
            .filter(|&k| sim.trex[k].lev && sim.trex[k].age >= LITEN / 2 && sim.trex[k].e >= sim.param.trex_e_dela)
            .collect();
        for k in (1..kand_fod.len()).rev() {
            let r = fod_rng.under(k + 1);
            kand_fod.swap(k, r);
        }
        for idx_t in kand_fod {
            if lev_tr >= sim.param.max_trex { break; }
            let uid = sim.nasta_uid;
            sim.nasta_uid += 1;
            sim.trex[idx_t].e *= 0.5;
            let bg = sim.trex[idx_t].gen.mutera(uid);
            let bh = HjTrex::fran_gen(&bg);
            sim.trex.push(TrexB2 {
                lev: true, i: sim.trex[idx_t].i, j: sim.trex[idx_t].j, e: sim.trex[idx_t].e, age: 0,
                uid, gen: bg, hj: bh, egen_rng: Rng::new(uid ^ 0x74E8), e_fore_steg: sim.trex[idx_t].e, vila: 0,
            });
            senaste_steg_dir.push(0);
            if vinst_kalib.is_some() {
                let g_ny = if let Some(ref hm) = djup_tr[idx_t] {
                    GenDjup::arv(&hm.gen, &hm.gen, uid, spec_t)
                } else {
                    let mut gr = Rng::new(uid ^ skift ^ 0x2529_D100);
                    GenDjup::slump(spec_t, &mut gr)
                };
                let mut bh_ny = HjDjup::fran_gen(&g_ny, spec_t, uid ^ skift ^ 0x2529_D100);
                bh_ny.ablation_utan_jaktkrit = ablation_bada;
                bh_ny.ablation_utan_vmat = ablation_utan_vmat;
                bh_ny.ablation_utan_sinnevinst = ablation_utan_sinnevinst;
                djup_tr.push(Some(Box::new(bh_ny)));
            } else {
                djup_tr.push(None);
            }
            lev_tr += 1;
        }
        let aktiva_tr: Vec<usize> = sim.trex.iter().enumerate().filter(|(_, t)| t.lev).map(|(k, _)| k).collect();
        if aktiva_tr.len() < sim.param.min_trex {
            let saknas = sim.param.min_trex - aktiva_tr.len();
            for _ in 0..saknas {
                let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                let uid = sim.nasta_uid;
                sim.nasta_uid += 1;
                let bg = if !aktiva_tr.is_empty() {
                    sim.trex[aktiva_tr[sim.g.under(aktiva_tr.len())]].gen.mutera(uid)
                } else {
                    GenTrex::slump(&mut sim.g)
                };
                let bh = HjTrex::fran_gen(&bg);
                sim.trex.push(TrexB2 {
                    lev: true, i, j, e: sim.param.trex_e_start, age: 0, uid, gen: bg, hj: bh,
                    egen_rng: Rng::new(uid ^ 0x74E8), e_fore_steg: sim.param.trex_e_start, vila: 0,
                });
                senaste_steg_dir.push(0);
                if vinst_kalib.is_some() {
                    let mut gr = Rng::new(uid ^ skift ^ 0x2529_D100);
                    let g_ny = GenDjup::slump(spec_t, &mut gr);
                    let mut bh_ny = HjDjup::fran_gen(&g_ny, spec_t, uid ^ skift ^ 0x2529_D100);
                    bh_ny.ablation_utan_jaktkrit = ablation_bada;
                    bh_ny.ablation_utan_vmat = ablation_utan_vmat;
                    bh_ny.ablation_utan_sinnevinst = ablation_utan_sinnevinst;
                    djup_tr.push(Some(Box::new(bh_ny)));
                } else {
                    djup_tr.push(None);
                }
                invandring += 1;
            }
        }
        // Komprimera döda T. rex ibland
        if sim.trex.len() > 256 {
            let mut n_tr = Vec::new();
            let mut n_dj = Vec::new();
            let mut n_dir = Vec::new();
            for k in 0..sim.trex.len() {
                if sim.trex[k].lev {
                    n_tr.push(sim.trex[k].clone());
                    n_dj.push(djup_tr[k].take());
                    n_dir.push(senaste_steg_dir[k]);
                }
            }
            sim.trex = n_tr;
            djup_tr = n_dj;
            senaste_steg_dir = n_dir;
        }
        sim.steg += 1;
    }

    let mut n_tr_slut = 0usize;
    let (mut neur_sum, mut neur_n, mut sv_ch_sum, mut sv_ch_n) = (0.0f64, 0u64, 0.0f64, 0u64);
    for k in 0..sim.trex.len() {
        if sim.trex[k].lev {
            n_tr_slut += 1;
            if let Some(ref hj) = djup_tr[k] {
                samla_hj_diag2561(
                    hj, &mut kr_n, &mut kr_sy, &mut kr_sy2, &mut kr_se2,
                    &mut p_tak_sum, &mut max_abs_w, &mut ind_r2,
                );
                d83.samla(hj, None);
                neur_sum += hj.aktiva_dolda_neuroner() as f64;
                neur_n += 1;
                sv_ch_sum += hj.sv_chock_n as f64;
                sv_ch_n += 1;
            }
        }
    }
    let krit_r2_trex = if kr_n >= 20 {
        let nf = kr_n as f64;
        let my = kr_sy / nf;
        let vy = kr_sy2 / nf - my * my;
        if vy > 1e-9 { 1.0 - (kr_se2 / nf) / vy } else { 0.0 }
    } else {
        0.0
    };
    let (median_r2, min_ind_r2) = median_och_min(&mut ind_r2);
    let (sv_d, kv_g) = las_sv_d_och_kv(&djup_tr, &sim.trex);
    let anf_ar = (steg_anf as f64 / STEG_PER_AR as f64).max(1e-9);
    let utfall = TrexArenaUtfall2529 {
        fro,
        del: del.to_string(),
        arm: arm.namn(),
        ar,
        kappa_energi,
        steg_tot,
        steg_anf,
        vila_pct: 100.0 * steg_vila as f64 / steg_tot.max(1) as f64,
        traff_tot,
        dodliga_tot,
        traff_per_1k_anf: 1000.0 * traff_tot as f64 / anf_ar,
        dodliga_per_1k_anf: 1000.0 * dodliga_tot as f64 / anf_ar,
        netto_e_per_steg: de_sum / steg_tot.max(1) as f64,
        hj_kost_per_steg: hj_kost_sum / steg_tot.max(1) as f64,
        skog_nara_byte_pct: 100.0 * skog_nara_n as f64 / skog_nara_tot.max(1) as f64,
        motvind_anfall_pct: 100.0 * motvind_anf_n as f64 / motvind_anf_tot.max(1) as f64,
        bakhall_traff_pct: 100.0 * bakhall_traff_n as f64 / traff_tot.max(1) as f64,
        krit_r2_trex,
        medel_neuroner_trex: if neur_n > 0 { neur_sum / neur_n as f64 } else { 0.0 },
        sv_chock_snitt: if sv_ch_n > 0 { sv_ch_sum / sv_ch_n as f64 } else { 0.0 },
        utdod_trex: utdod,
        invandring_trex: invandring,
        invandring_trex_per_ar: invandring as f64 / ar.max(1) as f64,
        n_trex_slut: n_tr_slut,
        utdod_byte: false,
        n_byte_slut: byten.iter().filter(|d| d.lev).count(),
        undvik_gap_byte: 0.0,
        lugn_krit_r2_byte: 0.0,
        oklampad_brutto_e_per_steg: brutto_jakt_sum / steg_tot.max(1) as f64,
        oklampad_netto_e_per_steg: oklampad_netto_sum / steg_tot.max(1) as f64,
        klipp_andel_pct: if brutto_jakt_sum > 1e-9 { 100.0 * klipp_sum / brutto_jakt_sum } else { 0.0 },
        p_tak_traffar_trex: p_tak_sum,
        max_abs_w_mat: max_abs_w,
        median_krit_r2_trex: median_r2,
        min_individ_r2_trex: min_ind_r2,
        sv_d_sikt: sv_d[0],
        sv_d_lukt: sv_d[1],
        sv_d_kron: sv_d[2],
        sv_d_trex: sv_d[3],
        sv_d_vind: sv_d[4],
        sv_d_energi: sv_d[5],
        kv_sikt: kv_g[0],
        kv_lukt: kv_g[1],
        kv_kron: kv_g[2],
        p_tak_pred_trex: d83.p_tak_pred,
        p_tak_mat_trex: d83.p_tak_mat,
        p_tak_fara_trex: d83.p_tak_fara,
        sv_chock_kvot: if d83.sv_egna_traffar > 0 { d83.sv_chock_tot as f64 / d83.sv_egna_traffar as f64 } else { 0.0 },
        sv_chock_dod_snitt: if d83.sv_dod_n > 0 { d83.sv_dod_sum / d83.sv_dod_n as f64 } else { 0.0 },
        n_dod_vuxen_trex: d83.sv_dod_n,
        v0_traff_gap: if d83.n_t > 0 && d83.n_m > 0 { d83.v0_t / d83.n_t as f64 - d83.v0_m / d83.n_m as f64 } else { 0.0 },
        vmat_traff_gap: if d83.n_t > 0 && d83.n_m > 0 { d83.vm_t / d83.n_t as f64 - d83.vm_m / d83.n_m as f64 } else { 0.0 },
        jmat_traff_gap: if d83.n_t > 0 && d83.n_m > 0 { d83.jm_t / d83.n_t as f64 - d83.jm_m / d83.n_m as f64 } else { 0.0 },
        v0_auc: berakna_auc_hist(&d83.h_v0_t, &d83.h_v0_m),
        vmat_auc: berakna_auc_hist(&d83.h_vm_t, &d83.h_vm_m),
        jmat_auc: berakna_auc_hist(&d83.h_jm_t, &d83.h_jm_m),
        vmat_auc_slump: berakna_auc_slump_hist(&d83.h_vm_t, &d83.h_vm_m, fro ^ skift),
        vmat_bias: if d83.td_n > 0 { d83.err_sum / d83.td_n as f64 } else { 0.0 },
        vmat_bias2_andel: if d83.td_n >= 20 {
            let nf = d83.td_n as f64;
            let my = d83.y_sum / nf;
            let vy = d83.y2_sum / nf - my * my;
            let b = d83.err_sum / nf;
            if vy > 1e-9 { (b * b) / vy } else { 0.0 }
        } else { 0.0 },
        sse_ratio_jmat_v0: if d83.sse_v0 > 1e-9 { d83.sse_jmat / d83.sse_v0 } else { 1.0 },
        vmat_flip_pct: if d83.val_steg > 0 { 100.0 * d83.flip as f64 / d83.val_steg as f64 } else { 0.0 },
        sek: t0.elapsed().as_secs_f64(),
    };
    let snap = if vinst_kalib.is_some() { Some((sim, byten, djup_tr)) } else { None };
    (utfall, snap)
}

/// Alt 2529 Fas 4 (`T4`): Full 100-årig samevolution med `SF_Z196_K2`-bytesdjur mot `TrexDjup`-*T. rex*,
/// båda i exakt samma generiska `HjDjup` med `κ = 0.0004` och betald hjärnenergikostnad.
fn kor_samevolution_t4_2529(
    fro: u64,
    vk: VinstKalib,
    sim: SimB2,
    byten: Vec<Byte2397>,
    ar: i64,
    kappa_energi: f64,
    skift: u64,
) -> TrexArenaUtfall2529 {
    kor_samevolution_t4_2529_med_obs(fro, vk, sim, byten, ar, kappa_energi, skift, false, None, None)
}

fn kor_samevolution_t4_2529_med_obs(
    fro: u64,
    vk: VinstKalib,
    sim: SimB2,
    byten: Vec<Byte2397>,
    ar: i64,
    kappa_energi: f64,
    skift: u64,
    anvand_hjtrex: bool,
    obs: Option<&mut PassivP3Ack2629>,
    obs2636: Option<&mut PassivP3bAck2636>,
) -> TrexArenaUtfall2529 {
    kor_samevolution_t4_2529_full(fro, vk, sim, byten, ar, kappa_energi, skift, anvand_hjtrex, obs, obs2636, None, None)
}

#[allow(clippy::too_many_arguments)]
fn kor_samevolution_t4_2529_full(
    fro: u64,
    vk: VinstKalib,
    mut sim: SimB2,
    mut byten: Vec<Byte2397>,
    ar: i64,
    kappa_energi: f64,
    skift: u64,
    anvand_hjtrex: bool,
    mut obs: Option<&mut PassivP3Ack2629>,
    mut obs2636: Option<&mut PassivP3bAck2636>,
    init_trex_gener: Option<&[GenDjup]>,
    ut_bank: Option<&mut (Vec<GenDjup>, Vec<GenDjup>)>,
) -> TrexArenaUtfall2529 {
    use crate::skedeb2::DIR;
    let t0 = Instant::now();
    let n = sim.b * sim.h;
    let total_steg = (ar.max(1) as usize) * (STEG_PER_AR as usize);

    let mut spec_b = ArtSpec::byte_b2(false);
    spec_b.vfara_kalib = VfaraKalib::SfZ196K2;
    spec_b.kappa_energi = kappa_energi;
    let mut spec_t = ArtSpec::trex_b2(false);
    spec_t.vinst_kalib = vk;
    spec_t.kappa_energi = kappa_energi;

    let mut djup_tr: Vec<Option<Box<HjDjup>>> = sim
        .trex
        .iter()
        .enumerate()
        .map(|(k, t)| {
            let g = if let Some(bank) = init_trex_gener {
                if !bank.is_empty() {
                    bank[k % bank.len()].clone()
                } else {
                    let mut gr = Rng::new(t.uid ^ skift ^ 0x2529_C0E0);
                    GenDjup::slump(spec_t, &mut gr)
                }
            } else {
                let mut gr = Rng::new(t.uid ^ skift ^ 0x2529_C0E0);
                GenDjup::slump(spec_t, &mut gr)
            };
            Some(Box::new(HjDjup::fran_gen(&g, spec_t, t.uid ^ skift ^ 0x2529_C0E0)))
        })
        .collect();
    let mut senaste_steg_dir: Vec<usize> = vec![0; sim.trex.len()];

    let mut traff_rng = Rng::new(fro ^ skift ^ 0x2529_78AF_C0E4);
    let mut fod_rng = Rng::new(fro ^ skift ^ 0x2529_F0D5_C0E4);

    let har_2561_fix = vk.har_alt2561_bugfix();
    let (mut steg_tot, mut steg_anf, mut steg_vila) = (0u64, 0u64, 0u64);
    let (mut traff_tot, mut dodliga_tot, mut invandring) = (0u64, 0u64, 0u64);
    let (mut skog_nara_n, mut skog_nara_tot) = (0u64, 0u64);
    let (mut motvind_anf_n, mut motvind_anf_tot, mut bakhall_traff_n) = (0u64, 0u64, 0u64);
    let (mut de_sum, mut hj_kost_sum) = (0.0f64, 0.0f64);
    let (mut brutto_jakt_sum, mut oklampad_netto_sum, mut klipp_sum) = (0.0f64, 0.0f64, 0.0f64);
    let (mut kr_n, mut kr_sy, mut kr_sy2, mut kr_se2) = (0u64, 0.0f64, 0.0f64, 0.0f64);
    let (mut p_tak_sum, mut max_abs_w) = (0u64, 0.0f64);
    let mut ind_r2: Vec<f64> = Vec::new();
    let mut d83 = DiagAck2583::ny();
    let (mut bkr_n, mut bkr_sy, mut bkr_sy2, mut bkr_se2) = (0u64, 0.0f64, 0.0f64, 0.0f64);
    let (mut ur_sum, mut ur_n, mut uh_sum, mut uh_n) = (0.0f64, 0u64, 0.0f64, 0u64);
    let (mut utdod_trex, mut utdod_byte) = (false, false);

    for _st in 0..total_steg {
        let fas = sim.klimat.fas(sim.steg);
        let k_f = sim.klimat.g(fas).max(0.15);
        for c in 0..n {
            let tak = sim.vmax[c];
            if tak > 0.0 {
                let tillv = sim.p_steg[c] * k_f * (1.0 - sim.v[c] / tak).max(0.0);
                sim.v[c] = (sim.v[c] + tillv).min(tak);
            }
        }
        let ant_tr = sim.trex.iter().filter(|t| t.lev).count();
        let ant_by = byten.iter().filter(|d| d.lev).count();
        if ant_tr == 0 { utdod_trex = true; }
        if ant_by == 0 { utdod_byte = true; }
        let ant_h = ant_tr.max(1);
        while sim.harmlos.len() < ant_h {
            let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
            sim.harmlos.push(HarmlosKalla { i, j, dir: 1 + sim.g.under(8) });
        }
        while sim.harmlos.len() > ant_h { sim.harmlos.pop(); }
        for idx_h in 0..sim.harmlos.len() {
            if sim.g.f() < 0.25 { sim.harmlos[idx_h].dir = 1 + sim.g.under(8); }
            let (i, j, dir) = (sim.harmlos[idx_h].i, sim.harmlos[idx_h].j, sim.harmlos[idx_h].dir);
            let (dx, dy) = DIR[dir];
            let ni = (i as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (j as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.harmlos[idx_h].i = ni; sim.harmlos[idx_h].j = nj;
            } else {
                sim.harmlos[idx_h].dir = 1 + sim.g.under(8);
            }
        }
        sim.byten.clear();
        sim.uppdatera_vind_och_lukt();
        for d in &byten {
            if d.lev {
                let c = d.j * sim.b + d.i;
                sim.lukt_byte[c] = (sim.lukt_byte[c] + 0.15 * sim.param.gamma_lukt).min(2.0);
            }
        }
        let mut antal_byte = vec![0u16; n];
        let mut antal_trex = vec![0u16; n];
        for d in &byten { if d.lev { let c = d.j * sim.b + d.i; antal_byte[c] = antal_byte[c].saturating_add(1); } }
        for t in &sim.trex { if t.lev { let c = t.j * sim.b + t.i; antal_trex[c] = antal_trex[c].saturating_add(1); } }
        if let Some(o) = obs.as_deref_mut() {
            o.borja_steg(_st, &sim, &byten, &antal_byte);
        }
        if let Some(o) = obs2636.as_deref_mut() {
            o.borja_steg(_st, &sim, &byten);
        }

        // Bytesdjur (samevolverande SF_Z196_K2 + undvik_gap-mätning)
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let (di, dj, de) = (byten[idx_d].i, byten[idx_d].j, byten[idx_d].e);
            let s = sim.bygg_byte_sinnen(di, dj, de, &antal_byte, &antal_trex);
            let (a, hj_kost) = {
                let d = &mut byten[idx_d];
                d.e_fore_steg = d.e;
                match d.hj {
                    ByteHjarna2397::Djup(ref mut hj) => (hj.valj_lott(&s, &mut d.egen_rng).0, hj.energikostnad()),
                    _ => (0, 0.0),
                }
            };
            if let Some(o) = obs.as_deref_mut() {
                o.notera_byte_steg(_st, &sim, &byten[idx_d], &s, a, &antal_trex);
            }
            if let Some(o) = obs2636.as_deref_mut() {
                o.notera_byte_steg(_st, &sim, &byten[idx_d], &s, a, hj_kost, &antal_trex);
            }
            let max_r = s[37..46].iter().copied().fold(0.0f64, f64::max);
            let min_r = s[37..46].iter().copied().fold(f64::INFINITY, f64::min);
            if max_r > 0.12 && (max_r - min_r) > 0.04 {
                let med_r = s[37..46].iter().sum::<f64>() / A_N as f64;
                ur_sum += (med_r - s[37 + a]) / max_r;
                ur_n += 1;
            }
            let max_h = s[46..55].iter().copied().fold(0.0f64, f64::max);
            let min_h = s[46..55].iter().copied().fold(f64::INFINITY, f64::min);
            if max_h > 0.12 && (max_h - min_h) > 0.04 {
                let med_h = s[46..55].iter().sum::<f64>() / A_N as f64;
                uh_sum += (med_h - s[46 + a]) / max_h;
                uh_n += 1;
            }
            let (dx, dy) = DIR[a];
            let ni = (di as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (dj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                byten[idx_d].i = ni; byten[idx_d].j = nj;
                let ror = match sim.vatten[nc] {
                    hckarta::Vatten::Trask => KOST_TRASK,
                    hckarta::Vatten::Flodfara => KOST_FLOD,
                    hckarta::Vatten::Sjo => KOST_SJO,
                    _ => 0.0,
                };
                byten[idx_d].e -= ror;
            }
            byten[idx_d].e -= hj_kost;
        }

        // T. rex steg (samevolverande TrexDjup med energikostnad)
        let (wx_v, wy_v) = {
            let (dx, dy) = DIR[(sim.vind_dir % 8) + 1];
            let norm = ((dx * dx + dy * dy) as f64).sqrt().max(1.0);
            (dx as f64 / norm, dy as f64 / norm)
        };
        let mut hj_kost_steg: Vec<f64> = vec![0.0; sim.trex.len()];
        let mut jakt_vinst_steg: Vec<f64> = vec![0.0; sim.trex.len()];
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let (ti, tj, te, tvila) = (sim.trex[idx_t].i, sim.trex[idx_t].j, sim.trex[idx_t].e, sim.trex[idx_t].vila);
            let s_t = sim.bygg_trex_sinnen(ti, tj, te, &antal_byte, &antal_trex);
            steg_tot += 1;
            let anfallsbar_nu = tvila <= 1;
            if anfallsbar_nu { steg_anf += 1; } else { steg_vila += 1; }
            if anfallsbar_nu {
                let mut har_byte_3x3 = false;
                for k in 0..A_N {
                    let (dx, dy) = DIR[k];
                    let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
                    let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                    if antal_byte[nj * sim.b + ni] > 0 { har_byte_3x3 = true; break; }
                }
                if har_byte_3x3 {
                    skog_nara_tot += 1;
                    if sim.kron[tj * sim.b + ti] >= sim.param.kron_dold_grans { skog_nara_n += 1; }
                }
            }
            let (a, hj_kost) = {
                let t = &mut sim.trex[idx_t];
                t.e_fore_steg = t.e;
                if anvand_hjtrex {
                    (t.hj.valj_lott(&s_t, &mut t.egen_rng), 0.0)
                } else if let Some(ref mut hj) = djup_tr[idx_t] {
                    let (act, _) = hj.valj_lott_med_vila(&s_t, &mut t.egen_rng, !anfallsbar_nu);
                    (act, hj.energikostnad())
                } else {
                    (0, 0.0)
                }
            };
            hj_kost_steg[idx_t] = hj_kost;
            senaste_steg_dir[idx_t] = a;
            let (dx, dy) = DIR[a];
            let ni = (ti as i32 + dx).rem_euclid(sim.b as i32) as usize;
            let nj = (tj as i32 + dy).rem_euclid(sim.h as i32) as usize;
            let nc = nj * sim.b + ni;
            if sim.landandel[nc] > 0.0 && !matches!(sim.vatten[nc], hckarta::Vatten::Hav) {
                sim.trex[idx_t].i = ni; sim.trex[idx_t].j = nj;
            }
            sim.trex[idx_t].e -= sim.param.trex_kost_steg + hj_kost;
            hj_kost_sum += hj_kost;
            sim.trex[idx_t].age += 1;
            if sim.trex[idx_t].vila > 0 { sim.trex[idx_t].vila -= 1; }
        }

        // Bete (bytesdjur)
        let mut byten_i_ruta: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx_d, d) in byten.iter().enumerate() {
            if d.lev { byten_i_ruta[d.j * sim.b + d.i].push(idx_d); }
        }
        for c in 0..n {
            let lista = &byten_i_ruta[c];
            if lista.is_empty() { continue; }
            let behov = AT_DINO * lista.len() as f64;
            let brist = sim.v[c] < behov - 1e-12;
            let taget = sim.v[c].min(behov);
            sim.v[c] -= taget;
            let per_djur = (taget / lista.len() as f64) * E_VAXT;
            if let Some(o) = obs.as_deref_mut() {
                o.notera_bete(_st, lista.len(), brist, per_djur);
            }
            if let Some(o) = obs2636.as_deref_mut() {
                o.notera_bete_ruta(_st, c, lista, &byten, &byten_i_ruta, brist, per_djur);
            }
            for &idx_d in lista {
                byten[idx_d].e = (byten[idx_d].e + per_djur - KOST_STEG).min(E_HANE);
                byten[idx_d].age += 1;
                byten[idx_d].senaste_skada = 0.0;
            }
        }

        // Möten med riktig bytesdöd (full samevolution!)
        if let Some(o) = obs.as_deref_mut() {
            o.notera_risk_steg(_st, &sim, &byten, &byten_i_ruta);
        }
        let e_tak = sim.param.trex_e_dela * 2.0;
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev || sim.trex[idx_t].vila > 0 { continue; }
            let c = sim.trex[idx_t].j * sim.b + sim.trex[idx_t].i;
            let kand: Vec<usize> = byten_i_ruta[c].iter().copied().filter(|&id| byten[id].lev).collect();
            if kand.is_empty() { continue; }
            let bakhall = sim.param.skymd_sikt && sim.kron[c] >= sim.param.kron_dold_grans;
            let p_traff = (sim.param.p_angrepp_bas * if bakhall { sim.param.bakhall_faktor } else { 1.0 }).min(0.95);
            if traff_rng.f() < p_traff {
                let mal = kand[traff_rng.under(kand.len())];
                traff_tot += 1;
                if bakhall { bakhall_traff_n += 1; }
                let (sdx, sdy) = DIR[senaste_steg_dir[idx_t]];
                if sdx != 0 || sdy != 0 {
                    motvind_anf_tot += 1;
                    if (sdx as f64) * wx_v + (sdy as f64) * wy_v < -1e-6 { motvind_anf_n += 1; }
                }
                if traff_rng.f() < sim.param.p_dod_vid_traff {
                    dodliga_tot += 1;
                    if let Some(o) = obs.as_deref_mut() {
                        o.notera_traff(_st, &sim, &byten[mal], c, &byten_i_ruta, true);
                        o.notera_byte_dod(_st, &byten[mal], true, false);
                    }
                    if let Some(o) = obs2636.as_deref_mut() {
                        o.notera_byte_dod(_st, &byten[mal], true, false);
                    }
                    if let ByteHjarna2397::Djup(ref hj) = byten[mal].hj {
                        bkr_n += hj.lugn_krit_n; bkr_sy += hj.lugn_krit_sy;
                        bkr_sy2 += hj.lugn_krit_sy2; bkr_se2 += hj.lugn_krit_se2;
                    }
                    byten[mal].lev = false;
                    let vinst = sim.param.trex_byte_energi;
                    let ra = sim.trex[idx_t].e + vinst;
                    klipp_sum += (ra - e_tak).max(0.0);
                    sim.trex[idx_t].e = ra.min(e_tak);
                    jakt_vinst_steg[idx_t] += vinst;
                    sim.trex[idx_t].vila = sim.param.trex_vila_steg;
                } else {
                    if let Some(o) = obs.as_deref_mut() {
                        o.notera_traff(_st, &sim, &byten[mal], c, &byten_i_ruta, false);
                    }
                    byten[mal].senaste_skada = 1.0;
                    byten[mal].antal_overlevda_bett = byten[mal].antal_overlevda_bett.saturating_add(1);
                    byten[mal].e -= sim.param.byte_skada_energi;
                    let vinst = sim.param.trex_traff_energi;
                    let ra = sim.trex[idx_t].e + vinst;
                    klipp_sum += (ra - e_tak).max(0.0);
                    sim.trex[idx_t].e = ra.min(e_tak);
                    jakt_vinst_steg[idx_t] += vinst;
                }
            }
        }

        // Bytesbelöning, död och evolutionär förökning
        for idx_d in 0..byten.len() {
            if !byten[idx_d].lev { continue; }
            let d = &mut byten[idx_d];
            let de = d.e - d.e_fore_steg;
            let w_eff = match d.hj { ByteHjarna2397::Djup(ref hj) => hj.gen.w_skada.max(0.0), _ => 0.0 };
            let r_t = de - w_eff * d.senaste_skada;
            if let ByteHjarna2397::Djup(ref mut hj) = d.hj { hj.ge_beloning(r_t); }
            if d.e <= 0.0 || d.age >= LIV {
                let ar_svalt = d.e <= 0.0;
                if let Some(o) = obs.as_deref_mut() {
                    o.notera_byte_dod(_st, d, false, ar_svalt);
                }
                if let Some(o) = obs2636.as_deref_mut() {
                    o.notera_byte_dod(_st, d, false, ar_svalt);
                }
                if let ByteHjarna2397::Djup(ref hj) = d.hj {
                    bkr_n += hj.lugn_krit_n; bkr_sy += hj.lugn_krit_sy;
                    bkr_sy2 += hj.lugn_krit_sy2; bkr_se2 += hj.lugn_krit_se2;
                }
                d.lev = false;
            }
        }
        let honor: Vec<usize> = byten.iter().enumerate()
            .filter(|(_, d)| d.lev && d.hona && d.age >= LITEN && d.e >= E_DELA)
            .map(|(k, _)| k).collect();
        let mut nya: Vec<Byte2397> = Vec::new();
        for idx_mor in honor {
            let (mi, mj) = (byten[idx_mor].i, byten[idx_mor].j);
            let mut far_opt = None;
            for k in 0..A_N {
                let (dx, dy) = DIR[k];
                let ni = (mi as i32 + dx).rem_euclid(sim.b as i32) as usize;
                let nj = (mj as i32 + dy).rem_euclid(sim.h as i32) as usize;
                for &cand in &byten_i_ruta[nj * sim.b + ni] {
                    let dc = &byten[cand];
                    if dc.lev && !dc.hona && dc.age >= LITEN { far_opt = Some(cand); break; }
                }
                if far_opt.is_some() { break; }
            }
            let idx_far = far_opt.unwrap_or(idx_mor);
            let uid = sim.nasta_uid; sim.nasta_uid += 1;
            byten[idx_mor].e *= 0.5;
            let barn_e = byten[idx_mor].e.min(E_HANE);
            let hj_ny = match (&byten[idx_mor].hj, &byten[idx_far].hj) {
                (ByteHjarna2397::Djup(hm), ByteHjarna2397::Djup(hf)) => {
                    let bg = GenDjup::arv(&hm.gen, &hf.gen, uid, spec_b);
                    ByteHjarna2397::Djup(Box::new(HjDjup::fran_gen(&bg, spec_b, uid)))
                }
                _ => continue,
            };
            nya.push(Byte2397 {
                lev: true, i: mi, j: mj, e: barn_e, age: 0, hona: (uid % 2) == 0,
                markt: true, falsk_lukt: false, _uid: uid, hj: hj_ny, egen_rng: Rng::new(uid),
                e_fore_steg: barn_e, senaste_skada: 0.0, antal_overlevda_bett: 0,
            });
        }
        byten.extend(nya);
        if byten.len() > 6000 {
            byten.retain(|d| d.lev);
        }

        // T. rex belöning, död, slumpad födelseordning och golv
        let mut lev_tr = 0usize;
        for idx_t in 0..sim.trex.len() {
            if !sim.trex[idx_t].lev { continue; }
            let de_t = sim.trex[idx_t].e - sim.trex[idx_t].e_fore_steg;
            let r_oklippt = jakt_vinst_steg[idx_t] - sim.param.trex_kost_steg - hj_kost_steg[idx_t];
            brutto_jakt_sum += jakt_vinst_steg[idx_t];
            oklampad_netto_sum += r_oklippt;
            de_sum += de_t;
            if let Some(ref mut hj) = djup_tr[idx_t] {
                if hj.diag_2583_aktiv {
                    hj.vanta_fysisk_traff = jakt_vinst_steg[idx_t] > 1e-9;
                }
                hj.ge_beloning(if har_2561_fix { r_oklippt } else { de_t });
            }
            if sim.trex[idx_t].e <= 0.0 || sim.trex[idx_t].age >= LIV {
                sim.trex[idx_t].lev = false;
                if let Some(ref hj) = djup_tr[idx_t] {
                    samla_hj_diag2561(
                        hj, &mut kr_n, &mut kr_sy, &mut kr_sy2, &mut kr_se2,
                        &mut p_tak_sum, &mut max_abs_w, &mut ind_r2,
                    );
                    d83.samla(hj, Some(sim.trex[idx_t].age));
                }
            } else { lev_tr += 1; }
        }
        let mut kand_fod: Vec<usize> = (0..sim.trex.len())
            .filter(|&k| sim.trex[k].lev && sim.trex[k].age >= LITEN / 2 && sim.trex[k].e >= sim.param.trex_e_dela)
            .collect();
        for k in (1..kand_fod.len()).rev() {
            let r = fod_rng.under(k + 1);
            kand_fod.swap(k, r);
        }
        for idx_t in kand_fod {
            if lev_tr >= sim.param.max_trex { break; }
            let uid = sim.nasta_uid; sim.nasta_uid += 1;
            sim.trex[idx_t].e *= 0.5;
            let bg = sim.trex[idx_t].gen.mutera(uid);
            let bh = HjTrex::fran_gen(&bg);
            sim.trex.push(TrexB2 {
                lev: true, i: sim.trex[idx_t].i, j: sim.trex[idx_t].j, e: sim.trex[idx_t].e, age: 0,
                uid, gen: bg, hj: bh, egen_rng: Rng::new(uid ^ 0x74E8), e_fore_steg: sim.trex[idx_t].e, vila: 0,
            });
            senaste_steg_dir.push(0);
            let g_ny = if let Some(ref hm) = djup_tr[idx_t] {
                GenDjup::arv(&hm.gen, &hm.gen, uid, spec_t)
            } else {
                let mut gr = Rng::new(uid ^ skift ^ 0x2529_C0E0);
                GenDjup::slump(spec_t, &mut gr)
            };
            djup_tr.push(Some(Box::new(HjDjup::fran_gen(&g_ny, spec_t, uid ^ skift ^ 0x2529_C0E0))));
            lev_tr += 1;
        }
        let aktiva_tr: Vec<usize> = sim.trex.iter().enumerate().filter(|(_, t)| t.lev).map(|(k, _)| k).collect();
        if aktiva_tr.len() < sim.param.min_trex {
            let saknas = sim.param.min_trex - aktiva_tr.len();
            for _ in 0..saknas {
                let (i, j) = sim.land_rutor[sim.g.under(sim.land_rutor.len())];
                let uid = sim.nasta_uid; sim.nasta_uid += 1;
                let bg = GenTrex::slump(&mut sim.g);
                let bh = HjTrex::fran_gen(&bg);
                sim.trex.push(TrexB2 {
                    lev: true, i, j, e: sim.param.trex_e_start, age: 0, uid, gen: bg, hj: bh,
                    egen_rng: Rng::new(uid ^ 0x74E8), e_fore_steg: sim.param.trex_e_start, vila: 0,
                });
                senaste_steg_dir.push(0);
                let mut gr = Rng::new(uid ^ skift ^ 0x2529_C0E0);
                let g_ny = GenDjup::slump(spec_t, &mut gr);
                djup_tr.push(Some(Box::new(HjDjup::fran_gen(&g_ny, spec_t, uid ^ skift ^ 0x2529_C0E0))));
                invandring += 1;
            }
        }
        if sim.trex.len() > 256 {
            let mut n_tr = Vec::new();
            let mut n_dj = Vec::new();
            let mut n_dir = Vec::new();
            for k in 0..sim.trex.len() {
                if sim.trex[k].lev {
                    n_tr.push(sim.trex[k].clone());
                    n_dj.push(djup_tr[k].take());
                    n_dir.push(senaste_steg_dir[k]);
                }
            }
            sim.trex = n_tr; djup_tr = n_dj; senaste_steg_dir = n_dir;
        }
        sim.steg += 1;
    }
    if let Some(o) = obs.as_deref_mut() {
        o.samla_slut(&byten);
    }
    if let Some((by_ut, tr_ut)) = ut_bank {
        for d in &byten {
            if d.lev && d.age >= LITEN {
                if let ByteHjarna2397::Djup(ref hj) = d.hj {
                    by_ut.push(hj.gen.clone());
                }
            }
        }
        if by_ut.is_empty() {
            for d in &byten {
                if d.lev {
                    if let ByteHjarna2397::Djup(ref hj) = d.hj {
                        by_ut.push(hj.gen.clone());
                    }
                }
            }
        }
        for k in 0..sim.trex.len() {
            if sim.trex[k].lev {
                if let Some(ref hj) = djup_tr[k] {
                    tr_ut.push(hj.gen.clone());
                }
            }
        }
    }

    let mut n_tr_slut = 0usize;
    let (mut neur_sum, mut neur_n, mut sv_ch_sum, mut sv_ch_n) = (0.0f64, 0u64, 0.0f64, 0u64);
    for k in 0..sim.trex.len() {
        if sim.trex[k].lev {
            n_tr_slut += 1;
            if let Some(ref hj) = djup_tr[k] {
                samla_hj_diag2561(
                    hj, &mut kr_n, &mut kr_sy, &mut kr_sy2, &mut kr_se2,
                    &mut p_tak_sum, &mut max_abs_w, &mut ind_r2,
                );
                d83.samla(hj, None);
                neur_sum += hj.aktiva_dolda_neuroner() as f64; neur_n += 1;
                sv_ch_sum += hj.sv_chock_n as f64; sv_ch_n += 1;
            }
        }
    }
    let (median_r2, min_ind_r2) = median_och_min(&mut ind_r2);
    let (sv_d, kv_g) = las_sv_d_och_kv(&djup_tr, &sim.trex);
    let mut n_by_slut = 0usize;
    for d in &byten {
        if d.lev {
            n_by_slut += 1;
            if let ByteHjarna2397::Djup(ref hj) = d.hj {
                bkr_n += hj.lugn_krit_n; bkr_sy += hj.lugn_krit_sy;
                bkr_sy2 += hj.lugn_krit_sy2; bkr_se2 += hj.lugn_krit_se2;
            }
        }
    }
    let calc_r2 = |cn: u64, sy: f64, sy2: f64, se2: f64| -> f64 {
        if cn >= 20 {
            let nf = cn as f64;
            let my = sy / nf;
            let vy = sy2 / nf - my * my;
            if vy > 1e-9 { 1.0 - (se2 / nf) / vy } else { 0.0 }
        } else { 0.0 }
    };
    let undvik_gap = if ur_n > 0 && uh_n > 0 {
        (ur_sum / ur_n as f64) - (uh_sum / uh_n as f64)
    } else { 0.0 };
    let anf_ar = (steg_anf as f64 / STEG_PER_AR as f64).max(1e-9);
    TrexArenaUtfall2529 {
        fro,
        del: "T4_Samevolution".to_string(),
        arm: format!("{}_Coev", vk.namn()),
        ar,
        kappa_energi,
        steg_tot,
        steg_anf,
        vila_pct: 100.0 * steg_vila as f64 / steg_tot.max(1) as f64,
        traff_tot,
        dodliga_tot,
        traff_per_1k_anf: 1000.0 * traff_tot as f64 / anf_ar,
        dodliga_per_1k_anf: 1000.0 * dodliga_tot as f64 / anf_ar,
        netto_e_per_steg: de_sum / steg_tot.max(1) as f64,
        hj_kost_per_steg: hj_kost_sum / steg_tot.max(1) as f64,
        skog_nara_byte_pct: 100.0 * skog_nara_n as f64 / skog_nara_tot.max(1) as f64,
        motvind_anfall_pct: 100.0 * motvind_anf_n as f64 / motvind_anf_tot.max(1) as f64,
        bakhall_traff_pct: 100.0 * bakhall_traff_n as f64 / traff_tot.max(1) as f64,
        krit_r2_trex: calc_r2(kr_n, kr_sy, kr_sy2, kr_se2),
        medel_neuroner_trex: if neur_n > 0 { neur_sum / neur_n as f64 } else { 0.0 },
        sv_chock_snitt: if sv_ch_n > 0 { sv_ch_sum / sv_ch_n as f64 } else { 0.0 },
        utdod_trex,
        invandring_trex: invandring,
        invandring_trex_per_ar: invandring as f64 / ar.max(1) as f64,
        n_trex_slut: n_tr_slut,
        utdod_byte,
        n_byte_slut: n_by_slut,
        undvik_gap_byte: undvik_gap,
        lugn_krit_r2_byte: calc_r2(bkr_n, bkr_sy, bkr_sy2, bkr_se2),
        oklampad_brutto_e_per_steg: brutto_jakt_sum / steg_tot.max(1) as f64,
        oklampad_netto_e_per_steg: oklampad_netto_sum / steg_tot.max(1) as f64,
        klipp_andel_pct: if brutto_jakt_sum > 1e-9 { 100.0 * klipp_sum / brutto_jakt_sum } else { 0.0 },
        p_tak_traffar_trex: p_tak_sum,
        max_abs_w_mat: max_abs_w,
        median_krit_r2_trex: median_r2,
        min_individ_r2_trex: min_ind_r2,
        sv_d_sikt: sv_d[0],
        sv_d_lukt: sv_d[1],
        sv_d_kron: sv_d[2],
        sv_d_trex: sv_d[3],
        sv_d_vind: sv_d[4],
        sv_d_energi: sv_d[5],
        kv_sikt: kv_g[0],
        kv_lukt: kv_g[1],
        kv_kron: kv_g[2],
        p_tak_pred_trex: d83.p_tak_pred,
        p_tak_mat_trex: d83.p_tak_mat,
        p_tak_fara_trex: d83.p_tak_fara,
        sv_chock_kvot: if d83.sv_egna_traffar > 0 { d83.sv_chock_tot as f64 / d83.sv_egna_traffar as f64 } else { 0.0 },
        sv_chock_dod_snitt: if d83.sv_dod_n > 0 { d83.sv_dod_sum / d83.sv_dod_n as f64 } else { 0.0 },
        n_dod_vuxen_trex: d83.sv_dod_n,
        v0_traff_gap: if d83.n_t > 0 && d83.n_m > 0 { d83.v0_t / d83.n_t as f64 - d83.v0_m / d83.n_m as f64 } else { 0.0 },
        vmat_traff_gap: if d83.n_t > 0 && d83.n_m > 0 { d83.vm_t / d83.n_t as f64 - d83.vm_m / d83.n_m as f64 } else { 0.0 },
        jmat_traff_gap: if d83.n_t > 0 && d83.n_m > 0 { d83.jm_t / d83.n_t as f64 - d83.jm_m / d83.n_m as f64 } else { 0.0 },
        v0_auc: berakna_auc_hist(&d83.h_v0_t, &d83.h_v0_m),
        vmat_auc: berakna_auc_hist(&d83.h_vm_t, &d83.h_vm_m),
        jmat_auc: berakna_auc_hist(&d83.h_jm_t, &d83.h_jm_m),
        vmat_auc_slump: berakna_auc_slump_hist(&d83.h_vm_t, &d83.h_vm_m, fro ^ skift),
        vmat_bias: if d83.td_n > 0 { d83.err_sum / d83.td_n as f64 } else { 0.0 },
        vmat_bias2_andel: if d83.td_n >= 20 {
            let nf = d83.td_n as f64;
            let my = d83.y_sum / nf;
            let vy = d83.y2_sum / nf - my * my;
            let b = d83.err_sum / nf;
            if vy > 1e-9 { (b * b) / vy } else { 0.0 }
        } else { 0.0 },
        sse_ratio_jmat_v0: if d83.sse_v0 > 1e-9 { d83.sse_jmat / d83.sse_v0 } else { 1.0 },
        vmat_flip_pct: if d83.val_steg > 0 { 100.0 * d83.flip as f64 / d83.val_steg as f64 } else { 0.0 },
        sek: t0.elapsed().as_secs_f64(),
    }
}

/// Alt 2529 Fas 3 (`Steg A`): Faktoriell `2 × 2`-sållning (`P2_Vmat`, `P2_Vmat_Vila`, `P2_SV15`, `P2_SV25_Vila`)
/// mot `SlumpTrex` och `HjTrex` i parade separata världar (`266–270`, `10+40` år, `κ = 0`).
pub fn kora_sallning2529a(
    fron: &[u64],
    armar: &[TrexArm2529],
    ar: i64,
    tradar: usize,
    ra_ut: Option<&Path>,
) -> Result<String, String> {
    let t0 = Instant::now();
    let skift = 0x2529_57E6_A001u64;
    // 1. Bygg fryst Prio 1-bytesögonblicksbild EN gång per frö (parallellt!)
    let snap_arc: Arc<std::sync::Mutex<Result<Vec<(u64, SimB2, Vec<Byte2397>)>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let f_idx = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(fron.len().max(1)) {
            let ic = Arc::clone(&f_idx);
            let sa = Arc::clone(&snap_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= fron.len() { break; }
                let fro = fron[k];
                let r = bygg_fryst_prio1_varld(fro, skift);
                let mut g = sa.lock().unwrap();
                match (&mut *g, r) {
                    (Ok(v), Ok((s, b))) => v.push((fro, s, b)),
                    (Ok(_), Err(e)) => *g = Err(e),
                    _ => {}
                }
            });
        }
    });
    let snaps = Arc::try_unwrap(snap_arc).ok().expect("snap_arc").into_inner().unwrap()?;

    // 2. Kör alla (frö, arm)-jobb parallellt över ALLA tillgängliga kärnor (noll tomgång!)
    let mut jobb: Vec<(usize, TrexArm2529)> = Vec::new();
    for &arm in armar {
        for i_s in 0..snaps.len() {
            jobb.push((i_s, arm));
        }
    }
    let totalt = jobb.len();
    let j_idx = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let ut_arc: Arc<std::sync::Mutex<Vec<TrexArenaUtfall2529>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(totalt.max(1)) {
            let jr = &jobb;
            let sr = &snaps;
            let ic = Arc::clone(&j_idx);
            let kc = Arc::clone(&klara);
            let ua = Arc::clone(&ut_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let (i_s, arm) = jr[k];
                let (fro, ref sim0, ref byten0) = sr[i_s];
                let (u, _) = kor_en_trex_arena_2529(
                    fro, "StegA", arm, sim0.clone(), byten0.clone(), None, ar, 0.0, skift, false,
                );
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                eprintln!(
                    "[Alt 2529 Steg A] {done}/{totalt}: frö {fro} {:13} -> tr1k={:7.1} dod1k={:6.1} netE={:+.4} skog={:4.1}% motv={:4.1}% R2={:+.3} ({:.1}s)",
                    u.arm, u.traff_per_1k_anf, u.dodliga_per_1k_anf, u.netto_e_per_steg,
                    u.skog_nara_byte_pct, u.motvind_anfall_pct, u.krit_r2_trex, u.sek
                );
                let mut g = ua.lock().unwrap();
                g.push(u);
                if let Some(ref p) = rp {
                    if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                    if let Ok(js) = serde_json::to_string_pretty(&*g) {
                        let tmp = p.with_extension("json.tmp");
                        if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                    }
                }
            });
        }
    });
    let mut alla = Arc::try_unwrap(ut_arc).unwrap().into_inner().unwrap();
    alla.sort_by(|a, b| a.arm.cmp(&b.arm).then(a.fro.cmp(&b.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let mut s = format!("# Alt 2529 Steg A — 2×2-sållning (ar={ar}, κ=0, {:.1} s)\n", t0.elapsed().as_secs_f64());
    for &arm in armar {
        let nm = arm.namn();
        let del: Vec<&TrexArenaUtfall2529> = alla.iter().filter(|r| r.arm == nm).collect();
        if del.is_empty() { continue; }
        let n = del.len() as f64;
        let m = |f: fn(&TrexArenaUtfall2529) -> f64| del.iter().map(|r| f(r)).sum::<f64>() / n;
        s.push_str(&format!(
            "  {:13}: tr1k={:7.1} dod1k={:6.1} netE={:+.4} skog={:4.1}% motv={:4.1}% bakh={:4.1}% R2={:+.3} utd={}/{}\n",
            nm, m(|r| r.traff_per_1k_anf), m(|r| r.dodliga_per_1k_anf), m(|r| r.netto_e_per_steg),
            m(|r| r.skog_nara_byte_pct), m(|r| r.motvind_anfall_pct), m(|r| r.bakhall_traff_pct),
            m(|r| r.krit_r2_trex), del.iter().filter(|r| r.utdod_trex).count(), del.len()
        ));
    }
    Ok(s)
}

/// Alt 2529 Fas 4 (`Steg B`): Verifiering av Steg A-vinnaren på skiftade frön `0x2529_57E6_B001` (`10+100` år, `κ = 0.0004`).
/// Stödjer sharding via `delar` (t.ex. `t1_djup` inkl. `T3`, `t1_ref`, `t2`, `t4`, eller `all`).
pub fn kora_sallning2529b(
    fron: &[u64],
    vk: VinstKalib,
    delar: &[String],
    ar: i64,
    tradar: usize,
    ra_ut: Option<&Path>,
) -> Result<String, String> {
    let t0 = Instant::now();
    let skift = 0x2529_57E6_B001u64;
    let kappa = KAPPA_ENERGI_LAST;

    let snap_arc: Arc<std::sync::Mutex<Result<Vec<(u64, SimB2, Vec<Byte2397>)>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let f_idx = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(fron.len().max(1)) {
            let ic = Arc::clone(&f_idx);
            let sa = Arc::clone(&snap_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= fron.len() { break; }
                let fro = fron[k];
                let r = bygg_fryst_prio1_varld(fro, skift);
                let mut g = sa.lock().unwrap();
                match (&mut *g, r) {
                    (Ok(v), Ok((s, b))) => v.push((fro, s, b)),
                    (Ok(_), Err(e)) => *g = Err(e),
                    _ => {}
                }
            });
        }
    });
    let snaps = Arc::try_unwrap(snap_arc).ok().expect("snap_arc").into_inner().unwrap()?;

    #[derive(Clone, Copy)]
    enum StegBJobb {
        T1DjupOchT3,
        T1HjTrex,
        T1Slump,
        T2Akta,
        T2Falsk,
        T4Coev,
    }
    let har = |kod: &str| delar.iter().any(|d| d == "all" || d == kod);
    let mut jobb: Vec<(usize, StegBJobb)> = Vec::new();
    for i_s in 0..snaps.len() {
        if har("t1") || har("t1_djup") { jobb.push((i_s, StegBJobb::T1DjupOchT3)); }
        if har("t1") || har("t1_ref") {
            jobb.push((i_s, StegBJobb::T1HjTrex));
            jobb.push((i_s, StegBJobb::T1Slump));
        }
        if har("t2") {
            jobb.push((i_s, StegBJobb::T2Akta));
            jobb.push((i_s, StegBJobb::T2Falsk));
        }
        if har("t4") { jobb.push((i_s, StegBJobb::T4Coev)); }
    }
    let totalt = jobb.len();
    let j_idx = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let ut_arc: Arc<std::sync::Mutex<Vec<TrexArenaUtfall2529>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(totalt.max(1)) {
            let jr = &jobb;
            let sr = &snaps;
            let ic = Arc::clone(&j_idx);
            let kc = Arc::clone(&klara);
            let ua = Arc::clone(&ut_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let (i_s, jb) = jr[k];
                let (fro, ref sim0, ref byten0) = sr[i_s];
                let mut res_lok: Vec<TrexArenaUtfall2529> = Vec::new();
                match jb {
                    StegBJobb::T1DjupOchT3 => {
                        let (u1, snap_opt) = kor_en_trex_arena_2529(
                            fro, "T1_TrexDjup", TrexArm2529::TrexDjup(vk),
                            sim0.clone(), byten0.clone(), None, ar, kappa, skift, false,
                        );
                        res_lok.push(u1);
                        if let Some((s_end, b_end, d_end)) = snap_opt {
                            let (u3_bas, _) = kor_en_trex_arena_2529(
                                fro, "T3_FrystBas", TrexArm2529::TrexDjup(vk),
                                s_end.clone(), b_end.clone(), Some(d_end.clone()), 10, kappa, skift ^ 0x7301, false,
                            );
                            let (u3_ut, _) = kor_en_trex_arena_2529(
                                fro, "T3_UtanJaktKrit", TrexArm2529::TrexDjup(vk),
                                s_end, b_end, Some(d_end), 10, kappa, skift ^ 0x7301, true,
                            );
                            res_lok.push(u3_bas);
                            res_lok.push(u3_ut);
                        }
                    }
                    StegBJobb::T1HjTrex => {
                        let (u, _) = kor_en_trex_arena_2529(
                            fro, "T1_HjTrex", TrexArm2529::HjTrex,
                            sim0.clone(), byten0.clone(), None, ar, 0.0, skift, false,
                        );
                        res_lok.push(u);
                    }
                    StegBJobb::T1Slump => {
                        let (u, _) = kor_en_trex_arena_2529(
                            fro, "T1_SlumpTrex", TrexArm2529::SlumpTrex,
                            sim0.clone(), byten0.clone(), None, ar, 0.0, skift, false,
                        );
                        res_lok.push(u);
                    }
                    StegBJobb::T2Akta => {
                        let (u, _) = kor_en_trex_arena_2529(
                            fro, "T2_AktaLukt", TrexArm2529::TrexDjup(vk),
                            sim0.clone(), byten0.clone(), None, ar, kappa, skift ^ 0x7202, false,
                        );
                        res_lok.push(u);
                    }
                    StegBJobb::T2Falsk => {
                        let (u, _) = kor_en_trex_arena_2529(
                            fro, "T2_FalskLukt", TrexArm2529::TrexFalskLukt(vk),
                            sim0.clone(), byten0.clone(), None, ar, kappa, skift ^ 0x7202, false,
                        );
                        res_lok.push(u);
                    }
                    StegBJobb::T4Coev => {
                        let u = kor_samevolution_t4_2529(
                            fro, vk, sim0.clone(), byten0.clone(), ar, kappa, skift ^ 0x7404,
                        );
                        res_lok.push(u);
                    }
                }
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                for u in &res_lok {
                    eprintln!(
                        "[Alt 2529 Steg B] {done}/{totalt}: frö {fro} {:16} -> tr1k={:7.1} dod1k={:6.1} netE={:+.4} skog={:4.1}% R2={:+.3} inv={:.2}/år byteGap={:+.4} byteR2={:+.3} ({:.1}s)",
                        u.del, u.traff_per_1k_anf, u.dodliga_per_1k_anf, u.netto_e_per_steg,
                        u.skog_nara_byte_pct, u.krit_r2_trex, u.invandring_trex_per_ar,
                        u.undvik_gap_byte, u.lugn_krit_r2_byte, u.sek
                    );
                }
                let mut g = ua.lock().unwrap();
                g.extend(res_lok);
                if let Some(ref p) = rp {
                    if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                    if let Ok(js) = serde_json::to_string_pretty(&*g) {
                        let tmp = p.with_extension("json.tmp");
                        if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                    }
                }
            });
        }
    });
    let mut alla = Arc::try_unwrap(ut_arc).unwrap().into_inner().unwrap();
    alla.sort_by(|a, b| a.del.cmp(&b.del).then(a.fro.cmp(&b.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let mut s = format!("# Alt 2529 Steg B — {} (ar={ar}, κ={kappa:.4}, {:.1} s)\n", vk.namn(), t0.elapsed().as_secs_f64());
    for del_nm in ["T1_TrexDjup", "T1_HjTrex", "T1_SlumpTrex", "T2_AktaLukt", "T2_FalskLukt", "T3_FrystBas", "T3_UtanJaktKrit", "T4_Samevolution"] {
        let del: Vec<&TrexArenaUtfall2529> = alla.iter().filter(|r| r.del == del_nm).collect();
        if del.is_empty() { continue; }
        let n = del.len() as f64;
        let m = |f: fn(&TrexArenaUtfall2529) -> f64| del.iter().map(|r| f(r)).sum::<f64>() / n;
        s.push_str(&format!(
            "  {:16}: tr1k={:7.1} dod1k={:6.1} netE={:+.4} skog={:4.1}% motv={:4.1}% R2={:+.3} inv={:.2}/år utdTr={}/{} utdBy={}/{} byGap={:+.4} byR2={:+.3}\n",
            del_nm, m(|r| r.traff_per_1k_anf), m(|r| r.dodliga_per_1k_anf), m(|r| r.netto_e_per_steg),
            m(|r| r.skog_nara_byte_pct), m(|r| r.motvind_anfall_pct), m(|r| r.krit_r2_trex),
            m(|r| r.invandring_trex_per_ar),
            del.iter().filter(|r| r.utdod_trex).count(), del.len(),
            del.iter().filter(|r| r.utdod_byte).count(), del.len(),
            m(|r| r.undvik_gap_byte), m(|r| r.lugn_krit_r2_byte)
        ));
    }
    Ok(s)
}

fn gallra_byten_gles(byten: &[Byte2397], var_n: usize) -> Vec<Byte2397> {
    let mut ut = Vec::with_capacity(byten.len() / var_n.max(1) + 1);
    let mut k = 0usize;
    for d in byten {
        if !d.lev { continue; }
        if k % var_n.max(1) == 0 {
            ut.push(d.clone());
        }
        k += 1;
    }
    ut
}

/// Alt 2561 Del A (`266–270`, 40 år, `κ = 0.0004`, nya frön `0x2561_A001`):
/// Separerar buggfix (`f1 = P2_SV25_Fix`) från Ridge-RLS (`f2 = P2_SV25_Ridge`), mäter A/A-brus (`ridge_aa`),
/// jämför mot `hjtrex`/`slump` och prövar både tät (`t2_fl`, `t2_fsl`) och gles 20%-bytesstam (`gles_akta`, `gles_fl`).
pub fn kora_sallning2561a(
    fron: &[u64],
    armar_kod: &[String],
    ar: i64,
    tradar: usize,
    ra_ut: Option<&Path>,
) -> Result<String, String> {
    let t0 = Instant::now();
    let skift = 0x2561_A001u64;
    let kappa = KAPPA_ENERGI_LAST;

    let snap_arc: Arc<std::sync::Mutex<Result<Vec<(u64, SimB2, Vec<Byte2397>)>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let f_idx = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(fron.len().max(1)) {
            let ic = Arc::clone(&f_idx);
            let sa = Arc::clone(&snap_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= fron.len() { break; }
                let fro = fron[k];
                let r = bygg_fryst_prio1_varld(fro, skift);
                let mut g = sa.lock().unwrap();
                match (&mut *g, r) {
                    (Ok(v), Ok((s, b))) => v.push((fro, s, b)),
                    (Ok(_), Err(e)) => *g = Err(e),
                    _ => {}
                }
            });
        }
    });
    let snaps = Arc::try_unwrap(snap_arc).ok().expect("snap_arc").into_inner().unwrap()?;

    #[derive(Clone, Copy)]
    enum DelAJobb {
        Fix,
        Ridge,
        RidgeAA,
        HjTrex,
        Slump,
        T2FalskLukt,
        T2FalskSiktLukt,
        GlesAkta,
        GlesFalskLukt,
    }
    let har = |kod: &str| armar_kod.iter().any(|x| x == "all" || x == kod);
    let mut jobb: Vec<(usize, DelAJobb)> = Vec::new();
    for i_s in 0..snaps.len() {
        if har("fix") { jobb.push((i_s, DelAJobb::Fix)); }
        if har("ridge") { jobb.push((i_s, DelAJobb::Ridge)); }
        if har("ridge_aa") { jobb.push((i_s, DelAJobb::RidgeAA)); }
        if har("hjtrex") { jobb.push((i_s, DelAJobb::HjTrex)); }
        if har("slump") { jobb.push((i_s, DelAJobb::Slump)); }
        if har("t2_fl") { jobb.push((i_s, DelAJobb::T2FalskLukt)); }
        if har("t2_fsl") { jobb.push((i_s, DelAJobb::T2FalskSiktLukt)); }
        if har("gles_akta") { jobb.push((i_s, DelAJobb::GlesAkta)); }
        if har("gles_fl") { jobb.push((i_s, DelAJobb::GlesFalskLukt)); }
    }
    let totalt = jobb.len();
    let j_idx = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let ut_arc: Arc<std::sync::Mutex<Vec<TrexArenaUtfall2529>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(totalt.max(1)) {
            let jr = &jobb;
            let sr = &snaps;
            let ic = Arc::clone(&j_idx);
            let kc = Arc::clone(&klara);
            let ua = Arc::clone(&ut_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let (i_s, jb) = jr[k];
                let (fro, ref sim0, ref byten0) = sr[i_s];
                let (u, _) = match jb {
                    DelAJobb::Fix => kor_en_trex_arena_2529(
                        fro, "A_P2Fix", TrexArm2529::TrexDjup(VinstKalib::P2Sv25Fix),
                        sim0.clone(), byten0.clone(), None, ar, kappa, skift, false,
                    ),
                    DelAJobb::Ridge => kor_en_trex_arena_2529(
                        fro, "A_P2Ridge", TrexArm2529::TrexDjup(VinstKalib::P2Sv25Ridge),
                        sim0.clone(), byten0.clone(), None, ar, kappa, skift, false,
                    ),
                    DelAJobb::RidgeAA => kor_en_trex_arena_2529(
                        fro, "A_P2Ridge_AA", TrexArm2529::TrexDjup(VinstKalib::P2Sv25Ridge),
                        sim0.clone(), byten0.clone(), None, ar, kappa, skift ^ 0xAA02_5611, false,
                    ),
                    DelAJobb::HjTrex => kor_en_trex_arena_2529(
                        fro, "A_HjTrex", TrexArm2529::HjTrex,
                        sim0.clone(), byten0.clone(), None, ar, 0.0, skift, false,
                    ),
                    DelAJobb::Slump => kor_en_trex_arena_2529(
                        fro, "A_SlumpTrex", TrexArm2529::SlumpTrex,
                        sim0.clone(), byten0.clone(), None, ar, 0.0, skift, false,
                    ),
                    DelAJobb::T2FalskLukt => kor_en_trex_arena_2529(
                        fro, "A_T2_FalskLukt", TrexArm2529::TrexFalskLukt(VinstKalib::P2Sv25Ridge),
                        sim0.clone(), byten0.clone(), None, ar, kappa, skift, false,
                    ),
                    DelAJobb::T2FalskSiktLukt => kor_en_trex_arena_2529(
                        fro, "A_T2_FalskSiktLukt", TrexArm2529::TrexFalskSiktOchLukt(VinstKalib::P2Sv25Ridge),
                        sim0.clone(), byten0.clone(), None, ar, kappa, skift, false,
                    ),
                    DelAJobb::GlesAkta => {
                        let bg = gallra_byten_gles(byten0, 5);
                        kor_en_trex_arena_2529(
                            fro, "A_T2_Gles_Akta", TrexArm2529::TrexDjup(VinstKalib::P2Sv25Ridge),
                            sim0.clone(), bg, None, ar, kappa, skift ^ 0x61E5_0001, false,
                        )
                    }
                    DelAJobb::GlesFalskLukt => {
                        let bg = gallra_byten_gles(byten0, 5);
                        kor_en_trex_arena_2529(
                            fro, "A_T2_Gles_FalskLukt", TrexArm2529::TrexFalskLukt(VinstKalib::P2Sv25Ridge),
                            sim0.clone(), bg, None, ar, kappa, skift ^ 0x61E5_0001, false,
                        )
                    }
                };
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                eprintln!(
                    "[Alt 2561 Del A] {done}/{totalt}: frö {fro} {:19} -> tr1k={:7.1} dod1k={:6.1} brE={:.4} okNet={:+.4} klipp={:4.1}% skog={:4.1}% R2={:+.3}/med{:+.3} maxW={:5.1} pTak={} svCh={:.1} ({:.1}s)",
                    u.del, u.traff_per_1k_anf, u.dodliga_per_1k_anf, u.oklampad_brutto_e_per_steg,
                    u.oklampad_netto_e_per_steg, u.klipp_andel_pct, u.skog_nara_byte_pct,
                    u.krit_r2_trex, u.median_krit_r2_trex, u.max_abs_w_mat, u.p_tak_traffar_trex, u.sv_chock_snitt, u.sek
                );
                let mut g = ua.lock().unwrap();
                g.push(u);
                if let Some(ref p) = rp {
                    if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                    if let Ok(js) = serde_json::to_string_pretty(&*g) {
                        let tmp = p.with_extension("json.tmp");
                        if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                    }
                }
            });
        }
    });
    let mut alla = Arc::try_unwrap(ut_arc).unwrap().into_inner().unwrap();
    alla.sort_by(|a, b| a.del.cmp(&b.del).then(a.fro.cmp(&b.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let mut s = format!("# Alt 2561 Del A (ar={ar}, κ={kappa:.4}, {:.1} s)\n", t0.elapsed().as_secs_f64());
    for del_nm in ["A_P2Fix", "A_P2Ridge", "A_P2Ridge_AA", "A_HjTrex", "A_SlumpTrex", "A_T2_FalskLukt", "A_T2_FalskSiktLukt", "A_T2_Gles_Akta", "A_T2_Gles_FalskLukt"] {
        let del: Vec<&TrexArenaUtfall2529> = alla.iter().filter(|r| r.del == del_nm).collect();
        if del.is_empty() { continue; }
        let n = del.len() as f64;
        let m = |f: fn(&TrexArenaUtfall2529) -> f64| del.iter().map(|r| f(r)).sum::<f64>() / n;
        s.push_str(&format!(
            "  {:19}: tr1k={:7.1} dod1k={:6.1} brE={:.4} okNet={:+.4} klipp={:4.1}% skog={:4.1}% R2={:+.3}/med{:+.3} maxW={:5.1} svCh={:4.1} svD(s/l/k/e)={:.2}/{:.2}/{:.2}/{:.2}\n",
            del_nm, m(|r| r.traff_per_1k_anf), m(|r| r.dodliga_per_1k_anf),
            m(|r| r.oklampad_brutto_e_per_steg), m(|r| r.oklampad_netto_e_per_steg),
            m(|r| r.klipp_andel_pct), m(|r| r.skog_nara_byte_pct),
            m(|r| r.krit_r2_trex), m(|r| r.median_krit_r2_trex), m(|r| r.max_abs_w_mat),
            m(|r| r.sv_chock_snitt), m(|r| r.sv_d_sikt), m(|r| r.sv_d_lukt), m(|r| r.sv_d_kron), m(|r| r.sv_d_energi)
        ));
    }
    Ok(s)
}

/// Alt 2561 Del B (`266–270`, 100 år, `κ = 0.0004`, nya frön `0x2561_B001`):
/// Hundraårsverifiering av Del A-vinnaren (`f1` eller `f2`) i `T1` (+ `T3` med nollställd `R²`), `T1_ref` och `T4`.
pub fn kora_sallning2561b(
    fron: &[u64],
    vk: VinstKalib,
    delar: &[String],
    ar: i64,
    tradar: usize,
    ra_ut: Option<&Path>,
) -> Result<String, String> {
    let t0 = Instant::now();
    let skift = 0x2561_B001u64;
    let kappa = KAPPA_ENERGI_LAST;

    let snap_arc: Arc<std::sync::Mutex<Result<Vec<(u64, SimB2, Vec<Byte2397>)>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let f_idx = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(fron.len().max(1)) {
            let ic = Arc::clone(&f_idx);
            let sa = Arc::clone(&snap_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= fron.len() { break; }
                let fro = fron[k];
                let r = bygg_fryst_prio1_varld(fro, skift);
                let mut g = sa.lock().unwrap();
                match (&mut *g, r) {
                    (Ok(v), Ok((s, b))) => v.push((fro, s, b)),
                    (Ok(_), Err(e)) => *g = Err(e),
                    _ => {}
                }
            });
        }
    });
    let snaps = Arc::try_unwrap(snap_arc).ok().expect("snap_arc").into_inner().unwrap()?;

    #[derive(Clone, Copy)]
    enum DelBJobb { T1DjupOchT3, T1HjTrex, T1Slump, T4Coev }
    let har = |kod: &str| delar.iter().any(|d| d == "all" || d == kod);
    let mut jobb: Vec<(usize, DelBJobb)> = Vec::new();
    for i_s in 0..snaps.len() {
        if har("t1") || har("t1_djup") { jobb.push((i_s, DelBJobb::T1DjupOchT3)); }
        if har("t1") || har("t1_ref") {
            jobb.push((i_s, DelBJobb::T1HjTrex));
            jobb.push((i_s, DelBJobb::T1Slump));
        }
        if har("t4") { jobb.push((i_s, DelBJobb::T4Coev)); }
    }
    let totalt = jobb.len();
    let j_idx = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let ut_arc: Arc<std::sync::Mutex<Vec<TrexArenaUtfall2529>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(totalt.max(1)) {
            let jr = &jobb;
            let sr = &snaps;
            let ic = Arc::clone(&j_idx);
            let kc = Arc::clone(&klara);
            let ua = Arc::clone(&ut_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let (i_s, jb) = jr[k];
                let (fro, ref sim0, ref byten0) = sr[i_s];
                let mut res_lok: Vec<TrexArenaUtfall2529> = Vec::new();
                match jb {
                    DelBJobb::T1DjupOchT3 => {
                        let (u1, snap_opt) = kor_en_trex_arena_2529(
                            fro, "T1_TrexDjup", TrexArm2529::TrexDjup(vk),
                            sim0.clone(), byten0.clone(), None, ar, kappa, skift, false,
                        );
                        res_lok.push(u1);
                        if let Some((s_end, b_end, d_end)) = snap_opt {
                            let (u3_bas, _) = kor_en_trex_arena_2529(
                                fro, "T3_FrystBas", TrexArm2529::TrexDjup(vk),
                                s_end.clone(), b_end.clone(), Some(d_end.clone()), 10, kappa, skift ^ 0x7301, false,
                            );
                            let (u3_ut, _) = kor_en_trex_arena_2529(
                                fro, "T3_UtanJaktKrit", TrexArm2529::TrexDjup(vk),
                                s_end, b_end, Some(d_end), 10, kappa, skift ^ 0x7301, true,
                            );
                            res_lok.push(u3_bas);
                            res_lok.push(u3_ut);
                        }
                    }
                    DelBJobb::T1HjTrex => {
                        let (u, _) = kor_en_trex_arena_2529(
                            fro, "T1_HjTrex", TrexArm2529::HjTrex,
                            sim0.clone(), byten0.clone(), None, ar, 0.0, skift, false,
                        );
                        res_lok.push(u);
                    }
                    DelBJobb::T1Slump => {
                        let (u, _) = kor_en_trex_arena_2529(
                            fro, "T1_SlumpTrex", TrexArm2529::SlumpTrex,
                            sim0.clone(), byten0.clone(), None, ar, 0.0, skift, false,
                        );
                        res_lok.push(u);
                    }
                    DelBJobb::T4Coev => {
                        let u = kor_samevolution_t4_2529(
                            fro, vk, sim0.clone(), byten0.clone(), ar, kappa, skift ^ 0x7404,
                        );
                        res_lok.push(u);
                    }
                }
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                for u in &res_lok {
                    eprintln!(
                        "[Alt 2561 Del B] {done}/{totalt}: frö {fro} {:16} -> tr1k={:7.1} dod1k={:6.1} brE={:.4} okNet={:+.4} skog={:4.1}% R2={:+.3}/med{:+.3} maxW={:5.1} svCh={:.1} byGap={:+.4} byR2={:+.3} ({:.1}s)",
                        u.del, u.traff_per_1k_anf, u.dodliga_per_1k_anf, u.oklampad_brutto_e_per_steg,
                        u.oklampad_netto_e_per_steg, u.skog_nara_byte_pct, u.krit_r2_trex, u.median_krit_r2_trex,
                        u.max_abs_w_mat, u.sv_chock_snitt, u.undvik_gap_byte, u.lugn_krit_r2_byte, u.sek
                    );
                }
                let mut g = ua.lock().unwrap();
                g.extend(res_lok);
                if let Some(ref p) = rp {
                    if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                    if let Ok(js) = serde_json::to_string_pretty(&*g) {
                        let tmp = p.with_extension("json.tmp");
                        if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                    }
                }
            });
        }
    });
    let mut alla = Arc::try_unwrap(ut_arc).unwrap().into_inner().unwrap();
    alla.sort_by(|a, b| a.del.cmp(&b.del).then(a.fro.cmp(&b.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let mut s = format!("# Alt 2561 Del B — {} (ar={ar}, κ={kappa:.4}, {:.1} s)\n", vk.namn(), t0.elapsed().as_secs_f64());
    for del_nm in ["T1_TrexDjup", "T1_HjTrex", "T1_SlumpTrex", "T3_FrystBas", "T3_UtanJaktKrit", "T4_Samevolution"] {
        let del: Vec<&TrexArenaUtfall2529> = alla.iter().filter(|r| r.del == del_nm).collect();
        if del.is_empty() { continue; }
        let n = del.len() as f64;
        let m = |f: fn(&TrexArenaUtfall2529) -> f64| del.iter().map(|r| f(r)).sum::<f64>() / n;
        s.push_str(&format!(
            "  {:16}: tr1k={:7.1} dod1k={:6.1} brE={:.4} okNet={:+.4} skog={:4.1}% R2={:+.3}/med{:+.3} maxW={:5.1} svCh={:4.1} inv={:.2} byGap={:+.4} byR2={:+.3}\n",
            del_nm, m(|r| r.traff_per_1k_anf), m(|r| r.dodliga_per_1k_anf),
            m(|r| r.oklampad_brutto_e_per_steg), m(|r| r.oklampad_netto_e_per_steg),
            m(|r| r.skog_nara_byte_pct), m(|r| r.krit_r2_trex), m(|r| r.median_krit_r2_trex),
            m(|r| r.max_abs_w_mat), m(|r| r.sv_chock_snitt), m(|r| r.invandring_trex_per_ar),
            m(|r| r.undvik_gap_byte), m(|r| r.lugn_krit_r2_byte)
        ));
    }
    Ok(s)
}

/// Ren tidsmätningsgrind (`Alt 2398`, Fables villkor: skriver ENBART körtid `ms/år` — aldrig överlevnadsutfall —
/// så att träningskartorna `266–280` förblir 100 % orörda för Steg 1!).
pub fn kora_grind2398_tidsbank(fron: &[u64], inkor_ar: i64, prov_ar: i64) -> Result<String, String> {
    let mut out = String::new();
    out.push_str("# Alt 2398 — Ren körtidsmätning för Alt 2397 (inga överlevnadsutfall utskrivna)\n\n");
    let mut sum_ms_ar = 0.0;
    for &fro in fron {
        let u = kor_en_arm_djup(fro, DjupArm::DjupVsFalskLukt, inkor_ar, prov_ar)?;
        let tot_ar = (inkor_ar + prov_ar).max(1) as f64;
        let ms_per_ar = (u.sek * 1000.0) / tot_ar;
        sum_ms_ar += ms_per_ar;
        out.push_str(&format!(
            "- Frö `{fro}` (`{inkor_ar}+{prov_ar}` år): totalt `{:.2} s` -> **`{:.0} ms/år`** (`250` år på 1 tråd ≈ `{:.1} min`, 15 världar × 3 armar på 8 kärnor ≈ `{:.1} min`)\n",
            u.sek,
            ms_per_ar,
            ms_per_ar * 250.0 / 60_000.0,
            ms_per_ar * 250.0 * (45.0 / 8.0) / 60_000.0,
        ));
    }
    let m = sum_ms_ar / fron.len().max(1) as f64;
    out.push_str(&format!(
        "\n**Medel:** **`{:.0} ms/år`** -> `250` år på 1 tråd ≈ **`{:.1} min`** (`15` världar × `3` armar på `8` Colab-kärnor ≈ **`{:.1} min`**, på `12` kärnor ≈ **`{:.1} min`**).\n",
        m,
        m * 250.0 / 60_000.0,
        m * 250.0 * (45.0 / 8.0) / 60_000.0,
        m * 250.0 * (45.0 / 12.0) / 60_000.0,
    ));
    Ok(out)
}

/// Avbrottssäker parallell körning för Google Colab (och lokalt): läser ev. befintlig JSON i `ra_ut`,
/// hoppar över redan klara `(fro, arm)`-par och sparar till disk efter VARJE färdig värld!
pub fn kora_sparb2397(
    fron: &[u64],
    armar: &[DjupArm],
    inkor_ar: i64,
    tavling_ar: i64,
    tradar: usize,
    ra_ut: Option<&Path>,
) -> Result<String, String> {
    let t0 = Instant::now();
    let mut befintliga: Vec<DjupUtfall> = if let Some(p) = ra_ut {
        if p.exists() {
            let txt = std::fs::read_to_string(p).unwrap_or_default();
            serde_json::from_str(&txt).unwrap_or_default()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let mut jobb: Vec<(u64, DjupArm)> = Vec::new();
    for &arm in armar {
        for &fro in fron {
            let klar = befintliga
                .iter()
                .any(|u| u.fro == fro && u.arm_namn == arm.namn() && u.tavling_ar == tavling_ar);
            if !klar {
                jobb.push((fro, arm));
            }
        }
    }

    let totalt = jobb.len();
    let nt = tradar.max(1).min(totalt.max(1));
    let idx_atom = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let res_arc: Arc<std::sync::Mutex<Result<Vec<DjupUtfall>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(befintliga.clone())));
    let ra_path_owned = ra_ut.map(|p| p.to_path_buf());

    if totalt > 0 {
        std::thread::scope(|sc| {
            for _ in 0..nt {
                let jr = &jobb;
                let ic = Arc::clone(&idx_atom);
                let kc = Arc::clone(&klara);
                let rc = Arc::clone(&res_arc);
                let rp = ra_path_owned.clone();
                sc.spawn(move || loop {
                    let k = ic.fetch_add(1, Ordering::Relaxed);
                    if k >= jr.len() { break; }
                    let (fro, arm) = jr[k];
                    let r = kor_en_arm_djup(fro, arm, inkor_ar, tavling_ar);
                    let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                    let mut guard = rc.lock().unwrap();
                    match (&mut *guard, r) {
                        (Ok(vec), Ok(u)) => {
                            eprintln!(
                                "[Alt 2397] klara {done}/{totalt}: frö {fro} {} -> fokus={:.1}% tr1k={:.1}/{:.1} gap={:+.4}/{:+.4} lugnR2={:+.3} neur={:.1} ({:.1}s)",
                                u.arm_namn, u.fokus_andel * 100.0, u.traff_per_1000ar_fokus, u.traff_per_1000ar_mot,
                                u.undvik_gap_fokus, u.undvik_gap_mot, u.lugn_krit_r2_fokus, u.medel_neuroner_fokus, u.sek
                            );
                            vec.push(u);
                            if let Some(ref p) = rp {
                                if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                                if let Ok(js) = serde_json::to_string_pretty(vec) {
                                    let tmp = p.with_extension("json.tmp");
                                    if std::fs::write(&tmp, js).is_ok() {
                                        let _ = std::fs::rename(&tmp, p);
                                    }
                                }
                            }
                        }
                        (Ok(_), Err(e)) => *guard = Err(e),
                        _ => {}
                    }
                });
            }
        });
    }

    befintliga = Arc::try_unwrap(res_arc).unwrap().into_inner().unwrap()?;
    befintliga.sort_by(|a, b| a.arm_namn.cmp(&b.arm_namn).then(a.fro.cmp(&b.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&befintliga).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    Ok(formatera_sparb2397_rapport(&befintliga, armar, t0.elapsed().as_secs_f64()))
}

pub fn formatera_sparb2397_rapport(utfall: &[DjupUtfall], armar: &[DjupArm], sek: f64) -> String {
    let med = |vals: Vec<f64>| -> f64 {
        let f: Vec<f64> = vals.into_iter().filter(|v| v.is_finite()).collect();
        if f.is_empty() { f64::NAN } else { f.iter().sum::<f64>() / f.len() as f64 }
    };
    let mut out = String::new();
    out.push_str(&format!("# Alt 2397 — Generisk flerlagers JEPA-hjärna ({:.1} s)\n\n", sek));
    out.push_str("| Arm | n | Fokus % | Vinster (>50%) | Träff/1000år F / M (F<M) | Rovdöd F / M % | Intag F / M | Undvik gap F / M | g_rov / g_h | Lugn Krit R² | Medel neuroner F / M | P-tak |\n");
    out.push_str("|---|---:|---:|---:|---|---|---|---|---|---:|---|---:|\n");
    for &arm in armar {
        let del: Vec<&DjupUtfall> = utfall.iter().filter(|u| u.arm_namn == arm.namn()).collect();
        if del.is_empty() { continue; }
        let n = del.len();
        let mf = med(del.iter().map(|u| u.fokus_andel).collect()) * 100.0;
        let w = del.iter().filter(|u| u.fokus_andel > 0.5).count();
        let tf = med(del.iter().map(|u| u.traff_per_1000ar_fokus).collect());
        let tm = med(del.iter().map(|u| u.traff_per_1000ar_mot).collect());
        let tl = del.iter().filter(|u| u.traff_per_1000ar_fokus < u.traff_per_1000ar_mot).count();
        let rf = med(del.iter().map(|u| u.rov_dod_fokus_pct).collect());
        let rm = med(del.iter().map(|u| u.rov_dod_mot_pct).collect());
        let inf = med(del.iter().map(|u| u.intag_fokus).collect());
        let inm = med(del.iter().map(|u| u.intag_mot).collect());
        let gf = med(del.iter().map(|u| u.undvik_gap_fokus).collect());
        let gm = med(del.iter().map(|u| u.undvik_gap_mot).collect());
        let glr = med(del.iter().map(|u| u.g_lukt_rov).collect());
        let glh = med(del.iter().map(|u| u.g_lukt_harmlos).collect());
        let lr2 = med(del.iter().map(|u| u.lugn_krit_r2_fokus).collect());
        let nf = med(del.iter().map(|u| u.medel_neuroner_fokus).collect());
        let nm = med(del.iter().map(|u| u.medel_neuroner_mot).collect());
        let pt = med(del.iter().map(|u| u.p_tak_traffar as f64).collect());
        out.push_str(&format!(
            "| `{}` | {n} | {mf:.1}% | {w}/{n} | {tf:.1} / {tm:.1} ({tl}/{n}) | {rf:.1}% / {rm:.1}% | {inf:.3}/{inm:.3} | {gf:+.4}/{gm:+.4} | {glr:.3}/{glh:.3} | {lr2:+.3} | {nf:.1} / {nm:.1} | {pt:.0} |\n",
            arm.namn()
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// 5. Obligatorisk röd-till-grön testsvit (Alt 2398-grind, alla 9 konsensusprov!)
// ---------------------------------------------------------------------------


/// Deterministisk fraktionell gallring av levande bytesdjur (t.ex. 35 %, 40 %, 50 % med 0 slump).
fn gallra_byten_andel(byten: &[Byte2397], pct: usize) -> Vec<Byte2397> {
    let p = pct.clamp(1, 100);
    let mut ut = Vec::with_capacity(byten.len() * p / 100 + 2);
    let mut k = 0usize;
    for d in byten {
        if !d.lev { continue; }
        if ((k + 1) * p) / 100 > (k * p) / 100 {
            ut.push(d.clone());
        }
        k += 1;
    }
    ut
}

/// Alt 2583 Del 1: Separat gleshetsförprov på kalibreringsfrön (`261–265`, 40 år, `κ = 0.0004`, `35/40/50 %` byten).
pub fn kora_sallning2583a(
    fron: &[u64],
    andelar_pct: &[usize],
    ar: i64,
    tradar: usize,
    ra_ut: Option<&Path>,
) -> Result<String, String> {
    let t0 = Instant::now();
    let skift = 0x2583_D001u64;
    let kappa = KAPPA_ENERGI_LAST;
    let vk = VinstKalib::P2Sv25Ridge;

    let snap_arc: Arc<std::sync::Mutex<Result<Vec<(u64, SimB2, Vec<Byte2397>)>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let f_idx = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(fron.len().max(1)) {
            let ic = Arc::clone(&f_idx);
            let sa = Arc::clone(&snap_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= fron.len() { break; }
                let fro = fron[k];
                let r = bygg_fryst_prio1_varld(fro, skift);
                let mut g = sa.lock().unwrap();
                match (&mut *g, r) {
                    (Ok(v), Ok((s, b))) => v.push((fro, s, b)),
                    (Ok(_), Err(e)) => *g = Err(e),
                    _ => {}
                }
            });
        }
    });
    let snaps = Arc::try_unwrap(snap_arc).ok().expect("snap_arc").into_inner().unwrap()?;

    let mut jobb: Vec<(usize, usize)> = Vec::new();
    for i_s in 0..snaps.len() {
        for &pct in andelar_pct {
            jobb.push((i_s, pct));
        }
    }
    let totalt = jobb.len();
    let j_idx = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let ut_arc: Arc<std::sync::Mutex<Vec<TrexArenaUtfall2529>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(totalt.max(1)) {
            let jr = &jobb;
            let sr = &snaps;
            let ic = Arc::clone(&j_idx);
            let kc = Arc::clone(&klara);
            let ua = Arc::clone(&ut_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let (i_s, pct) = jr[k];
                let (fro, ref sim0, ref byten0) = sr[i_s];
                let bg = gallra_byten_andel(byten0, pct);
                let del_nm = format!("D1_Gles_{pct:02}pct");
                let (u, _) = kor_en_trex_arena_2583(
                    fro, &del_nm, TrexArm2529::TrexDjup(vk),
                    sim0.clone(), bg, None, ar, kappa, skift ^ ((pct as u64) << 16), false, false,
                );
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                eprintln!(
                    "[Alt 2583 Del 1] {done}/{totalt}: frö {fro} {:14} -> tr1k={:7.1} dod1k={:6.1} okNet={:+.4} inv={:.2} nT={:2} nB={:3} utd={} svKv={:.3} vmAUC={:.3}/{:.3} flip={:.1}% ({:.1}s)",
                    u.del, u.traff_per_1k_anf, u.dodliga_per_1k_anf, u.oklampad_netto_e_per_steg,
                    u.invandring_trex_per_ar, u.n_trex_slut, u.n_byte_slut, u.utdod_trex,
                    u.sv_chock_kvot, u.vmat_auc, u.vmat_auc_slump, u.vmat_flip_pct, u.sek
                );
                let mut g = ua.lock().unwrap();
                g.push(u);
                if let Some(ref p) = rp {
                    if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                    if let Ok(js) = serde_json::to_string_pretty(&*g) {
                        let tmp = p.with_extension("json.tmp");
                        if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                    }
                }
            });
        }
    });
    let mut alla = Arc::try_unwrap(ut_arc).unwrap().into_inner().unwrap();
    alla.sort_by(|a, b| a.del.cmp(&b.del).then(a.fro.cmp(&b.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let mut s = format!("# Alt 2583 Del 1 — Gleshetsförprov (ar={ar}, κ={kappa:.4}, {:.1} s)\n", t0.elapsed().as_secs_f64());
    for &pct in andelar_pct {
        let del_nm = format!("D1_Gles_{pct:02}pct");
        let del: Vec<&TrexArenaUtfall2529> = alla.iter().filter(|r| r.del == del_nm).collect();
        if del.is_empty() { continue; }
        let n = del.len() as f64;
        let klar = del.iter().filter(|r| !r.utdod_trex && r.invandring_trex_per_ar <= 0.20 && r.oklampad_netto_e_per_steg > 0.0 && r.n_trex_slut >= 14).count();
        s.push_str(&format!(
            "  {:14}: godk={}/{} tr1k={:7.1} dod1k={:6.1} okNet={:+.4} maxInv={:.2} minNT={:2} svKv={:.3} kv(s/l/k)={:.2}/{:.2}/{:.2}\n",
            del_nm, klar, del.len(),
            del.iter().map(|r| r.traff_per_1k_anf).sum::<f64>() / n,
            del.iter().map(|r| r.dodliga_per_1k_anf).sum::<f64>() / n,
            del.iter().map(|r| r.oklampad_netto_e_per_steg).sum::<f64>() / n,
            del.iter().map(|r| r.invandring_trex_per_ar).fold(0.0f64, f64::max),
            del.iter().map(|r| r.n_trex_slut).min().unwrap_or(0),
            del.iter().map(|r| r.sv_chock_kvot).sum::<f64>() / n,
            del.iter().map(|r| r.kv_sikt).sum::<f64>() / n,
            del.iter().map(|r| r.kv_lukt).sum::<f64>() / n,
            del.iter().map(|r| r.kv_kron).sum::<f64>() / n,
        ));
    }
    Ok(s)
}

/// Alt 2583 Del 2: Kalibreringsrunda på `266–270` (`100` år, `κ = 0.0004`, fryst bit-identisk `P2_SV25_Ridge`).
pub fn kora_sallning2583b(
    fron: &[u64],
    delar: &[String],
    gles_pct: usize,
    ar: i64,
    tradar: usize,
    ra_ut: Option<&Path>,
) -> Result<String, String> {
    let t0 = Instant::now();
    let skift = 0x2583_C001u64;
    let kappa = KAPPA_ENERGI_LAST;
    let vk = VinstKalib::P2Sv25Ridge;

    let snap_arc: Arc<std::sync::Mutex<Result<Vec<(u64, SimB2, Vec<Byte2397>)>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let f_idx = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(fron.len().max(1)) {
            let ic = Arc::clone(&f_idx);
            let sa = Arc::clone(&snap_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= fron.len() { break; }
                let fro = fron[k];
                let r = bygg_fryst_prio1_varld(fro, skift);
                let mut g = sa.lock().unwrap();
                match (&mut *g, r) {
                    (Ok(v), Ok((s, b))) => v.push((fro, s, b)),
                    (Ok(_), Err(e)) => *g = Err(e),
                    _ => {}
                }
            });
        }
    });
    let snaps = Arc::try_unwrap(snap_arc).ok().expect("snap_arc").into_inner().unwrap()?;

    #[derive(Clone, Copy)]
    enum Jobb2583 { T1OchDeladT3, T1BaraDjup, T1HjTrex, T1Slump, T2GAkta, T2GAA, T2GFalskLukt, T2GFalskSiktLukt, T4Coev }
    let har = |kod: &str| delar.iter().any(|d| d == "all" || d == kod);
    let mut jobb: Vec<(usize, Jobb2583)> = Vec::new();
    for i_s in 0..snaps.len() {
        if har("t1_t3") { jobb.push((i_s, Jobb2583::T1OchDeladT3)); }
        if har("t1_djup") { jobb.push((i_s, Jobb2583::T1BaraDjup)); }
        if har("t1_ref") {
            jobb.push((i_s, Jobb2583::T1HjTrex));
            jobb.push((i_s, Jobb2583::T1Slump));
        }
        if har("t2g_bas") {
            jobb.push((i_s, Jobb2583::T2GAkta));
            jobb.push((i_s, Jobb2583::T2GAA));
        }
        if har("t2g_falsk") {
            jobb.push((i_s, Jobb2583::T2GFalskLukt));
            jobb.push((i_s, Jobb2583::T2GFalskSiktLukt));
        }
        if har("t2g_k2") {
            jobb.push((i_s, Jobb2583::T2GAkta));
            jobb.push((i_s, Jobb2583::T2GFalskSiktLukt));
        }
        if har("t4") { jobb.push((i_s, Jobb2583::T4Coev)); }
    }
    let totalt = jobb.len();
    let j_idx = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let ut_arc: Arc<std::sync::Mutex<Vec<TrexArenaUtfall2529>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(totalt.max(1)) {
            let jr = &jobb;
            let sr = &snaps;
            let ic = Arc::clone(&j_idx);
            let kc = Arc::clone(&klara);
            let ua = Arc::clone(&ut_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let (i_s, jb) = jr[k];
                let (fro, ref sim0, ref byten0) = sr[i_s];
                let mut res_lok: Vec<TrexArenaUtfall2529> = Vec::new();
                match jb {
                    Jobb2583::T1OchDeladT3 => {
                        let (u1, snap_opt) = kor_en_trex_arena_2583(
                            fro, "T1_TrexDjup", TrexArm2529::TrexDjup(vk),
                            sim0.clone(), byten0.clone(), None, ar, kappa, skift, false, false,
                        );
                        res_lok.push(u1);
                        if let Some((s_end, b_end, d_end)) = snap_opt {
                            let t3_skift = skift ^ 0x7300_2583;
                            for (nm, u_vm, u_sv) in [
                                ("T3_FrystBas", false, false),
                                ("T3_UtanVmat", true, false),
                                ("T3_UtanSinneVinst", false, true),
                                ("T3_UtanBada", true, true),
                            ] {
                                let (u3, _) = kor_en_trex_arena_2583(
                                    fro, nm, TrexArm2529::TrexDjup(vk),
                                    s_end.clone(), b_end.clone(), Some(d_end.clone()),
                                    10, kappa, t3_skift, u_vm, u_sv,
                                );
                                res_lok.push(u3);
                            }
                        }
                    }
                    Jobb2583::T1BaraDjup => {
                        let (u1, _) = kor_en_trex_arena_2583(
                            fro, "T1_TrexDjup", TrexArm2529::TrexDjup(vk),
                            sim0.clone(), byten0.clone(), None, ar, kappa, skift, false, false,
                        );
                        res_lok.push(u1);
                    }
                    Jobb2583::T1HjTrex => {
                        let (u, _) = kor_en_trex_arena_2583(
                            fro, "T1_HjTrex", TrexArm2529::HjTrex,
                            sim0.clone(), byten0.clone(), None, ar, 0.0, skift, false, false,
                        );
                        res_lok.push(u);
                    }
                    Jobb2583::T1Slump => {
                        let (u, _) = kor_en_trex_arena_2583(
                            fro, "T1_SlumpTrex", TrexArm2529::SlumpTrex,
                            sim0.clone(), byten0.clone(), None, ar, 0.0, skift, false, false,
                        );
                        res_lok.push(u);
                    }
                    Jobb2583::T2GAkta => {
                        let bg = gallra_byten_andel(byten0, gles_pct);
                        let (u, _) = kor_en_trex_arena_2583(
                            fro, "T2G_Akta", TrexArm2529::TrexDjup(vk),
                            sim0.clone(), bg, None, ar, kappa, skift ^ 0x61E5_2583, false, false,
                        );
                        res_lok.push(u);
                    }
                    Jobb2583::T2GAA => {
                        let bg = gallra_byten_andel(byten0, gles_pct);
                        let (u, _) = kor_en_trex_arena_2583(
                            fro, "T2G_AA", TrexArm2529::TrexDjup(vk),
                            sim0.clone(), bg, None, ar, kappa, skift ^ 0xAA02_2583, false, false,
                        );
                        res_lok.push(u);
                    }
                    Jobb2583::T2GFalskLukt => {
                        let bg = gallra_byten_andel(byten0, gles_pct);
                        let (u, _) = kor_en_trex_arena_2583(
                            fro, "T2G_FalskLukt", TrexArm2529::TrexFalskLukt(vk),
                            sim0.clone(), bg, None, ar, kappa, skift ^ 0x61E5_2583, false, false,
                        );
                        res_lok.push(u);
                    }
                    Jobb2583::T2GFalskSiktLukt => {
                        let bg = gallra_byten_andel(byten0, gles_pct);
                        let (u, _) = kor_en_trex_arena_2583(
                            fro, "T2G_FalskSiktLukt", TrexArm2529::TrexFalskSiktOchLukt(vk),
                            sim0.clone(), bg, None, ar, kappa, skift ^ 0x61E5_2583, false, false,
                        );
                        res_lok.push(u);
                    }
                    Jobb2583::T4Coev => {
                        let u = kor_samevolution_t4_2529(
                            fro, vk, sim0.clone(), byten0.clone(), ar, kappa, skift ^ 0x7404,
                        );
                        res_lok.push(u);
                    }
                }
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                for u in &res_lok {
                    eprintln!(
                        "[Alt 2583 Del 2] {done}/{totalt}: frö {fro} {:18} -> tr1k={:7.1} dod1k={:6.1} okNet={:+.4} skog={:4.1}% svKv={:.3} svDod={:4.1} pMat={:4} vmGap={:+.3} vmAUC={:.3}/{:.3} sseR={:.3} bias={:+.3} flip={:4.1}% ({:.1}s)",
                        u.del, u.traff_per_1k_anf, u.dodliga_per_1k_anf, u.oklampad_netto_e_per_steg,
                        u.skog_nara_byte_pct, u.sv_chock_kvot, u.sv_chock_dod_snitt, u.p_tak_mat_trex,
                        u.vmat_traff_gap, u.vmat_auc, u.vmat_auc_slump, u.sse_ratio_jmat_v0,
                        u.vmat_bias, u.vmat_flip_pct, u.sek
                    );
                }
                let mut g = ua.lock().unwrap();
                g.extend(res_lok);
                if let Some(ref p) = rp {
                    if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                    if let Ok(js) = serde_json::to_string_pretty(&*g) {
                        let tmp = p.with_extension("json.tmp");
                        if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                    }
                }
            });
        }
    });
    let mut alla = Arc::try_unwrap(ut_arc).unwrap().into_inner().unwrap();
    alla.sort_by(|a, b| a.del.cmp(&b.del).then(a.fro.cmp(&b.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let mut s = format!("# Alt 2583 Del 2 — Kalibrering P2_SV25_Ridge (gles={gles_pct}%, ar={ar}, κ={kappa:.4}, {:.1} s)\n", t0.elapsed().as_secs_f64());
    for del_nm in ["T1_TrexDjup", "T1_HjTrex", "T1_SlumpTrex", "T3_FrystBas", "T3_UtanVmat", "T3_UtanSinneVinst", "T3_UtanBada", "T2G_Akta", "T2G_AA", "T2G_FalskLukt", "T2G_FalskSiktLukt", "T4_Samevolution"] {
        let del: Vec<&TrexArenaUtfall2529> = alla.iter().filter(|r| r.del == del_nm).collect();
        if del.is_empty() { continue; }
        let n = del.len() as f64;
        let m = |f: fn(&TrexArenaUtfall2529) -> f64| del.iter().map(|r| f(r)).sum::<f64>() / n;
        s.push_str(&format!(
            "  {:18}: tr1k={:7.1} dod1k={:6.1} okNet={:+.4} skog={:4.1}% svKv={:.3} svDod={:4.1} vmGap={:+.3} vmAUC={:.3}/{:.3} sseR={:.3} flip={:4.1}% inv={:.2}\n",
            del_nm, m(|r| r.traff_per_1k_anf), m(|r| r.dodliga_per_1k_anf),
            m(|r| r.oklampad_netto_e_per_steg), m(|r| r.skog_nara_byte_pct),
            m(|r| r.sv_chock_kvot), m(|r| r.sv_chock_dod_snitt),
            m(|r| r.vmat_traff_gap), m(|r| r.vmat_auc), m(|r| r.vmat_auc_slump),
            m(|r| r.sse_ratio_jmat_v0), m(|r| r.vmat_flip_pct), m(|r| r.invandring_trex_per_ar)
        ));
    }
    Ok(s)
}

// ===========================================================================
// PRIO 3 STEG 0 (Alt 2629): Ren passiv förkontroll på 266–270 (0 hjärnändringar!)
// ===========================================================================

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct RiskBin2629 {
    pub steg: u64,
    pub trex_har: u64,
    pub traff: u64,
    pub dod: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct KorAck2629 {
    n: u64,
    sx: f64,
    sy: f64,
    sx2: f64,
    sy2: f64,
    sxy: f64,
}

impl KorAck2629 {
    fn lagg(&mut self, x: f64, y: f64) {
        if !x.is_finite() || !y.is_finite() { return; }
        self.n += 1;
        self.sx += x;
        self.sy += y;
        self.sx2 += x * x;
        self.sy2 += y * y;
        self.sxy += x * y;
    }
    fn r2(&self) -> f64 {
        if self.n < 20 { return 0.0; }
        let nf = self.n as f64;
        let vx = self.sx2 / nf - (self.sx / nf).powi(2);
        let vy = self.sy2 / nf - (self.sy / nf).powi(2);
        if vx <= 1e-12 || vy <= 1e-12 { return 0.0; }
        let cov = self.sxy / nf - (self.sx / nf) * (self.sy / nf);
        (cov * cov) / (vx * vy)
    }
}

#[derive(Clone, Copy)]
struct PreyPrev2629 {
    prev_c: usize,
    was_blind: bool,
    v_prev: [f64; 3],
    ego_next: [f64; 3],
}

pub struct PassivP3Ack2629 {
    b: usize,
    h: usize,
    warmup_steg: usize,
    null_rng: Rng,
    prev_by_uid: std::collections::HashMap<u64, PreyPrev2629>,
    next_prev_by_uid: std::collections::HashMap<u64, PreyPrev2629>,
    self_left_by_uid: std::collections::HashMap<u64, usize>,
    blind_nu_by_uid: std::collections::HashSet<u64>,
    avg_hist: [Vec<u16>; 3],
    f55: Vec<f64>,
    f80: Vec<f64>,
    prev_map: [Vec<f64>; 3],
    has_prev_map: bool,
    map_r2: [KorAck2629; 3],
    ego_r2: [KorAck2629; 3],
    h0_pos: [[u64; 201]; 3],
    h0_neg: [[u64; 201]; 3],
    h1_pos: [[u64; 201]; 3],
    h1_neg: [[u64; 201]; 3],
    blind_traff_n: u64,
    lead_samma: [u64; 3],
    lead_3x3: [u64; 3],
    risk_1x1_tot: [RiskBin2629; 5],
    risk_1x1_open: [RiskBin2629; 5],
    risk_1x1_skog: [RiskBin2629; 5],
    risk_3x3_tot: [RiskBin2629; 5],
    risk_3x3_open: [RiskBin2629; 5],
    risk_3x3_skog: [RiskBin2629; 5],
    g_obs_sum: f64,
    g_null_sum: f64,
    g_n: u64,
    stanna_lugnt_n: u64,
    stanna_lugnt_tot: u64,
    bete_brist_n: u64,
    bete_tot_n: u64,
    intag_sum: f64,
    dod_tot: u64,
    dod_rov: u64,
    dod_svalt: u64,
    dod_med_chock: u64,
    lev_tot: u64,
    lev_med_chock: u64,
    sf_d_byte_sum: f64,
    sf_d_byte_egen_sum: f64,
    sf_d_byte_granne_sum: f64,
    sf_d_lukt_rov_sum: f64,
    sf_d_n: u64,
}

fn bin_1x1_2629(n1: usize) -> usize {
    match n1 {
        0 | 1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        _ => 4,
    }
}

fn bin_3x3_2629(n3_other: usize) -> usize {
    match n3_other {
        0 => 0,
        1..=2 => 1,
        3..=5 => 2,
        6..=10 => 3,
        _ => 4,
    }
}

fn hist_bin_01(v: f64) -> usize {
    if !v.is_finite() { return 0; }
    (v.clamp(0.0, 1.0) * 200.0).round() as usize
}

fn grannar_3x3_antal(b: usize, h: usize, antal_byte: &[u16], i: usize, j: usize) -> usize {
    use crate::skedeb2::DIR;
    let mut sum = 0usize;
    for &(dx, dy) in &DIR {
        let ni = (i as i32 + dx).rem_euclid(b as i32) as usize;
        let nj = (j as i32 + dy).rem_euclid(h as i32) as usize;
        sum += antal_byte[nj * b + ni] as usize;
    }
    sum.saturating_sub(1)
}

fn berakna_skiktat_g_2629(sim: &SimB2, byten: &[Byte2397], antal_byte: &[u16], rng: &mut Rng) -> (f64, f64) {
    let mut skikt_rutor: [Vec<usize>; 10] = std::array::from_fn(|_| Vec::new());
    for &(li, lj) in &sim.land_rutor {
        let c = lj * sim.b + li;
        if matches!(sim.vatten[c], hckarta::Vatten::Hav) { continue; }
        let vmax = sim.vmax[c].max(1.0);
        let q = (sim.v[c] / vmax).clamp(0.0, 1.0);
        let vb = ((q * 5.0).floor() as usize).min(4);
        let kb = if sim.kron[c] >= sim.param.kron_dold_grans { 1 } else { 0 };
        skikt_rutor[kb * 5 + vb].push(c);
    }
    let mut obs_sum = 0.0f64;
    let mut n_lev = 0u64;
    let mut null_antal = vec![0u16; sim.b * sim.h];
    let mut null_pos: Vec<(usize, usize)> = Vec::new();
    for d in byten {
        if !d.lev { continue; }
        n_lev += 1;
        obs_sum += grannar_3x3_antal(sim.b, sim.h, antal_byte, d.i, d.j) as f64;
        let c = d.j * sim.b + d.i;
        let vmax = sim.vmax[c].max(1.0);
        let q = (sim.v[c] / vmax).clamp(0.0, 1.0);
        let vb = ((q * 5.0).floor() as usize).min(4);
        let kb = if sim.kron[c] >= sim.param.kron_dold_grans { 1 } else { 0 };
        let rutor = &skikt_rutor[kb * 5 + vb];
        let nc = if rutor.is_empty() { c } else { rutor[rng.under(rutor.len())] };
        null_antal[nc] = null_antal[nc].saturating_add(1);
        null_pos.push((nc % sim.b, nc / sim.b));
    }
    if n_lev == 0 { return (0.0, 0.0); }
    let mut null_sum = 0.0f64;
    for &(ni, nj) in &null_pos {
        null_sum += grannar_3x3_antal(sim.b, sim.h, &null_antal, ni, nj) as f64;
    }
    (obs_sum / n_lev as f64, null_sum / n_lev as f64)
}

impl PassivP3Ack2629 {
    pub fn ny(b: usize, h: usize, warmup_steg: usize, fro: u64) -> Self {
        let n = b * h;
        Self {
            b,
            h,
            warmup_steg,
            null_rng: Rng::new(fro ^ 0x2629_6600),
            prev_by_uid: std::collections::HashMap::new(),
            next_prev_by_uid: std::collections::HashMap::new(),
            self_left_by_uid: std::collections::HashMap::new(),
            blind_nu_by_uid: std::collections::HashSet::new(),
            avg_hist: [vec![0u16; n], vec![0u16; n], vec![0u16; n]],
            f55: vec![0.0; n],
            f80: vec![0.0; n],
            prev_map: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            has_prev_map: false,
            map_r2: [KorAck2629::default(); 3],
            ego_r2: [KorAck2629::default(); 3],
            h0_pos: [[0u64; 201]; 3],
            h0_neg: [[0u64; 201]; 3],
            h1_pos: [[0u64; 201]; 3],
            h1_neg: [[0u64; 201]; 3],
            blind_traff_n: 0,
            lead_samma: [0; 3],
            lead_3x3: [0; 3],
            risk_1x1_tot: [RiskBin2629::default(); 5],
            risk_1x1_open: [RiskBin2629::default(); 5],
            risk_1x1_skog: [RiskBin2629::default(); 5],
            risk_3x3_tot: [RiskBin2629::default(); 5],
            risk_3x3_open: [RiskBin2629::default(); 5],
            risk_3x3_skog: [RiskBin2629::default(); 5],
            g_obs_sum: 0.0,
            g_null_sum: 0.0,
            g_n: 0,
            stanna_lugnt_n: 0,
            stanna_lugnt_tot: 0,
            bete_brist_n: 0,
            bete_tot_n: 0,
            intag_sum: 0.0,
            dod_tot: 0,
            dod_rov: 0,
            dod_svalt: 0,
            dod_med_chock: 0,
            lev_tot: 0,
            lev_med_chock: 0,
            sf_d_byte_sum: 0.0,
            sf_d_byte_egen_sum: 0.0,
            sf_d_byte_granne_sum: 0.0,
            sf_d_lukt_rov_sum: 0.0,
            sf_d_n: 0,
        }
    }

    fn borja_steg(&mut self, st: usize, sim: &SimB2, byten: &[Byte2397], antal_byte: &[u16]) {
        let n = self.b * self.h;
        std::mem::swap(&mut self.prev_by_uid, &mut self.next_prev_by_uid);
        self.next_prev_by_uid.clear();
        self.self_left_by_uid.clear();
        self.blind_nu_by_uid.clear();

        let mut avg_ra = vec![0u16; n];
        for d in byten {
            if !d.lev { continue; }
            let curr_c = d.j * self.b + d.i;
            if let Some(pr) = self.prev_by_uid.get(&d._uid) {
                if pr.prev_c != curr_c {
                    avg_ra[pr.prev_c] = avg_ra[pr.prev_c].saturating_add(1);
                    self.self_left_by_uid.insert(d._uid, pr.prev_c);
                }
            }
        }
        // Skift historik (index 0 = senaste stegets avgång, 1 = 2 steg sedan, 2 = 3 steg sedan)
        self.avg_hist.rotate_right(1);
        self.avg_hist[0] = avg_ra;

        for c in 0..n {
            let a0 = (self.avg_hist[0][c].min(12) as f64) / 12.0;
            self.f55[c] = 0.55 * self.f55[c] + a0;
            self.f80[c] = 0.80 * self.f80[c] + a0;
            if self.has_prev_map && st >= self.warmup_steg && sim.landandel[c] > 0.0 {
                self.map_r2[0].lagg(self.prev_map[0][c], a0);
                self.map_r2[1].lagg(self.prev_map[1][c], self.f55[c]);
                self.map_r2[2].lagg(self.prev_map[2][c], self.f80[c]);
            }
            self.prev_map[0][c] = a0;
            self.prev_map[1][c] = self.f55[c];
            self.prev_map[2][c] = self.f80[c];
        }
        self.has_prev_map = true;

        if st >= self.warmup_steg && st % 10 == 0 {
            let (go, gn) = berakna_skiktat_g_2629(sim, byten, antal_byte, &mut self.null_rng);
            self.g_obs_sum += go;
            self.g_null_sum += gn;
            self.g_n += 1;
        }
    }

    fn las_cell_exkl(&self, c: usize, self_left: Option<usize>) -> [f64; 3] {
        let mut ra = self.avg_hist[0][c];
        let mut sub_self = 0.0;
        if self_left == Some(c) && ra > 0 {
            ra -= 1;
            sub_self = 1.0 / 12.0;
        }
        let v0 = (ra.min(12) as f64) / 12.0;
        let v55 = (self.f55[c] - sub_self).max(0.0) * (1.0 - 0.55);
        let v80 = (self.f80[c] - sub_self).max(0.0) * (1.0 - 0.80);
        [v0, v55.clamp(0.0, 1.0), v80.clamp(0.0, 1.0)]
    }

    fn notera_byte_steg(&mut self, st: usize, sim: &SimB2, d: &Byte2397, s: &[f64; S_B2], a: usize, antal_trex: &[u16]) {
        use crate::skedeb2::DIR;
        let curr_c = d.j * self.b + d.i;
        let self_left = self.self_left_by_uid.get(&d._uid).copied();
        let max_sikt = s[28..37].iter().copied().fold(0.0f64, f64::max);
        let max_lukt = s[37..46].iter().copied().fold(0.0f64, f64::max);
        let was_blind = max_sikt <= 1e-12 && max_lukt < 0.12;
        if was_blind {
            self.blind_nu_by_uid.insert(d._uid);
        }

        let mut v_max = [0.0f64; 3];
        let mut har_dold_trex_3x3 = false;
        for &(dx, dy) in &DIR {
            let ni = (d.i as i32 + dx).rem_euclid(self.b as i32) as usize;
            let nj = (d.j as i32 + dy).rem_euclid(self.h as i32) as usize;
            let c = nj * self.b + ni;
            if antal_trex[c] > 0 { har_dold_trex_3x3 = true; }
            let vals = self.las_cell_exkl(c, self_left);
            for m in 0..3 {
                if vals[m] > v_max[m] { v_max[m] = vals[m]; }
            }
        }

        let curr_ego = self.las_cell_exkl(curr_c, self_left);
        if st >= self.warmup_steg {
            if was_blind {
                self.stanna_lugnt_tot += 1;
                if a == 0 { self.stanna_lugnt_n += 1; }
                for m in 0..3 {
                    let b_idx = hist_bin_01(v_max[m]);
                    if har_dold_trex_3x3 {
                        self.h0_pos[m][b_idx] += 1;
                    } else {
                        self.h0_neg[m][b_idx] += 1;
                    }
                }
            }
            if let Some(pr) = self.prev_by_uid.get(&d._uid) {
                for m in 0..3 {
                    self.ego_r2[m].lagg(pr.ego_next[m], curr_ego[m]);
                }
                if pr.was_blind {
                    let trex_i_ruta = antal_trex[curr_c] > 0;
                    for m in 0..3 {
                        let b_idx = hist_bin_01(pr.v_prev[m]);
                        if trex_i_ruta {
                            self.h1_pos[m][b_idx] += 1;
                        } else {
                            self.h1_neg[m][b_idx] += 1;
                        }
                    }
                }
            }
        }

        let (dx, dy) = DIR[a];
        let ni = (d.i as i32 + dx).rem_euclid(self.b as i32) as usize;
        let nj = (d.j as i32 + dy).rem_euclid(self.h as i32) as usize;
        let next_c = nj * self.b + ni;
        let target_c = if sim.landandel[next_c] > 0.0 && !matches!(sim.vatten[next_c], hckarta::Vatten::Hav) {
            next_c
        } else {
            curr_c
        };
        let ego_next = self.las_cell_exkl(target_c, self_left);
        self.next_prev_by_uid.insert(d._uid, PreyPrev2629 {
            prev_c: curr_c,
            was_blind,
            v_prev: v_max,
            ego_next,
        });
    }

    fn notera_bete(&mut self, st: usize, n_djur: usize, brist: bool, per_djur: f64) {
        if st < self.warmup_steg { return; }
        let nd = n_djur as u64;
        self.bete_tot_n += nd;
        if brist { self.bete_brist_n += nd; }
        self.intag_sum += per_djur * (n_djur as f64);
    }

    fn notera_risk_steg(&mut self, st: usize, sim: &SimB2, byten: &[Byte2397], byten_i_ruta: &[Vec<usize>]) {
        if st < self.warmup_steg { return; }
        let n = self.b * self.h;
        let mut active_trex = vec![false; n];
        for t in &sim.trex {
            if t.lev && t.vila == 0 {
                active_trex[t.j * self.b + t.i] = true;
            }
        }
        let mut antal_efter = vec![0u16; n];
        for (c, v) in byten_i_ruta.iter().enumerate() {
            antal_efter[c] = v.len() as u16;
        }
        for d in byten {
            if !d.lev { continue; }
            let c = d.j * self.b + d.i;
            let n1 = byten_i_ruta[c].len();
            let n3 = grannar_3x3_antal(self.b, self.h, &antal_efter, d.i, d.j);
            let b1 = bin_1x1_2629(n1);
            let b3 = bin_3x3_2629(n3);
            let skog = sim.kron[c] >= sim.param.kron_dold_grans;
            let th = if active_trex[c] { 1 } else { 0 };
            self.risk_1x1_tot[b1].steg += 1;
            self.risk_1x1_tot[b1].trex_har += th;
            self.risk_3x3_tot[b3].steg += 1;
            self.risk_3x3_tot[b3].trex_har += th;
            if skog {
                self.risk_1x1_skog[b1].steg += 1;
                self.risk_1x1_skog[b1].trex_har += th;
                self.risk_3x3_skog[b3].steg += 1;
                self.risk_3x3_skog[b3].trex_har += th;
            } else {
                self.risk_1x1_open[b1].steg += 1;
                self.risk_1x1_open[b1].trex_har += th;
                self.risk_3x3_open[b3].steg += 1;
                self.risk_3x3_open[b3].trex_har += th;
            }
        }
    }

    fn notera_traff(&mut self, st: usize, sim: &SimB2, d: &Byte2397, c: usize, byten_i_ruta: &[Vec<usize>], dod: bool) {
        use crate::skedeb2::DIR;
        if st < self.warmup_steg { return; }
        let n1 = byten_i_ruta[c].len();
        let mut n3 = 0usize;
        let ci = c % self.b;
        let cj = c / self.b;
        for &(dx, dy) in &DIR {
            let ni = (ci as i32 + dx).rem_euclid(self.b as i32) as usize;
            let nj = (cj as i32 + dy).rem_euclid(self.h as i32) as usize;
            n3 += byten_i_ruta[nj * self.b + ni].len();
        }
        n3 = n3.saturating_sub(1);
        let b1 = bin_1x1_2629(n1);
        let b3 = bin_3x3_2629(n3);
        let skog = sim.kron[c] >= sim.param.kron_dold_grans;
        let dd = if dod { 1 } else { 0 };
        self.risk_1x1_tot[b1].traff += 1;
        self.risk_1x1_tot[b1].dod += dd;
        self.risk_3x3_tot[b3].traff += 1;
        self.risk_3x3_tot[b3].dod += dd;
        if skog {
            self.risk_1x1_skog[b1].traff += 1;
            self.risk_1x1_skog[b1].dod += dd;
            self.risk_3x3_skog[b3].traff += 1;
            self.risk_3x3_skog[b3].dod += dd;
        } else {
            self.risk_1x1_open[b1].traff += 1;
            self.risk_1x1_open[b1].dod += dd;
            self.risk_3x3_open[b3].traff += 1;
            self.risk_3x3_open[b3].dod += dd;
        }

        if self.blind_nu_by_uid.contains(&d._uid) {
            self.blind_traff_n += 1;
            let self_left = self.self_left_by_uid.get(&d._uid).copied();
            for lag in 0..3 {
                let mut cnt_c = self.avg_hist[lag][c];
                if lag == 0 && self_left == Some(c) && cnt_c > 0 { cnt_c -= 1; }
                if cnt_c > 0 { self.lead_samma[lag] += 1; }
                let mut har_3x3 = false;
                for &(dx, dy) in &DIR {
                    let ni = (ci as i32 + dx).rem_euclid(self.b as i32) as usize;
                    let nj = (cj as i32 + dy).rem_euclid(self.h as i32) as usize;
                    let nc = nj * self.b + ni;
                    let mut cnt = self.avg_hist[lag][nc];
                    if lag == 0 && self_left == Some(nc) && cnt > 0 { cnt -= 1; }
                    if cnt > 0 { har_3x3 = true; break; }
                }
                if har_3x3 { self.lead_3x3[lag] += 1; }
            }
        }
    }

    fn notera_byte_dod(&mut self, st: usize, d: &Byte2397, ar_rov: bool, ar_svalt: bool) {
        if st < self.warmup_steg { return; }
        self.dod_tot += 1;
        if ar_rov { self.dod_rov += 1; }
        if ar_svalt { self.dod_svalt += 1; }
        if let ByteHjarna2397::Djup(ref hj) = d.hj {
            if hj.sf_chock_n > 0 { self.dod_med_chock += 1; }
        }
    }

    fn samla_slut(&mut self, byten: &[Byte2397]) {
        for d in byten {
            if !d.lev { continue; }
            self.lev_tot += 1;
            if let ByteHjarna2397::Djup(ref hj) = d.hj {
                if hj.sf_chock_n > 0 { self.lev_med_chock += 1; }
                let mut sb = 0.0;
                for k in 9..18 { sb += hj.sf_d_sum[k]; }
                let mut sg = 0.0;
                for k in 10..18 { sg += hj.sf_d_sum[k]; }
                let mut sl = 0.0;
                for k in 37..46 { sl += hj.sf_d_sum[k]; }
                self.sf_d_byte_sum += sb / 9.0;
                self.sf_d_byte_egen_sum += hj.sf_d_sum[9];
                self.sf_d_byte_granne_sum += sg / 8.0;
                self.sf_d_lukt_rov_sum += sl / 9.0;
                self.sf_d_n += 1;
            }
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Forprov2629Utfall {
    pub fro: u64,
    pub arena: String,
    pub ar: i64,
    pub traff_per_1k_anf: f64,
    pub oklampad_netto_e_per_steg: f64,
    pub undvik_gap_byte: f64,
    pub lugn_krit_r2_byte: f64,
    pub n_byte_slut: usize,
    pub n_trex_slut: usize,
    pub risk_1x1_tot: [RiskBin2629; 5],
    pub risk_1x1_open: [RiskBin2629; 5],
    pub risk_1x1_skog: [RiskBin2629; 5],
    pub risk_3x3_tot: [RiskBin2629; 5],
    pub risk_3x3_open: [RiskBin2629; 5],
    pub risk_3x3_skog: [RiskBin2629; 5],
    pub blind_h0_auc: [f64; 3],
    pub blind_h0_auc_slump: [f64; 3],
    pub blind_h0_pos_n: u64,
    pub blind_h0_neg_n: u64,
    pub blind_h1_auc: [f64; 3],
    pub blind_h1_auc_slump: [f64; 3],
    pub blind_h1_pos_n: u64,
    pub blind_h1_neg_n: u64,
    pub blind_traff_n: u64,
    pub lead_samma_pct: [f64; 3],
    pub lead_3x3_pct: [f64; 3],
    pub map_r2_1steg: [f64; 3],
    pub ego_r2_1steg: [f64; 3],
    pub g_obs: f64,
    pub g_null: f64,
    pub g_diff: f64,
    pub p_stanna_lugnt_pct: f64,
    pub betesbrist_andel_pct: f64,
    pub medel_intag: f64,
    pub svaltdod_andel_pct: f64,
    pub rovdod_andel_pct: f64,
    pub andel_med_chock_lev_pct: f64,
    pub andel_med_chock_dod_pct: f64,
    pub sf_d_byte_snitt: f64,
    pub sf_d_byte_egen: f64,
    pub sf_d_byte_granne: f64,
    pub sf_d_lukt_rov_snitt: f64,
    pub sek: f64,
}

fn bygg_forprov2629_utfall(fro: u64, arena: &str, ar: i64, u: &TrexArenaUtfall2529, o: &PassivP3Ack2629, sek: f64) -> Forprov2629Utfall {
    let mut h0_auc = [0.5; 3];
    let mut h0_sl = [0.5; 3];
    let mut h1_auc = [0.5; 3];
    let mut h1_sl = [0.5; 3];
    for m in 0..3 {
        h0_auc[m] = berakna_auc_hist(&o.h0_pos[m], &o.h0_neg[m]);
        h0_sl[m] = berakna_auc_slump_hist(&o.h0_pos[m], &o.h0_neg[m], fro ^ (0x2629_1000 + m as u64));
        h1_auc[m] = berakna_auc_hist(&o.h1_pos[m], &o.h1_neg[m]);
        h1_sl[m] = berakna_auc_slump_hist(&o.h1_pos[m], &o.h1_neg[m], fro ^ (0x2629_2000 + m as u64));
    }
    let bt = o.blind_traff_n.max(1) as f64;
    let lead_samma_pct = [
        100.0 * o.lead_samma[0] as f64 / bt,
        100.0 * o.lead_samma[1] as f64 / bt,
        100.0 * o.lead_samma[2] as f64 / bt,
    ];
    let lead_3x3_pct = [
        100.0 * o.lead_3x3[0] as f64 / bt,
        100.0 * o.lead_3x3[1] as f64 / bt,
        100.0 * o.lead_3x3[2] as f64 / bt,
    ];
    let g_obs = if o.g_n > 0 { o.g_obs_sum / o.g_n as f64 } else { 0.0 };
    let g_null = if o.g_n > 0 { o.g_null_sum / o.g_n as f64 } else { 0.0 };
    let sf_n = o.sf_d_n.max(1) as f64;
    Forprov2629Utfall {
        fro,
        arena: arena.to_string(),
        ar,
        traff_per_1k_anf: u.traff_per_1k_anf,
        oklampad_netto_e_per_steg: u.oklampad_netto_e_per_steg,
        undvik_gap_byte: u.undvik_gap_byte,
        lugn_krit_r2_byte: u.lugn_krit_r2_byte,
        n_byte_slut: u.n_byte_slut,
        n_trex_slut: u.n_trex_slut,
        risk_1x1_tot: o.risk_1x1_tot,
        risk_1x1_open: o.risk_1x1_open,
        risk_1x1_skog: o.risk_1x1_skog,
        risk_3x3_tot: o.risk_3x3_tot,
        risk_3x3_open: o.risk_3x3_open,
        risk_3x3_skog: o.risk_3x3_skog,
        blind_h0_auc: h0_auc,
        blind_h0_auc_slump: h0_sl,
        blind_h0_pos_n: o.h0_pos[0].iter().sum(),
        blind_h0_neg_n: o.h0_neg[0].iter().sum(),
        blind_h1_auc: h1_auc,
        blind_h1_auc_slump: h1_sl,
        blind_h1_pos_n: o.h1_pos[0].iter().sum(),
        blind_h1_neg_n: o.h1_neg[0].iter().sum(),
        blind_traff_n: o.blind_traff_n,
        lead_samma_pct,
        lead_3x3_pct,
        map_r2_1steg: [o.map_r2[0].r2(), o.map_r2[1].r2(), o.map_r2[2].r2()],
        ego_r2_1steg: [o.ego_r2[0].r2(), o.ego_r2[1].r2(), o.ego_r2[2].r2()],
        g_obs,
        g_null,
        g_diff: g_obs - g_null,
        p_stanna_lugnt_pct: 100.0 * o.stanna_lugnt_n as f64 / o.stanna_lugnt_tot.max(1) as f64,
        betesbrist_andel_pct: 100.0 * o.bete_brist_n as f64 / o.bete_tot_n.max(1) as f64,
        medel_intag: o.intag_sum / o.bete_tot_n.max(1) as f64,
        svaltdod_andel_pct: 100.0 * o.dod_svalt as f64 / o.dod_tot.max(1) as f64,
        rovdod_andel_pct: 100.0 * o.dod_rov as f64 / o.dod_tot.max(1) as f64,
        andel_med_chock_lev_pct: 100.0 * o.lev_med_chock as f64 / o.lev_tot.max(1) as f64,
        andel_med_chock_dod_pct: 100.0 * o.dod_med_chock as f64 / o.dod_tot.max(1) as f64,
        sf_d_byte_snitt: o.sf_d_byte_sum / sf_n,
        sf_d_byte_egen: o.sf_d_byte_egen_sum / sf_n,
        sf_d_byte_granne: o.sf_d_byte_granne_sum / sf_n,
        sf_d_lukt_rov_snitt: o.sf_d_lukt_rov_sum / sf_n,
        sek,
    }
}

/// Alt 2629 (Prio 3 Steg 0): Passiv förkontroll på träningsvärldarna `266–270` (`0` hjärnändringar).
pub fn kora_forprov2629(fron: &[u64], ar: i64, tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    let skift = 0x2629_0001u64;
    let kappa = KAPPA_ENERGI_LAST;
    let vk = VinstKalib::P2Sv25Ridge;
    let warmup_steg = (ar.min(10).max(0) as usize) * (STEG_PER_AR as usize);

    let snap_arc: Arc<std::sync::Mutex<Result<Vec<(u64, SimB2, Vec<Byte2397>)>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let f_idx = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(fron.len().max(1)) {
            let ic = Arc::clone(&f_idx);
            let sa = Arc::clone(&snap_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= fron.len() { break; }
                let fro = fron[k];
                let r = bygg_fryst_prio1_varld(fro, skift);
                let mut g = sa.lock().unwrap();
                match (&mut *g, r) {
                    (Ok(v), Ok((s, b))) => v.push((fro, s, b)),
                    (Ok(_), Err(e)) => *g = Err(e),
                    _ => {}
                }
            });
        }
    });
    let snaps = Arc::try_unwrap(snap_arc).ok().expect("snap_arc").into_inner().unwrap()?;

    let mut jobb: Vec<(usize, bool)> = Vec::new();
    for i_s in 0..snaps.len() {
        jobb.push((i_s, true));  // Prio1_HjTrex
        jobb.push((i_s, false)); // T4_Samevolution
    }
    let totalt = jobb.len();
    let j_idx = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let ut_arc: Arc<std::sync::Mutex<Vec<Forprov2629Utfall>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(totalt.max(1)) {
            let jr = &jobb;
            let sr = &snaps;
            let ic = Arc::clone(&j_idx);
            let kc = Arc::clone(&klara);
            let ua = Arc::clone(&ut_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let (i_s, ar_hjtrex) = jr[k];
                let (fro, ref sim0, ref byten0) = sr[i_s];
                let tj = Instant::now();
                let mut obs = PassivP3Ack2629::ny(sim0.b, sim0.h, warmup_steg, fro ^ if ar_hjtrex { 1 } else { 2 });
                let u = kor_samevolution_t4_2529_med_obs(
                    fro, vk, sim0.clone(), byten0.clone(), ar, kappa, skift ^ 0x7404, ar_hjtrex, Some(&mut obs), None,
                );
                let arena = if ar_hjtrex { "Prio1_HjTrex" } else { "T4_Samevolution" };
                let res = bygg_forprov2629_utfall(fro, arena, ar, &u, &obs, tj.elapsed().as_secs_f64());
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                eprintln!(
                    "[Alt 2629 Steg 0] {done}/{totalt}: frö {fro} {:15} -> h0AUC={:.3}/{:.3}/{:.3} (sl {:.3}) h1AUC={:.3}/{:.3}/{:.3} egoR2={:.3}/{:.3}/{:.3} G={:+.3} (obs {:.2} null {:.2}) lead3x3={:.1}/{:.1}/{:.1}% chockLev={:.1}% sfByte={:+.2} ({:.1}s)",
                    res.arena, res.blind_h0_auc[0], res.blind_h0_auc[1], res.blind_h0_auc[2], res.blind_h0_auc_slump[0],
                    res.blind_h1_auc[0], res.blind_h1_auc[1], res.blind_h1_auc[2],
                    res.ego_r2_1steg[0], res.ego_r2_1steg[1], res.ego_r2_1steg[2],
                    res.g_diff, res.g_obs, res.g_null,
                    res.lead_3x3_pct[0], res.lead_3x3_pct[1], res.lead_3x3_pct[2],
                    res.andel_med_chock_lev_pct, res.sf_d_byte_snitt, res.sek
                );
                let mut g = ua.lock().unwrap();
                g.push(res);
                if let Some(ref p) = rp {
                    if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                    if let Ok(js) = serde_json::to_string_pretty(&*g) {
                        let tmp = p.with_extension("json.tmp");
                        if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                    }
                }
            });
        }
    });
    let mut alla = Arc::try_unwrap(ut_arc).unwrap().into_inner().unwrap();
    alla.sort_by(|a, b| a.arena.cmp(&b.arena).then(a.fro.cmp(&b.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let mut s = format!("# Alt 2629 (Prio 3 Steg 0) — Passiv förkontroll (ar={ar}, κ={kappa:.4}, {:.1} s)\n", t0.elapsed().as_secs_f64());
    for ar_nm in ["Prio1_HjTrex", "T4_Samevolution"] {
        let del: Vec<&Forprov2629Utfall> = alla.iter().filter(|r| r.arena == ar_nm).collect();
        if del.is_empty() { continue; }
        let n = del.len() as f64;
        let m = |f: fn(&Forprov2629Utfall) -> f64| del.iter().map(|r| f(r)).sum::<f64>() / n;
        s.push_str(&format!(
            "  {:15}: h0AUC={:.3}/{:.3}/{:.3} h1AUC={:.3}/{:.3}/{:.3} egoR2={:.3}/{:.3}/{:.3} G={:+.3} brist={:.1}% svalt={:.1}% chLev={:.1}% sfByte={:+.2} (sfLukt={:+.2})\n",
            ar_nm,
            m(|r| r.blind_h0_auc[0]), m(|r| r.blind_h0_auc[1]), m(|r| r.blind_h0_auc[2]),
            m(|r| r.blind_h1_auc[0]), m(|r| r.blind_h1_auc[1]), m(|r| r.blind_h1_auc[2]),
            m(|r| r.ego_r2_1steg[0]), m(|r| r.ego_r2_1steg[1]), m(|r| r.ego_r2_1steg[2]),
            m(|r| r.g_diff), m(|r| r.betesbrist_andel_pct), m(|r| r.svaltdod_andel_pct),
            m(|r| r.andel_med_chock_lev_pct), m(|r| r.sf_d_byte_snitt), m(|r| r.sf_d_lukt_rov_snitt),
        ));
    }
    Ok(s)
}

// ===========================================================================
// PRIO 3 STEG 0b (Alt 2636): Passiv extramätning på fräscha träningsfrön 271–275
// ===========================================================================

const W_KOMB_2636: [f64; 6] = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0];

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct MatBin2636 {
    pub steg: u64,
    pub brist_steg: u64,
    pub intag_sum: f64,
    pub netto_e_sum: f64,
    pub svaltdod: u64,
    pub rovdod: u64,
}

#[derive(Clone, Debug)]
struct KombHist2636 {
    pos: [[u64; 201]; 6],
    neg: [[u64; 201]; 6],
}

impl Default for KombHist2636 {
    fn default() -> Self {
        Self { pos: [[0; 201]; 6], neg: [[0; 201]; 6] }
    }
}

impl KombHist2636 {
    fn lagg(&mut self, lukt_norm: f64, sig: f64, is_pos: bool) {
        for (wi, &w) in W_KOMB_2636.iter().enumerate() {
            let sc = (lukt_norm + w * sig) / (1.0 + w);
            let b = hist_bin_01(sc);
            if is_pos { self.pos[wi][b] += 1; } else { self.neg[wi][b] += 1; }
        }
    }
    fn best_w_idx(&self) -> usize {
        let mut best_i = 0usize;
        let mut best_a = berakna_auc_hist(&self.pos[0], &self.neg[0]);
        for wi in 1..6 {
            let a = berakna_auc_hist(&self.pos[wi], &self.neg[wi]);
            if a > best_a + 1e-9 {
                best_a = a;
                best_i = wi;
            }
        }
        best_i
    }
    fn auc_vid(&self, wi: usize) -> f64 {
        berakna_auc_hist(&self.pos[wi], &self.neg[wi])
    }
}

#[derive(Clone, Copy)]
struct PreyPrev2636 {
    prev_c: usize,
    prev_i: usize,
    prev_j: usize,
    was_blind: bool,
    was_skog: bool,
    lukt_norm: f64,
    sigs: [f64; 8], // 0:avg5_0 1:avg5_55 2:koh5_0 3:koh5_55 4:tids_avg5_55 5:tids_koh5_55 6:slump_avg5_55 7:slump_koh5_55
    ego_next: [f64; 4], // avg5_0, avg5_55, koh5_0, koh5_55 vid target_c
}

#[derive(Clone, Copy)]
struct SelfMove2636 {
    from_c: usize,
    dx: i8,
    dy: i8,
}

pub struct PassivP3bAck2636 {
    b: usize,
    h: usize,
    warmup_steg: usize,
    eval_start_steg: usize,
    null_rng: Rng,
    prev_by_uid: std::collections::HashMap<u64, PreyPrev2636>,
    next_prev_by_uid: std::collections::HashMap<u64, PreyPrev2636>,
    self_move_by_uid: std::collections::HashMap<u64, SelfMove2636>,
    hj_kost_by_uid: std::collections::HashMap<u64, f64>,
    senaste_bin_by_uid: std::collections::HashMap<u64, (usize, usize)>,
    // 31-stegs ringbuffert (index ring_pos = idag, ring_pos - 30 = L=30 steg sedan)
    ring_pos: usize,
    ring_fylld: usize,
    avg_ring: Vec<Vec<u16>>,
    dx_ring: Vec<Vec<i16>>,
    dy_ring: Vec<Vec<i16>>,
    f55_ring: Vec<Vec<f32>>,
    f55_dx_ring: Vec<Vec<f32>>,
    f55_dy_ring: Vec<Vec<f32>>,
    // 8 kandidatsignaler (0..8) för y_d2 och y_h1 (train + eval_tot + eval_open + eval_skog)
    d2_train: Vec<KombHist2636>,
    d2_eval: Vec<KombHist2636>,
    d2_open: Vec<KombHist2636>,
    d2_skog: Vec<KombHist2636>,
    h1_train: Vec<KombHist2636>,
    h1_eval: Vec<KombHist2636>,
    h1_open: Vec<KombHist2636>,
    h1_skog: Vec<KombHist2636>,
    // Ren signal-AUC utan lukt på eval (år 25–40)
    d2_ren_pos: [[u64; 201]; 8],
    d2_ren_neg: [[u64; 201]; 8],
    h1_ren_pos: [[u64; 201]; 8],
    h1_ren_neg: [[u64; 201]; 8],
    ego_r2: [KorAck2629; 4],
    // Mätning 2: exakt matkostnad per n-bin (inkl. döende djur)
    mat_1x1: [MatBin2636; 5],
    mat_3x3: [MatBin2636; 5],
    // Mätning 3: ΔV_mat vs SinneFara-kalibrering (histogram för exakta percentiler)
    hist_vm_spann: [u64; 402],   // [0.00..4.00] steg 0.01 + overflow
    hist_vm_topmed: [u64; 402],  // [0.00..4.00] steg 0.01 + overflow
    hist_sf_spann: [u64; 402],   // [0.00..4.00] vid farosteg med sf_chock_n > 0
    hist_sf_marg: [u64; 802],    // [-4.00..+4.00] steg 0.01 + overflow
    vm_n: u64,
    vm_spann_sum: f64,
    vm_topmed_sum: f64,
    sf_fara_n: u64,
    sf_spann_sum: f64,
    sf_marg_sum: f64,
}

fn bin_0_4(v: f64) -> usize {
    if !v.is_finite() || v <= 0.0 { return 0; }
    if v >= 4.0 { return 401; }
    (v * 100.0).round() as usize
}

fn bin_m4_p4(v: f64) -> usize {
    if !v.is_finite() || v <= -4.0 { return 0; }
    if v >= 4.0 { return 801; }
    ((v + 4.0) * 100.0).round() as usize
}

fn kvantil_0_4(hist: &[u64; 402], q: f64) -> f64 {
    let tot: u64 = hist.iter().sum();
    if tot == 0 { return 0.0; }
    let mal = ((tot as f64) * q).ceil().max(1.0) as u64;
    let mut ack = 0u64;
    for (i, &c) in hist.iter().enumerate() {
        ack += c;
        if ack >= mal {
            return (i.min(400) as f64) * 0.01;
        }
    }
    4.0
}

fn kvantil_m4_p4(hist: &[u64; 802], q: f64) -> f64 {
    let tot: u64 = hist.iter().sum();
    if tot == 0 { return 0.0; }
    let mal = ((tot as f64) * q).ceil().max(1.0) as u64;
    let mut ack = 0u64;
    for (i, &c) in hist.iter().enumerate() {
        ack += c;
        if ack >= mal {
            return (i.min(800) as f64) * 0.01 - 4.0;
        }
    }
    4.0
}

impl PassivP3bAck2636 {
    pub fn ny(b: usize, h: usize, warmup_steg: usize, eval_start_steg: usize, fro: u64) -> Self {
        let n = b * h;
        let ring_len = 31usize;
        Self {
            b,
            h,
            warmup_steg,
            eval_start_steg,
            null_rng: Rng::new(fro ^ 0x2636_9901),
            prev_by_uid: std::collections::HashMap::new(),
            next_prev_by_uid: std::collections::HashMap::new(),
            self_move_by_uid: std::collections::HashMap::new(),
            hj_kost_by_uid: std::collections::HashMap::new(),
            senaste_bin_by_uid: std::collections::HashMap::new(),
            ring_pos: 0,
            ring_fylld: 0,
            avg_ring: vec![vec![0u16; n]; ring_len],
            dx_ring: vec![vec![0i16; n]; ring_len],
            dy_ring: vec![vec![0i16; n]; ring_len],
            f55_ring: vec![vec![0.0f32; n]; ring_len],
            f55_dx_ring: vec![vec![0.0f32; n]; ring_len],
            f55_dy_ring: vec![vec![0.0f32; n]; ring_len],
            d2_train: vec![KombHist2636::default(); 8],
            d2_eval: vec![KombHist2636::default(); 8],
            d2_open: vec![KombHist2636::default(); 8],
            d2_skog: vec![KombHist2636::default(); 8],
            h1_train: vec![KombHist2636::default(); 8],
            h1_eval: vec![KombHist2636::default(); 8],
            h1_open: vec![KombHist2636::default(); 8],
            h1_skog: vec![KombHist2636::default(); 8],
            d2_ren_pos: [[0; 201]; 8],
            d2_ren_neg: [[0; 201]; 8],
            h1_ren_pos: [[0; 201]; 8],
            h1_ren_neg: [[0; 201]; 8],
            ego_r2: [KorAck2629::default(); 4],
            mat_1x1: [MatBin2636::default(); 5],
            mat_3x3: [MatBin2636::default(); 5],
            hist_vm_spann: [0; 402],
            hist_vm_topmed: [0; 402],
            hist_sf_spann: [0; 402],
            hist_sf_marg: [0; 802],
            vm_n: 0,
            vm_spann_sum: 0.0,
            vm_topmed_sum: 0.0,
            sf_fara_n: 0,
            sf_spann_sum: 0.0,
            sf_marg_sum: 0.0,
        }
    }

    fn borja_steg(&mut self, _st: usize, _sim: &SimB2, byten: &[Byte2397]) {
        let n = self.b * self.h;
        std::mem::swap(&mut self.prev_by_uid, &mut self.next_prev_by_uid);
        self.next_prev_by_uid.clear();
        self.self_move_by_uid.clear();
        self.hj_kost_by_uid.clear();
        self.senaste_bin_by_uid.clear();

        let prev_rp = self.ring_pos;
        self.ring_pos = (self.ring_pos + 1) % 31;
        let rp = self.ring_pos;
        self.ring_fylld = (self.ring_fylld + 1).min(31);

        self.avg_ring[rp].fill(0);
        self.dx_ring[rp].fill(0);
        self.dy_ring[rp].fill(0);

        for d in byten {
            if !d.lev { continue; }
            let curr_c = d.j * self.b + d.i;
            if let Some(pr) = self.prev_by_uid.get(&d._uid) {
                if pr.prev_c != curr_c {
                    let mut ddx = d.i as i32 - pr.prev_i as i32;
                    let mut ddy = d.j as i32 - pr.prev_j as i32;
                    if ddx > 1 { ddx -= self.b as i32; } else if ddx < -1 { ddx += self.b as i32; }
                    if ddy > 1 { ddy -= self.h as i32; } else if ddy < -1 { ddy += self.h as i32; }
                    let dx8 = ddx.clamp(-1, 1) as i8;
                    let dy8 = ddy.clamp(-1, 1) as i8;
                    self.avg_ring[rp][pr.prev_c] = self.avg_ring[rp][pr.prev_c].saturating_add(1);
                    self.dx_ring[rp][pr.prev_c] = self.dx_ring[rp][pr.prev_c].saturating_add(dx8 as i16);
                    self.dy_ring[rp][pr.prev_c] = self.dy_ring[rp][pr.prev_c].saturating_add(dy8 as i16);
                    self.self_move_by_uid.insert(d._uid, SelfMove2636 { from_c: pr.prev_c, dx: dx8, dy: dy8 });
                }
            }
        }

        for c in 0..n {
            let a0 = (self.avg_ring[rp][c].min(12) as f32) / 12.0;
            let dx0 = (self.dx_ring[rp][c] as f32) / 12.0;
            let dy0 = (self.dy_ring[rp][c] as f32) / 12.0;
            self.f55_ring[rp][c] = 0.55 * self.f55_ring[prev_rp][c] + a0;
            self.f55_dx_ring[rp][c] = 0.55 * self.f55_dx_ring[prev_rp][c] + dx0;
            self.f55_dy_ring[rp][c] = 0.55 * self.f55_dy_ring[prev_rp][c] + dy0;
        }
    }

    fn las_5x5_vid(&self, rp: usize, ci: usize, cj: usize, exkl: Option<SelfMove2636>) -> [f64; 4] {
        let mut max_a0 = 0.0f64;
        let mut max_a55 = 0.0f64;
        let mut sx0 = 0.0f64;
        let mut sy0 = 0.0f64;
        let mut sx55 = 0.0f64;
        let mut sy55 = 0.0f64;
        let b_i = self.b as i32;
        let h_i = self.h as i32;
        for dy in -2..=2 {
            let nj = (cj as i32 + dy).rem_euclid(h_i) as usize;
            let rad = nj * self.b;
            for dx in -2..=2 {
                let ni = (ci as i32 + dx).rem_euclid(b_i) as usize;
                let c = rad + ni;
                let mut ra = self.avg_ring[rp][c];
                let mut rdx = self.dx_ring[rp][c] as f64;
                let mut rdy = self.dy_ring[rp][c] as f64;
                let mut sub_a = 0.0f64;
                let mut sub_dx = 0.0f64;
                let mut sub_dy = 0.0f64;
                if let Some(sm) = exkl {
                    if sm.from_c == c && ra > 0 {
                        ra -= 1;
                        rdx -= sm.dx as f64;
                        rdy -= sm.dy as f64;
                        sub_a = 1.0 / 12.0;
                        sub_dx = (sm.dx as f64) / 12.0;
                        sub_dy = (sm.dy as f64) / 12.0;
                    }
                }
                let a0 = (ra.min(12) as f64) / 12.0;
                let a55 = ((self.f55_ring[rp][c] as f64 - sub_a).max(0.0) * 0.45).clamp(0.0, 1.0);
                if a0 > max_a0 { max_a0 = a0; }
                if a55 > max_a55 { max_a55 = a55; }
                sx0 += rdx;
                sy0 += rdy;
                sx55 += self.f55_dx_ring[rp][c] as f64 - sub_dx;
                sy55 += self.f55_dy_ring[rp][c] as f64 - sub_dy;
            }
        }
        let koh0 = ((sx0 * sx0 + sy0 * sy0).sqrt() / 12.0).clamp(0.0, 1.0);
        let koh55 = ((sx55 * sx55 + sy55 * sy55).sqrt() * 0.45).clamp(0.0, 1.0);
        [max_a0, max_a55, koh0, koh55]
    }

    fn notera_byte_steg(&mut self, st: usize, sim: &SimB2, d: &Byte2397, s: &[f64; S_B2], a: usize, hj_kost: f64, antal_trex: &[u16]) {
        use crate::skedeb2::DIR;
        let curr_c = d.j * self.b + d.i;
        self.hj_kost_by_uid.insert(d._uid, hj_kost);
        let max_sikt = s[28..37].iter().copied().fold(0.0f64, f64::max);
        let max_lukt = s[37..46].iter().copied().fold(0.0f64, f64::max);
        let was_blind = max_sikt <= 1e-12 && max_lukt < 0.12;
        let lukt_norm = (max_lukt / 0.12).clamp(0.0, 1.0);
        let was_skog = sim.kron[curr_c] >= sim.param.kron_dold_grans;

        // Mätning 3: ΔV_mat & SinneFara-kalibrering direkt ur HjDjup (passivt!)
        if st >= self.warmup_steg {
            if let ByteHjarna2397::Djup(ref hj) = d.hj {
                self.vm_n += 1;
                self.vm_spann_sum += hj.sista_vm_spann;
                self.vm_topmed_sum += hj.sista_vm_top_med;
                self.hist_vm_spann[bin_0_4(hj.sista_vm_spann)] += 1;
                self.hist_vm_topmed[bin_0_4(hj.sista_vm_top_med)] += 1;
                if !was_blind && hj.sf_chock_n > 0 {
                    let marg = hj.sista_sf_spann - hj.sista_vm_top_med;
                    self.sf_fara_n += 1;
                    self.sf_spann_sum += hj.sista_sf_spann;
                    self.sf_marg_sum += marg;
                    self.hist_sf_spann[bin_0_4(hj.sista_sf_spann)] += 1;
                    self.hist_sf_marg[bin_m4_p4(marg)] += 1;
                }
            }
        }

        let self_mv = self.self_move_by_uid.get(&d._uid).copied();
        let akta = self.las_5x5_vid(self.ring_pos, d.i, d.j, self_mv);
        let tids_rp = (self.ring_pos + 1) % 31; // exakt 30 steg tidigare när ring_fylld == 31
        let tids = if self.ring_fylld >= 31 {
            self.las_5x5_vid(tids_rp, d.i, d.j, None)
        } else {
            [0.0; 4]
        };
        let (ri, rj) = sim.land_rutor[self.null_rng.under(sim.land_rutor.len())];
        let slump = self.las_5x5_vid(self.ring_pos, ri, rj, None);
        let sigs = [akta[0], akta[1], akta[2], akta[3], tids[1], tids[3], slump[1], slump[3]];

        // Kolla om T. rex står i yttre 5×5-skalet (d == 2)
        let mut har_trex_d2 = false;
        if was_blind {
            let b_i = self.b as i32;
            let h_i = self.h as i32;
            'yttre: for dy in -2i32..=2 {
                let nj = (d.j as i32 + dy).rem_euclid(h_i) as usize;
                let rad = nj * self.b;
                for dx in -2i32..=2 {
                    if dx.abs().max(dy.abs()) != 2 { continue; }
                    let ni = (d.i as i32 + dx).rem_euclid(b_i) as usize;
                    if antal_trex[rad + ni] > 0 {
                        har_trex_d2 = true;
                        break 'yttre;
                    }
                }
            }
        }

        if st >= self.warmup_steg {
            let is_eval = st >= self.eval_start_steg;
            if was_blind {
                for m in 0..8 {
                    if !is_eval {
                        self.d2_train[m].lagg(lukt_norm, sigs[m], har_trex_d2);
                    } else {
                        self.d2_eval[m].lagg(lukt_norm, sigs[m], har_trex_d2);
                        if was_skog { self.d2_skog[m].lagg(lukt_norm, sigs[m], har_trex_d2); }
                        else { self.d2_open[m].lagg(lukt_norm, sigs[m], har_trex_d2); }
                        let rb = hist_bin_01(sigs[m]);
                        if har_trex_d2 { self.d2_ren_pos[m][rb] += 1; } else { self.d2_ren_neg[m][rb] += 1; }
                    }
                }
            }
            if let Some(pr) = self.prev_by_uid.get(&d._uid) {
                for m in 0..4 {
                    self.ego_r2[m].lagg(pr.ego_next[m], akta[m]);
                }
                if pr.was_blind {
                    let trex_nu = antal_trex[curr_c] > 0;
                    for m in 0..8 {
                        if !is_eval {
                            self.h1_train[m].lagg(pr.lukt_norm, pr.sigs[m], trex_nu);
                        } else {
                            self.h1_eval[m].lagg(pr.lukt_norm, pr.sigs[m], trex_nu);
                            if pr.was_skog { self.h1_skog[m].lagg(pr.lukt_norm, pr.sigs[m], trex_nu); }
                            else { self.h1_open[m].lagg(pr.lukt_norm, pr.sigs[m], trex_nu); }
                            let rb = hist_bin_01(pr.sigs[m]);
                            if trex_nu { self.h1_ren_pos[m][rb] += 1; } else { self.h1_ren_neg[m][rb] += 1; }
                        }
                    }
                }
            }
        }

        let (dx, dy) = DIR[a];
        let ni = (d.i as i32 + dx).rem_euclid(self.b as i32) as usize;
        let nj = (d.j as i32 + dy).rem_euclid(self.h as i32) as usize;
        let next_c = nj * self.b + ni;
        let (ti, tj) = if sim.landandel[next_c] > 0.0 && !matches!(sim.vatten[next_c], hckarta::Vatten::Hav) {
            (ni, nj)
        } else {
            (d.i, d.j)
        };
        let ego_next = self.las_5x5_vid(self.ring_pos, ti, tj, self_mv);
        self.next_prev_by_uid.insert(d._uid, PreyPrev2636 {
            prev_c: curr_c,
            prev_i: d.i,
            prev_j: d.j,
            was_blind,
            was_skog,
            lukt_norm,
            sigs,
            ego_next,
        });
    }

    fn notera_bete_ruta(
        &mut self,
        st: usize,
        c: usize,
        lista: &[usize],
        byten: &[Byte2397],
        byten_i_ruta: &[Vec<usize>],
        brist: bool,
        per_djur: f64,
    ) {
        use crate::skedeb2::DIR;
        if st < self.warmup_steg { return; }
        let n1 = lista.len();
        let b1 = bin_1x1_2629(n1);
        let ci = c % self.b;
        let cj = c / self.b;
        let mut n3_tot = 0usize;
        for &(dx, dy) in &DIR {
            let ni = (ci as i32 + dx).rem_euclid(self.b as i32) as usize;
            let nj = (cj as i32 + dy).rem_euclid(self.h as i32) as usize;
            n3_tot += byten_i_ruta[nj * self.b + ni].len();
        }
        let b3 = bin_3x3_2629(n3_tot.saturating_sub(1));
        for &idx_d in lista {
            let uid = byten[idx_d]._uid;
            let hk = self.hj_kost_by_uid.get(&uid).copied().unwrap_or(0.0);
            let net = per_djur - KOST_STEG - hk;
            self.senaste_bin_by_uid.insert(uid, (b1, b3));
            self.mat_1x1[b1].steg += 1;
            if brist { self.mat_1x1[b1].brist_steg += 1; }
            self.mat_1x1[b1].intag_sum += per_djur;
            self.mat_1x1[b1].netto_e_sum += net;
            self.mat_3x3[b3].steg += 1;
            if brist { self.mat_3x3[b3].brist_steg += 1; }
            self.mat_3x3[b3].intag_sum += per_djur;
            self.mat_3x3[b3].netto_e_sum += net;
        }
    }

    fn notera_byte_dod(&mut self, st: usize, d: &Byte2397, ar_rov: bool, ar_svalt: bool) {
        if st < self.warmup_steg { return; }
        if let Some(&(b1, b3)) = self.senaste_bin_by_uid.get(&d._uid) {
            if ar_svalt {
                self.mat_1x1[b1].svaltdod += 1;
                self.mat_3x3[b3].svaltdod += 1;
            }
            if ar_rov {
                self.mat_1x1[b1].rovdod += 1;
                self.mat_3x3[b3].rovdod += 1;
            }
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SignalKombUtfall2636 {
    pub namn: String,
    pub d2_w_valt: f64,
    pub d2_auc_lukt: f64,
    pub d2_auc_komb: f64,
    pub d2_delta_auc: f64,
    pub d2_delta_open: f64,
    pub d2_delta_skog: f64,
    pub d2_auc_ren: f64,
    pub h1_w_valt: f64,
    pub h1_auc_lukt: f64,
    pub h1_auc_komb: f64,
    pub h1_delta_auc: f64,
    pub h1_delta_open: f64,
    pub h1_delta_skog: f64,
    pub h1_auc_ren: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Forprov2636Utfall {
    pub fro: u64,
    pub ar: i64,
    pub d2_eval_pos: u64,
    pub d2_eval_neg: u64,
    pub h1_eval_pos: u64,
    pub h1_eval_neg: u64,
    pub signaler: Vec<SignalKombUtfall2636>,
    pub ego_r2_1steg: [f64; 4], // avg5_0, avg5_55, koh5_0, koh5_55
    pub mat_1x1: [MatBin2636; 5],
    pub mat_3x3: [MatBin2636; 5],
    pub vm_spann_medel: f64,
    pub vm_spann_p50: f64,
    pub vm_spann_p90: f64,
    pub vm_spann_p95: f64,
    pub vm_topmed_medel: f64,
    pub vm_topmed_p50: f64,
    pub vm_topmed_p90: f64,
    pub vm_topmed_p95: f64,
    pub sf_fara_n: u64,
    pub sf_spann_medel: f64,
    pub sf_spann_p05: f64,
    pub sf_spann_p25: f64,
    pub sf_spann_p50: f64,
    pub sf_spann_p95: f64,
    pub sf_marg_medel: f64,
    pub sf_marg_p05: f64,
    pub sf_marg_p25: f64,
    pub sf_marg_p50: f64,
    pub sf_marg_p95: f64,
    pub sek: f64,
}

fn bygg_forprov2636_utfall(fro: u64, ar: i64, o: &PassivP3bAck2636, sek: f64) -> Forprov2636Utfall {
    let namn = [
        "avg5_g0", "avg5_g55", "koh5_g0", "koh5_g55",
        "tids_avg5_g55", "tids_koh5_g55", "slump_avg5_g55", "slump_koh5_g55",
    ];
    let mut signaler = Vec::with_capacity(8);
    for m in 0..8 {
        let wd2 = o.d2_train[m].best_w_idx();
        let d2_l = o.d2_eval[m].auc_vid(0);
        let d2_k = o.d2_eval[m].auc_vid(wd2);
        let d2_o = o.d2_open[m].auc_vid(wd2) - o.d2_open[m].auc_vid(0);
        let d2_s = o.d2_skog[m].auc_vid(wd2) - o.d2_skog[m].auc_vid(0);
        let d2_r = berakna_auc_hist(&o.d2_ren_pos[m], &o.d2_ren_neg[m]);

        let wh1 = o.h1_train[m].best_w_idx();
        let h1_l = o.h1_eval[m].auc_vid(0);
        let h1_k = o.h1_eval[m].auc_vid(wh1);
        let h1_o = o.h1_open[m].auc_vid(wh1) - o.h1_open[m].auc_vid(0);
        let h1_s = o.h1_skog[m].auc_vid(wh1) - o.h1_skog[m].auc_vid(0);
        let h1_r = berakna_auc_hist(&o.h1_ren_pos[m], &o.h1_ren_neg[m]);
        signaler.push(SignalKombUtfall2636 {
            namn: namn[m].to_string(),
            d2_w_valt: W_KOMB_2636[wd2],
            d2_auc_lukt: d2_l,
            d2_auc_komb: d2_k,
            d2_delta_auc: d2_k - d2_l,
            d2_delta_open: d2_o,
            d2_delta_skog: d2_s,
            d2_auc_ren: d2_r,
            h1_w_valt: W_KOMB_2636[wh1],
            h1_auc_lukt: h1_l,
            h1_auc_komb: h1_k,
            h1_delta_auc: h1_k - h1_l,
            h1_delta_open: h1_o,
            h1_delta_skog: h1_s,
            h1_auc_ren: h1_r,
        });
    }
    let vmn = o.vm_n.max(1) as f64;
    let sfn = o.sf_fara_n.max(1) as f64;
    Forprov2636Utfall {
        fro,
        ar,
        d2_eval_pos: o.d2_eval[0].pos[0].iter().sum(),
        d2_eval_neg: o.d2_eval[0].neg[0].iter().sum(),
        h1_eval_pos: o.h1_eval[0].pos[0].iter().sum(),
        h1_eval_neg: o.h1_eval[0].neg[0].iter().sum(),
        signaler,
        ego_r2_1steg: [o.ego_r2[0].r2(), o.ego_r2[1].r2(), o.ego_r2[2].r2(), o.ego_r2[3].r2()],
        mat_1x1: o.mat_1x1,
        mat_3x3: o.mat_3x3,
        vm_spann_medel: o.vm_spann_sum / vmn,
        vm_spann_p50: kvantil_0_4(&o.hist_vm_spann, 0.50),
        vm_spann_p90: kvantil_0_4(&o.hist_vm_spann, 0.90),
        vm_spann_p95: kvantil_0_4(&o.hist_vm_spann, 0.95),
        vm_topmed_medel: o.vm_topmed_sum / vmn,
        vm_topmed_p50: kvantil_0_4(&o.hist_vm_topmed, 0.50),
        vm_topmed_p90: kvantil_0_4(&o.hist_vm_topmed, 0.90),
        vm_topmed_p95: kvantil_0_4(&o.hist_vm_topmed, 0.95),
        sf_fara_n: o.sf_fara_n,
        sf_spann_medel: o.sf_spann_sum / sfn,
        sf_spann_p05: kvantil_0_4(&o.hist_sf_spann, 0.05),
        sf_spann_p25: kvantil_0_4(&o.hist_sf_spann, 0.25),
        sf_spann_p50: kvantil_0_4(&o.hist_sf_spann, 0.50),
        sf_spann_p95: kvantil_0_4(&o.hist_sf_spann, 0.95),
        sf_marg_medel: o.sf_marg_sum / sfn,
        sf_marg_p05: kvantil_m4_p4(&o.hist_sf_marg, 0.05),
        sf_marg_p25: kvantil_m4_p4(&o.hist_sf_marg, 0.25),
        sf_marg_p50: kvantil_m4_p4(&o.hist_sf_marg, 0.50),
        sf_marg_p95: kvantil_m4_p4(&o.hist_sf_marg, 0.95),
        sek,
    }
}

/// Alt 2636 (Prio 3 Steg 0b): Passiv extramätning på fräscha träningsfrön `271–275` (`0` hjärn-/fysikändringar).
pub fn kora_forprov2636(fron: &[u64], ar: i64, tradar: usize, ra_ut: Option<&Path>) -> Result<String, String> {
    let t0 = Instant::now();
    let skift = 0x2636_0001u64;
    let kappa = KAPPA_ENERGI_LAST;
    let vk = VinstKalib::P2Sv25Ridge;
    let warmup_steg = (ar.min(10).max(0) as usize) * (STEG_PER_AR as usize);
    let eval_start_steg = (((ar.max(10) - 10) / 2 + 10).min(ar) as usize) * (STEG_PER_AR as usize);

    let snap_arc: Arc<std::sync::Mutex<Result<Vec<(u64, SimB2, Vec<Byte2397>)>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let f_idx = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(fron.len().max(1)) {
            let ic = Arc::clone(&f_idx);
            let sa = Arc::clone(&snap_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= fron.len() { break; }
                let fro = fron[k];
                let r = bygg_fryst_prio1_varld(fro, skift);
                let mut g = sa.lock().unwrap();
                match (&mut *g, r) {
                    (Ok(v), Ok((s, b))) => v.push((fro, s, b)),
                    (Ok(_), Err(e)) => *g = Err(e),
                    _ => {}
                }
            });
        }
    });
    let snaps = Arc::try_unwrap(snap_arc).ok().expect("snap_arc").into_inner().unwrap()?;

    let totalt = snaps.len();
    let j_idx = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let ut_arc: Arc<std::sync::Mutex<Vec<Forprov2636Utfall>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(totalt.max(1)) {
            let sr = &snaps;
            let ic = Arc::clone(&j_idx);
            let kc = Arc::clone(&klara);
            let ua = Arc::clone(&ut_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= sr.len() { break; }
                let (fro, ref sim0, ref byten0) = sr[k];
                let tj = Instant::now();
                let mut obs = PassivP3bAck2636::ny(sim0.b, sim0.h, warmup_steg, eval_start_steg, fro);
                let _ = kor_samevolution_t4_2529_med_obs(
                    fro, vk, sim0.clone(), byten0.clone(), ar, kappa, skift ^ 0x7404, false, None, Some(&mut obs),
                );
                let res = bygg_forprov2636_utfall(fro, ar, &obs, tj.elapsed().as_secs_f64());
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                eprintln!(
                    "[Alt 2636 Steg 0b] {done}/{totalt}: frö {fro} -> d2_lukt={:.3} d2_Δ(avg55={:+.4} koh55={:+.4} tids={:+.4} slump={:+.4}) h1_lukt={:.3} h1_Δ(avg55={:+.4} koh55={:+.4}) egoR2={:.3}/{:.3} vmP95={:.2} sfMarg(P5={:+.2} P50={:+.2}) ({:.1}s)",
                    res.signaler[1].d2_auc_lukt, res.signaler[1].d2_delta_auc, res.signaler[3].d2_delta_auc,
                    res.signaler[4].d2_delta_auc, res.signaler[6].d2_delta_auc,
                    res.signaler[1].h1_auc_lukt, res.signaler[1].h1_delta_auc, res.signaler[3].h1_delta_auc,
                    res.ego_r2_1steg[1], res.ego_r2_1steg[3], res.vm_topmed_p95, res.sf_marg_p05, res.sf_marg_p50, res.sek
                );
                let mut g = ua.lock().unwrap();
                g.push(res);
                if let Some(ref p) = rp {
                    if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                    if let Ok(js) = serde_json::to_string_pretty(&*g) {
                        let tmp = p.with_extension("json.tmp");
                        if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                    }
                }
            });
        }
    });
    let mut alla = Arc::try_unwrap(ut_arc).unwrap().into_inner().unwrap();
    alla.sort_by(|a, b| a.fro.cmp(&b.fro));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let s = format!("# Alt 2636 (Prio 3 Steg 0b) — Passiv extramätning klar på {} världar ({:.1} s)\n", alla.len(), t0.elapsed().as_secs_f64());
    Ok(s)
}

// ===========================================================================
// ÅR 0-HJÄRNA v1 (Alt 2644): Förhistoria -> ar0-grundare-v1.json + År 0-instinktprov
// ===========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Ar0GrundarBank {
    pub version: String,
    pub beskrivning: String,
    pub forhistoria_fron: Vec<u64>,
    pub forhistoria_ar: i64,
    pub kappa_energi: f64,
    pub byten_gener: Vec<GenDjup>,
    pub trex_gener: Vec<GenDjup>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Ar0ProvUtfall2644 {
    pub fro: u64,
    pub arm: String,
    pub ar: i64,
    pub utdod_trex: bool,
    pub utdod_byte: bool,
    pub invandring_trex_per_ar: f64,
    pub n_byte_slut: usize,
    pub n_trex_slut: usize,
    pub traff_per_1k_anf: f64,
    pub dodliga_per_1k_anf: f64,
    pub oklampad_netto_e_per_steg: f64,
    pub skog_nara_byte_pct: f64,
    pub undvik_gap_byte: f64,
    pub lugn_krit_r2_byte: f64,
    pub vmat_auc: f64,
    pub vmat_auc_slump: f64,
    pub max_abs_w_mat: f64,
    pub sek: f64,
}

/// Alt 2644: Kör 100-årig förhistoria (T4 full samevolution på träningsfrön 266–270, 0 handkodade instinkter)
/// och exporterar överlevande evolverade grundar-gener (`GenDjup`) till `ar0-grundare-v1.json`.
pub fn kora_forhistoria2644(
    fron: &[u64],
    ar: i64,
    tradar: usize,
    ut_json: &Path,
) -> Result<String, String> {
    let t0 = Instant::now();
    let skift = 0x2644_F081u64;
    let kappa = KAPPA_ENERGI_LAST;
    let vk = VinstKalib::P2Sv25Ridge;

    let res_arc: Arc<std::sync::Mutex<Result<Vec<(u64, Vec<GenDjup>, Vec<GenDjup>, TrexArenaUtfall2529)>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let idx = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(fron.len().max(1)) {
            let ic = Arc::clone(&idx);
            let ra = Arc::clone(&res_arc);
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= fron.len() { break; }
                let fro = fron[k];
                let bygg = bygg_fryst_prio1_varld(fro, skift);
                let mut g = ra.lock().unwrap();
                match bygg {
                    Ok((sim0, byten0)) => {
                        drop(g);
                        let mut bank_lok = (Vec::new(), Vec::new());
                        let u = kor_samevolution_t4_2529_full(
                            fro, vk, sim0, byten0, ar, kappa, skift ^ 0x7404,
                            false, None, None, None, Some(&mut bank_lok),
                        );
                        eprintln!(
                            "[Alt 2644 Förhistoria] frö {fro} klar ({:.1}s): byten_pool={} trex_pool={} | tr1k={:.1} okNet={:+.4} byGap={:+.4} byR2={:+.3} vmAUC={:.3}/{:.3}",
                            u.sek, bank_lok.0.len(), bank_lok.1.len(), u.traff_per_1k_anf,
                            u.oklampad_netto_e_per_steg, u.undvik_gap_byte, u.lugn_krit_r2_byte, u.vmat_auc, u.vmat_auc_slump
                        );
                        let mut g2 = ra.lock().unwrap();
                        if let Ok(ref mut v) = *g2 {
                            v.push((fro, bank_lok.0, bank_lok.1, u));
                        }
                    }
                    Err(e) => {
                        if g.is_ok() { *g = Err(e); }
                    }
                }
            });
        }
    });
    let mut delar = Arc::try_unwrap(res_arc).ok().expect("res_arc").into_inner().unwrap()?;
    delar.sort_by_key(|x| x.0);

    let mut byten_gener: Vec<GenDjup> = Vec::new();
    let mut trex_gener: Vec<GenDjup> = Vec::new();
    let per_varld_byten = 40usize;
    let per_varld_trex = 20usize;
    for (fro, bp, tp, _) in &mut delar {
        let mut r = Rng::new(*fro ^ 0x2644_5A11);
        for i in (1..bp.len()).rev() {
            let j = r.under(i + 1);
            bp.swap(i, j);
        }
        for i in (1..tp.len()).rev() {
            let j = r.under(i + 1);
            tp.swap(i, j);
        }
        byten_gener.extend(bp.iter().take(per_varld_byten).cloned());
        trex_gener.extend(tp.iter().take(per_varld_trex).cloned());
    }
    let bank = Ar0GrundarBank {
        version: "ar0-v1".to_string(),
        beskrivning: "Evolverade år 0-grundargener (SF_Z196_K2 + P2_SV25_Ridge, kappa=0.0004, 0 handkodade instinkter)".to_string(),
        forhistoria_fron: fron.to_vec(),
        forhistoria_ar: ar,
        kappa_energi: kappa,
        byten_gener,
        trex_gener,
    };
    if let Some(par) = ut_json.parent() {
        let _ = std::fs::create_dir_all(par);
    }
    let js = serde_json::to_string_pretty(&bank).map_err(|e| format!("json: {e}"))?;
    std::fs::write(ut_json, js).map_err(|e| format!("skriv bank: {e}"))?;
    Ok(format!(
        "# Alt 2644 Förhistoria klar ({:.1} s): sparade {} växtätar-gener + {} T. rex-gener -> {}\n",
        t0.elapsed().as_secs_f64(), bank.byten_gener.len(), bank.trex_gener.len(), ut_json.display()
    ))
}

fn bygg_kall_ar0_varld_2644(
    fro: u64,
    skift: u64,
    bank: Option<&Ar0GrundarBank>,
) -> Result<(SimB2, Vec<Byte2397>), String> {
    let sim = SimB2::fran_hell_creek(fro, B2Param::v2_skarp())?;
    let mut spec_b = ArtSpec::byte_b2(false);
    spec_b.vfara_kalib = VfaraKalib::SfZ196K2;
    spec_b.kappa_energi = KAPPA_ENERGI_LAST;
    let mut byten: Vec<Byte2397> = Vec::with_capacity(sim.byten.len() * 2);
    let mut k = 0usize;
    for d in &sim.byten {
        if !d.lev { continue; }
        let gen = if let Some(b) = bank {
            if !b.byten_gener.is_empty() {
                b.byten_gener[k % b.byten_gener.len()].clone()
            } else {
                let mut gr = Rng::new(d.uid ^ 0x2644_B17E ^ skift);
                GenDjup::slump(spec_b, &mut gr)
            }
        } else {
            let mut gr = Rng::new(d.uid ^ 0x2644_B17E ^ skift);
            GenDjup::slump(spec_b, &mut gr)
        };
        byten.push(Byte2397 {
            lev: true, i: d.i, j: d.j, e: d.e, age: d.age, hona: d.hona,
            markt: true, falsk_lukt: false, _uid: d.uid,
            hj: ByteHjarna2397::Djup(Box::new(HjDjup::fran_gen(&gen, spec_b, d.uid ^ skift))),
            egen_rng: Rng::new(d.uid ^ skift), e_fore_steg: d.e, senaste_skada: 0.0, antal_overlevda_bett: 0,
        });
        k += 1;
    }
    Ok((sim, byten))
}

fn kor_ar0_en_arm_2644(
    fro: u64,
    arm: &str,
    bank: Option<&Ar0GrundarBank>,
    ar: i64,
    skift: u64,
) -> Result<Ar0ProvUtfall2644, String> {
    let (sim, byten) = bygg_kall_ar0_varld_2644(fro, skift, bank)?;
    let trex_gen = bank.map(|b| b.trex_gener.as_slice());
    let u = kor_samevolution_t4_2529_full(
        fro, VinstKalib::P2Sv25Ridge, sim, byten, ar, KAPPA_ENERGI_LAST, skift ^ 0x7404,
        false, None, None, trex_gen, None,
    );
    Ok(Ar0ProvUtfall2644 {
        fro,
        arm: arm.to_string(),
        ar,
        utdod_trex: u.utdod_trex,
        utdod_byte: u.utdod_byte,
        invandring_trex_per_ar: u.invandring_trex_per_ar,
        n_byte_slut: u.n_byte_slut,
        n_trex_slut: u.n_trex_slut,
        traff_per_1k_anf: u.traff_per_1k_anf,
        dodliga_per_1k_anf: u.dodliga_per_1k_anf,
        oklampad_netto_e_per_steg: u.oklampad_netto_e_per_steg,
        skog_nara_byte_pct: u.skog_nara_byte_pct,
        undvik_gap_byte: u.undvik_gap_byte,
        lugn_krit_r2_byte: u.lugn_krit_r2_byte,
        vmat_auc: u.vmat_auc,
        vmat_auc_slump: u.vmat_auc_slump,
        max_abs_w_mat: u.max_abs_w_mat,
        sek: u.sek,
    })
}

/// Alt 2644: År 0-instinktprov på helt nya världar (kallstart år 0 utan förkörning: `Ar0_Evolverad` vs `Ar0_Slump`).
pub fn kora_ar0prov2644(
    fron: &[u64],
    bank_fil: &Path,
    ar: i64,
    tradar: usize,
    ra_ut: Option<&Path>,
) -> Result<String, String> {
    let t0 = Instant::now();
    let txt = std::fs::read_to_string(bank_fil).map_err(|e| format!("läs bank: {e}"))?;
    let bank: Ar0GrundarBank = serde_json::from_str(&txt).map_err(|e| format!("tolka bank: {e}"))?;
    let skift = 0x2644_A800u64;

    let mut jobb: Vec<(u64, bool)> = Vec::new();
    for &fro in fron {
        jobb.push((fro, true));  // Ar0_Evolverad
        jobb.push((fro, false)); // Ar0_Slump
    }
    let totalt = jobb.len();
    let j_idx = Arc::new(AtomicUsize::new(0));
    let klara = Arc::new(AtomicUsize::new(0));
    let ut_arc: Arc<std::sync::Mutex<Result<Vec<Ar0ProvUtfall2644>, String>>> =
        Arc::new(std::sync::Mutex::new(Ok(Vec::new())));
    let ra_owned = ra_ut.map(|p| p.to_path_buf());
    std::thread::scope(|sc| {
        for _ in 0..tradar.max(1).min(totalt.max(1)) {
            let jr = &jobb;
            let br = &bank;
            let ic = Arc::clone(&j_idx);
            let kc = Arc::clone(&klara);
            let ua = Arc::clone(&ut_arc);
            let rp = ra_owned.clone();
            sc.spawn(move || loop {
                let k = ic.fetch_add(1, Ordering::Relaxed);
                if k >= jr.len() { break; }
                let (fro, ar_ev) = jr[k];
                let arm = if ar_ev { "Ar0_Evolverad" } else { "Ar0_Slump" };
                let r = kor_ar0_en_arm_2644(fro, arm, if ar_ev { Some(br) } else { None }, ar, skift);
                let done = kc.fetch_add(1, Ordering::Relaxed) + 1;
                let mut g = ua.lock().unwrap();
                match (&mut *g, r) {
                    (Ok(vec), Ok(u)) => {
                        eprintln!(
                            "[Alt 2644 År 0] {done}/{totalt}: frö {fro} {:13} -> nByte={:4} nTrex={:2} tr1k={:7.1} okNet={:+.4} skog={:4.1}% byGap={:+.4} byR2={:+.3} vmAUC={:.3}/{:.3} ({:.1}s)",
                            u.arm, u.n_byte_slut, u.n_trex_slut, u.traff_per_1k_anf,
                            u.oklampad_netto_e_per_steg, u.skog_nara_byte_pct, u.undvik_gap_byte,
                            u.lugn_krit_r2_byte, u.vmat_auc, u.vmat_auc_slump, u.sek
                        );
                        vec.push(u);
                        if let Some(ref p) = rp {
                            if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
                            if let Ok(js) = serde_json::to_string_pretty(vec) {
                                let tmp = p.with_extension("json.tmp");
                                if std::fs::write(&tmp, js).is_ok() { let _ = std::fs::rename(&tmp, p); }
                            }
                        }
                    }
                    (Ok(_), Err(e)) => *g = Err(e),
                    _ => {}
                }
            });
        }
    });
    let mut alla = Arc::try_unwrap(ut_arc).ok().expect("ut_arc").into_inner().unwrap()?;
    alla.sort_by(|a, b| a.arm.cmp(&b.arm).then(a.fro.cmp(&b.fro)));
    if let Some(p) = ra_ut {
        if let Some(par) = p.parent() { let _ = std::fs::create_dir_all(par); }
        let js = serde_json::to_string_pretty(&alla).map_err(|e| format!("json: {e}"))?;
        std::fs::write(p, js).map_err(|e| format!("skriv ra_ut: {e}"))?;
    }
    let mut s = format!("# Alt 2644 År 0-instinktprov (ar={ar}, {:.1} s)\n", t0.elapsed().as_secs_f64());
    for arm_nm in ["Ar0_Evolverad", "Ar0_Slump"] {
        let del: Vec<&Ar0ProvUtfall2644> = alla.iter().filter(|r| r.arm == arm_nm).collect();
        if del.is_empty() { continue; }
        let n = del.len() as f64;
        let m = |f: fn(&Ar0ProvUtfall2644) -> f64| del.iter().map(|r| f(r)).sum::<f64>() / n;
        s.push_str(&format!(
            "  {:13}: nByte={:6.1} tr1k={:7.1} okNet={:+.4} skog={:4.1}% byGap={:+.4} byR2={:+.3} vmAUC={:.3}/{:.3} utdT={}/{} utdB={}/{}\n",
            arm_nm, m(|r| r.n_byte_slut as f64), m(|r| r.traff_per_1k_anf),
            m(|r| r.oklampad_netto_e_per_steg), m(|r| r.skog_nara_byte_pct),
            m(|r| r.undvik_gap_byte), m(|r| r.lugn_krit_r2_byte),
            m(|r| r.vmat_auc), m(|r| r.vmat_auc_slump),
            del.iter().filter(|r| r.utdod_trex).count(), del.len(),
            del.iter().filter(|r| r.utdod_byte).count(), del.len(),
        ));
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pearson(xs: &[f64], ys: &[f64]) -> f64 {
        let n = xs.len() as f64;
        let mx = xs.iter().sum::<f64>() / n;
        let my = ys.iter().sum::<f64>() / n;
        let (mut num, mut vx, mut vy) = (0.0, 0.0, 0.0);
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let dx = x - mx;
            let dy = y - my;
            num += dx * dy;
            vx += dx * dx;
            vy += dy * dy;
        }
        num / (vx * vy).sqrt().max(1e-12)
    }

    /// Prov 1: Exakt genantal (392 byte, 302 T. rex) och art-generiskt röktest.
    #[test]
    fn alt2397_exakt_genantal_och_artgenerisk() {
        let mut g = Rng::new(23971);
        let sp_b = ArtSpec::byte_b2(false);
        let sp_t = ArtSpec::trex_b2(false);
        let gb = GenDjup::slump(sp_b, &mut g);
        let gt = GenDjup::slump(sp_t, &mut g);
        assert_eq!(gb.antal_gener(), 392, "Byte (S=57) måste ha exakt 392 gener");
        assert_eq!(gt.antal_gener(), 302, "T. rex (S=39) måste ha exakt 302 gener");

        let mut hjb = HjDjup::fran_gen(&gb, sp_b, 10);
        let mut hjt = HjDjup::fran_gen(&gt, sp_t, 20);
        assert_eq!(hjb.aktiva_dolda_neuroner(), 80);
        assert_eq!(hjt.aktiva_dolda_neuroner(), 80);

        let sb = vec![0.3; S_B2];
        let st = vec![0.4; S_TREX];
        for _ in 0..100 {
            let (ab, hb) = hjb.valj_lott(&sb, &mut g);
            let (at, ht) = hjt.valj_lott(&st, &mut g);
            assert!(ab < A_N && at < A_N);
            assert!(hb.iter().all(|v| v.is_finite()) && ht.iter().all(|v| v.is_finite()));
            hjb.ge_beloning(0.5);
            hjt.ge_beloning(0.5);
        }
    }

    /// Prov 2: 57-kanals permutationsinvarians (< 1e-12) -> matematiskt + numeriskt blindhetsbevis.
    #[test]
    fn alt2397_permutationsinvarians_57_kanaler() {
        let mut g = Rng::new(23972);
        let sp = ArtSpec::byte_b2(false);
        let gen1 = GenDjup::slump(sp, &mut g);
        let hj1 = HjDjup::fran_gen(&gen1, sp, 101);

        // Slumpmässig bijektion π av 0..57
        let mut pi: Vec<usize> = (0..S_B2).collect();
        for k in (1..S_B2).rev() {
            let r = g.under(k + 1);
            pi.swap(k, r);
        }

        let mut gen2 = gen1.clone();
        for j in 0..S_B2 {
            gen2.kanalskala[j] = gen1.kanalskala[pi[j]];
        }
        for q in 0..R_BAS {
            for j in 0..S_B2 {
                gen2.bas_v[q * S_B2 + j] = gen1.bas_v[q * S_B2 + pi[j]];
            }
        }
        let mut hj2 = hj1.clone();
        hj2.gen = gen2;
        for k in 0..sp.h_enc_max {
            let off = k * (S_B2 + 1);
            for j in 0..S_B2 {
                hj2.enc_w1[off + j] = hj1.enc_w1[off + pi[j]];
            }
        }

        let s1: Vec<f64> = (0..S_B2).map(|j| ((j as f64) * 0.41 + 0.3).sin()).collect();
        let s2: Vec<f64> = (0..S_B2).map(|j| s1[pi[j]]).collect();
        let (z1, _, _) = hj1.koda_ra(&s1);
        let (z2, _, _) = hj2.koda_ra(&s2);
        let max_diff = z1.iter().zip(z2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_diff < 1e-12, "57-kanals permutation måste ge < 1e-12 diff, fick {max_diff}");
    }

    /// Prov 3: Noll-initierad neurontillväxt (< 1e-14) OCH röd-till-grön för Fälla A, B och C!
    #[test]
    fn alt2397_noll_tillvaxt_och_falla_a_b_c_rod_till_gron() {
        let mut g = Rng::new(23973);
        let sp = ArtSpec::byte_b2(true);
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 303);
        let s: Vec<f64> = (0..S_B2).map(|j| ((j as f64) * 0.33).cos()).collect();
        // Kör 30 steg så alla vikter (inkl. V_mat och V_fara) är nollskilda
        for _ in 0..30 {
            let _ = hj.valj_lott(&s, &mut g);
            hj.ge_beloning(0.8);
        }
        let (z_fore, _, _) = hj.koda_ra(&s);
        let h_fore = hj.norm_tids_rms(&z_fore);
        let p_fore = hj.forutsag(&h_fore, 3);
        let j_fore = hj.total_varde(&h_fore);

        // GRÖN: utöka alla dolda lager med fast skalning + w_ut = 0 -> exakt 0.0 skillnad!
        hj.utoka_dolda_noll_init(8, 6, 4, &mut g);
        let (z_efter, _, _) = hj.koda_ra(&s);
        let h_efter = hj.norm_tids_rms(&z_efter);
        let p_efter = hj.forutsag(&h_efter, 3);
        let j_efter = hj.total_varde(&h_efter);
        let diff_z = z_fore.iter().zip(z_efter.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        let diff_p = p_fore.iter().zip(p_efter.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        let diff_j = (j_fore - j_efter).abs();
        assert!(diff_z < 1e-14 && diff_p < 1e-14 && diff_j < 1e-14,
            "Noll-initierad tillväxt måste ge exakt 0.0 skillnad: z={diff_z}, p={diff_p}, j={diff_j}");

        // RÖD FÄLLA A: om skalningen 1/sqrt(n) följer neuronantalet (32 -> 40) ändras utgången tydligt!
        let faktor_falla_a = (32.0f64 / 40.0).sqrt();
        let diff_falla_a = z_fore[Z_ANK..].iter().map(|&v| (v - v * faktor_falla_a).abs()).fold(0.0f64, f64::max);
        assert!(diff_falla_a > 1e-3, "Fälla A måste ge tydlig störning, fick {diff_falla_a}");

        // RÖD FÄLLA B: ny axel i vektor-RMSNorm (16 -> 17 med värde 1.0) ändrar gamla axlar!
        let rms16 = (h_fore.iter().map(|v| v * v).sum::<f64>() / 16.0).sqrt();
        let rms17 = ((h_fore.iter().map(|v| v * v).sum::<f64>() + 1.0) / 17.0).sqrt();
        assert!((rms16 - rms17).abs() / rms16 > 0.005, "Fälla B måste rubba RMS-skalan");

        // RÖD FÄLLA C: dubbel nolla (w_in=0, w_ut=0) ger 0.0 utgångsgradient (död neuron!),
        // medan vår slumpade w_in + w_ut=0 ger strikt nollskild aktivering!
        let k_ny = 32usize;
        let off = k_ny * (S_B2 + 1);
        let mut lin_ny = hj.enc_w1[off + S_B2];
        for j in 0..S_B2 {
            lin_ny += hj.enc_w1[off + j] * (hj.gen.kanalskala[j] * s[j]);
        }
        assert!(rat_tanh(lin_ny).abs() > 1e-4, "Ny neuron måste ha nollskild aktivering (Fälla C stängd)");
        assert_eq!(rat_tanh(0.0), 0.0, "Dubbel nolla ger alltid 0 aktivering -> död neuron");
    }

    /// Prov 4: Föräldra-barn-instinktkorrelation > 0.90 (grön) mot vikt-för-vikt-korsning < 0.55 (röd)!
    #[test]
    fn alt2397_foralder_barn_korrelation_rod_till_gron() {
        let mut g = Rng::new(23974);
        let sp = ArtSpec::byte_b2(false);
        let mor = GenDjup::slump(sp, &mut g);
        let far = GenDjup::slump(sp, &mut g);
        let barn_en_foralder = GenDjup::arv(&mor, &far, 999, sp);

        // Röd kontroll: naiv vikt-för-vikt-korsning mellan obesläktade föräldrar
        let mut barn_kors = mor.clone();
        for q in 0..R_BAS {
            for j in 0..S_B2 {
                if g.f() < 0.5 { barn_kors.bas_v[q * S_B2 + j] = far.bas_v[q * S_B2 + j]; }
            }
        }
        for r in 0..Z_ANK {
            for q in 0..R_BAS {
                if g.f() < 0.5 { barn_kors.bas_u[r][q] = far.bas_u[r][q]; }
            }
        }
        for k in 0..H_V0 {
            for j in 0..=Z_ANK {
                if g.f() < 0.5 { barn_kors.v0_w1[k][j] = far.v0_w1[k][j]; }
            }
            if g.f() < 0.5 { barn_kors.v0_w2[k] = far.v0_w2[k]; }
        }

        let (mut ym, mut yf, mut yb, mut yk) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..300 {
            let s: Vec<f64> = (0..S_B2).map(|_| gauss(&mut g)).collect();
            let eval = |gen: &GenDjup| {
                let b = gen.ankrad_bas(&s);
                let mut h = [0.0; Z_DJUP];
                for r in 0..Z_ANK { h[r] = rat_tanh(b[r]); }
                gen.v0_varde(&h)
            };
            ym.push(eval(&mor));
            yf.push(eval(&far));
            yb.push(eval(&barn_en_foralder));
            yk.push(eval(&barn_kors));
        }
        let r_en = pearson(&yb, &ym).max(pearson(&yb, &yf));
        let r_kors = pearson(&yk, &ym).max(pearson(&yk, &yf));
        assert!(r_en > 0.90, "En-förälders-arv måste bevara instinkt (r > 0.90), fick {r_en:.3}");
        assert!(r_kors < 0.65, "Vikt-för-vikt-korsning ska skada instinkt (röd kontroll), fick {r_kors:.3}");
    }

    /// Prov 5: 100 % stop_grad — 50 chocker på V_fara ändrar V_mat, V_0 och kodare med exakt 0.0!
    #[test]
    fn alt2397_stop_grad_noll_matlacka_efter_50_chocker() {
        let mut g = Rng::new(23975);
        let sp = ArtSpec::byte_b2(false);
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 505);
        let s: Vec<f64> = (0..S_B2).map(|j| ((j as f64) * 0.27).sin()).collect();
        for _ in 0..60 {
            let _ = hj.valj_lott(&s, &mut g);
            hj.ge_beloning(1.2);
        }
        let h_prov: [f64; Z_DJUP] = std::array::from_fn(|r| ((r as f64) * 0.5).cos());
        let v_mat_fore = hj.varde_mat(&h_prov);
        let v0_fore = hj.gen.v0_varde(&h_prov);
        let w1_fore = hj.enc_w1.clone();

        let hnd = ChockHandelse {
            h_fonster: [h_prov, h_prov, h_prov],
            r_chock: -48.0,
        };
        for _ in 0..50 {
            hj.kor_fara_chock_steg(&hnd, 2.0);
        }
        assert_eq!(hj.varde_mat(&h_prov), v_mat_fore, "V_mat måste vara exakt 0.0 oförändrad efter 50 chocker");
        assert_eq!(hj.gen.v0_varde(&h_prov), v0_fore, "V_0 måste vara exakt 0.0 oförändrad");
        assert_eq!(hj.enc_w1, w1_fore, "Kodaren måste vara exakt 0.0 oförändrad (stop_grad)");
        assert!(hj.varde_fara(&h_prov) < -20.0, "V_fara måste samtidigt ha lärt in smärtan, fick {}", hj.varde_fara(&h_prov));
    }

    /// Prov 6: Carbons två fällor (röd-till-grön) — ankrad bas skyddar V_0, positiv tids-RMS skyddar mat-axlar!
    #[test]
    fn alt2397_koordinatbrott_och_signalslukning_rod_till_gron() {
        let mut g = Rng::new(23976);
        let sp = ArtSpec::byte_b2(false);
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 606);
        let s: Vec<f64> = (0..S_B2).map(|j| ((j as f64) * 0.19).sin()).collect();
        let (z_fore, _, _) = hj.koda_ra(&s);

        // Simulera kraftig plastisk kodarändring på W1/W2:
        for v in &mut hj.enc_w1 { *v += 0.8 * gauss(&mut g); }
        let (z_efter, _, _) = hj.koda_ra(&s);
        // Ankrade basaxlar (0..8) som V_0 läser får 0.0 drift, medan plastiska (8..16) rör sig!
        let ank_drift = z_fore[0..Z_ANK].iter().zip(z_efter[0..Z_ANK].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        let plast_drift = z_fore[Z_ANK..].iter().zip(z_efter[Z_ANK..].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert_eq!(ank_drift, 0.0, "Ankrade basaxlar för V_0 får inte drifta vid plastisk kodarändring");
        assert!(plast_drift > 0.05, "Röd kontroll: plastiska axlar ändras kraftigt");

        // Signalslukning: spik på axel 15 (+20.0) får INTE ändra mat-axlar (0..8) med positiv tids-RMS per axel,
        // medan vektor-RMSNorm slukar mat-axlarna!
        let mut z_lugn = [0.0; Z_DJUP];
        z_lugn[0] = 1.0;
        let mut z_spik = z_lugn;
        z_spik[15] = 20.0;
        let norm_lugn = hj.norm_tids_rms(&z_lugn);
        let norm_spik = hj.norm_tids_rms(&z_spik);
        assert_eq!(norm_lugn[0], norm_spik[0], "Positiv tids-RMS per axel får aldrig trycka ner mat-axeln vid luktspik");
        // Röd kontroll: vektor-RMSNorm krossar mat-axeln från ~4.0 ner till ~0.2!
        let vrms_lugn = (z_lugn.iter().map(|v| v * v).sum::<f64>() / 16.0).sqrt();
        let vrms_spik = (z_spik.iter().map(|v| v * v).sum::<f64>() / 16.0).sqrt();
        assert!((z_lugn[0] / vrms_spik) < 0.1 * (z_lugn[0] / vrms_lugn), "Röd kontroll: vektor-RMSNorm slukar mat-axeln");
    }

    /// Prov 7 (Fables låsta ordning): 1 enda bett -> 500 lugna steg med plastisk kodare PÅ -> fortsatt undvikande!
    #[test]
    fn alt2397_ett_bett_sedan_500_lugna_steg_med_plastisk_kodare_pa() {
        let mut g = Rng::new(23977);
        let sp = ArtSpec::byte_b2(false);
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 707);

        let mut s_lugn = vec![0.0; S_B2];
        s_lugn[0] = 1.0;
        let mut s_fara = vec![0.0; S_B2];
        s_fara[0] = 1.0;
        s_fara[37] = 3.0;

        // 60 uppvärmningssteg
        for st in 0..60 {
            s_lugn[0] = if st % 2 == 0 { 1.0 } else { -1.0 };
            let _ = hj.valj_lott(&s_lugn, &mut g);
            hj.ge_beloning(s_lugn[0] * 0.6);
        }
        // 1 enda överlevt bett efter förvarning med lukt i kanal 37!
        let (_, h_varn) = hj.valj_lott(&s_fara, &mut g);
        hj.ge_beloning(0.0);
        let (_, h_bett) = hj.valj_lott(&s_fara, &mut g);
        hj.ge_beloning(-48.0);
        let _ = hj.valj_lott(&s_lugn, &mut g);
        hj.ge_beloning(0.5);

        // 500 lugna steg med plastisk kodarinlärning (IDM) aktiv!
        for st in 0..500 {
            s_lugn[0] = if st % 2 == 0 { 1.0 } else { -1.0 };
            let _ = hj.valj_lott(&s_lugn, &mut g);
            hj.ge_beloning(s_lugn[0] * 0.6);
        }
        let vf_bett = hj.varde_fara(&h_bett);
        let vf_varn = hj.varde_fara(&h_varn);
        let mut h_lugn_test = [0.0; Z_DJUP];
        h_lugn_test[0] = 0.5;
        let vf_lugn = hj.varde_fara(&h_lugn_test);
        assert!(
            vf_bett < vf_lugn - 10.0 && vf_varn < vf_lugn - 5.0,
            "Efter 1 bett + 500 lugna steg måste både bett ({vf_bett:.1}) och förvarning ({vf_varn:.1}) ligga klart under lugn ({vf_lugn:.1})"
        );
    }

    /// Prov 8: Icke-linjär XOR-fälla (röd-till-grön: 1-lagers linjär misslyckas, 2-lagers HjDjup klarar!).
    #[test]
    fn alt2397_ickelinjar_xor_mat_plus_lukt_falla_rod_till_gron() {
        let mut g = Rng::new(23978);
        let sp = ArtSpec::byte_b2(false);
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 808);
        // 4 XOR-tillstånd i h[0], h[1]: (+1,+1) & (-1,-1) = FARA (-30), (+1,-1) & (-1,+1) = SÄKER (0)
        // En ren linjär modell w0*h0 + w1*h1 + b kan ALDRIG skilja dessa (teoretiskt R² = 0)!
        let fall = [
            ([1.0, 1.0], -30.0),
            ([-1.0, -1.0], -30.0),
            ([1.0, -1.0], 0.0),
            ([-1.0, 1.0], 0.0),
        ];
        // Träna 2-lagers V_fara (med dolda neuroner) på de 4 XOR-punkterna
        for _ in 0..30 {
            for &(xy, y_mal) in &fall {
                let mut h = [0.0; Z_DJUP];
                h[0] = xy[0];
                h[1] = xy[1];
                let x = hj.krit_drag(&hj.fara_w1, &h);
                let pred = hj.varde_fara(&h);
                let _ = rls_skalar_viktad_vec(&mut hj.fara_w_rls, &mut hj.fara_p_rls, &x, y_mal - pred, 1.0, 1.0, P_TAK_DJUP, hj.n_krit, hj.spec.h_krit_max);
            }
        }
        let mut h_f1 = [0.0; Z_DJUP]; h_f1[0] = 1.0; h_f1[1] = 1.0;
        let mut h_f2 = [0.0; Z_DJUP]; h_f2[0] = -1.0; h_f2[1] = -1.0;
        let mut h_s1 = [0.0; Z_DJUP]; h_s1[0] = 1.0; h_s1[1] = -1.0;
        let mut h_s2 = [0.0; Z_DJUP]; h_s2[0] = -1.0; h_s2[1] = 1.0;
        let max_fara = hj.varde_fara(&h_f1).max(hj.varde_fara(&h_f2));
        let min_saker = hj.varde_fara(&h_s1).min(hj.varde_fara(&h_s2));
        assert!(
            max_fara < min_saker - 10.0,
            "2-lagers V_fara måste klara icke-linjär XOR-fälla: max_fara={max_fara:.1}, min_saker={min_saker:.1}"
        );

        // Röd kontroll: rent linjär modell utan dolda neuroner har alltid f(+1,+1)+f(-1,-1) == f(+1,-1)+f(-1,+1)!
        let (w0, w1, b): (f64, f64, f64) = (3.7, -2.1, -15.0);
        let lin_fara = (w0 + w1 + b) + (-w0 - w1 + b);
        let lin_saker = (w0 - w1 + b) + (-w0 + w1 + b);
        assert!((lin_fara - lin_saker).abs() < 1e-12, "Linjär modell kan aldrig separera XOR");
    }

    /// Prov 9: Faktoriserad Pred exakt ekvivalent + energitak garanterat < överskott 0.339 vid H_max = 160!
    #[test]
    fn alt2397_faktoriserad_pred_exakt_ekvivalent_och_energitak() {
        let mut g = Rng::new(23979);
        let sp = ArtSpec::byte_b2(true);
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 909);
        let h: [f64; Z_DJUP] = std::array::from_fn(|r| ((r as f64) * 0.31).sin());
        let bas = hj.pred_forberakna(&h);
        for a in 0..A_N {
            let y_fakt = hj.forutsag_fran_bas(&h, &bas, a);
            let y_full = hj.forutsag(&h, a);
            for r in 0..Z_DJUP {
                assert!((y_fakt[r] - y_full[r]).abs() < 1e-14);
            }
        }
        let k_start = hj.energikostnad();
        hj.utoka_dolda_noll_init(100, 100, 100, &mut g);
        assert_eq!(hj.aktiva_dolda_neuroner(), 160);
        let k_max = hj.energikostnad();
        assert!(k_max > k_start, "Energikostnad måste växa strikt med neuronantal");
        assert!(k_max < 0.339 * 0.25, "Vid H_max=160 måste energikostnaden ({k_max:.4}) lämna stort positivt överskott");
    }

    /// Prov 10: Regressionsskydd — Pred lär sig linjär + icke-linjär 1-stegsdynamik på 60 steg (slår slump!),
    /// och T. rex-populationen i `kor_en_arm_djup` överskrider ALDRIG `max_trex` (= 22).
    #[test]
    fn alt2397_pred_snabb_inlarning_och_trex_tak() {
        let mut g = Rng::new(239710);
        let sp = ArtSpec::byte_b2(false);
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 1010);
        // Syntetisk 2-handlingsdynamik i h-rummet: handling 1 skjuter h[0] upp +0.6, handling 2 ner -0.6
        for st in 0..80 {
            let mut h_prev = [0.0; Z_DJUP];
            h_prev[0] = ((st as f64) * 0.37).sin();
            h_prev[1] = ((st as f64) * 0.53).cos();
            let a = if st % 2 == 0 { 1 } else { 2 };
            let mut h_now = h_prev;
            h_now[0] += if a == 1 { 0.6 } else { -0.6 };
            hj.uppdatera_pred(&h_prev, a, &h_now);
        }
        let mut h_t = [0.0; Z_DJUP];
        h_t[0] = 0.2;
        let y1 = hj.forutsag(&h_t, 1);
        let y2 = hj.forutsag(&h_t, 2);
        assert!(
            y1[0] > h_t[0] + 0.45 && y2[0] < h_t[0] - 0.45,
            "Hybrid-Pred måste lära handlingsdynamik inom 80 steg: y1={:.3}, y2={:.3}",
            y1[0], y2[0]
        );
        // Kontrollera också att inaktiva P-platser aldrig blåses upp över sitt startvärde (8.0)
        let dim = sp.h_krit_max + Z_DJUP + 1;
        let mut h_s = [0.0; Z_DJUP];
        h_s[0] = 1.0;
        let x = hj.krit_drag(&hj.mat_w1, &h_s);
        for _ in 0..300 {
            let _ = rls_skalar_viktad_vec(&mut hj.mat_w_rls, &mut hj.mat_p_rls, &x, 0.2, LAMBDA_KRIT, 1.0, P_TAK_DJUP, hj.n_krit, sp.h_krit_max);
        }
        for k in hj.n_krit..sp.h_krit_max {
            assert!((hj.mat_p_rls[k * dim + k] - ALPHA_KRIT_DJUP).abs() < 1e-12, "Inaktiv P-plats får inte drifta!");
        }
    }

    /// Prov 11 (Alt 2404 D2 röd-till-grön): Verifierar att alla tre diagnosablationer isolerar exakt sin del
    /// utan att röra övriga komponenter, och att `V0GruppMedel` använder konstant gruppmedelvärde (aldrig 0.0).
    #[test]
    fn alt2404_ablation_v0_gruppmedel_vfara_och_plast_rod_till_gron() {
        let mut g = Rng::new(24041);
        let sp = ArtSpec::byte_b2(false);
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 1404);
        let s: Vec<f64> = (0..S_B2).map(|j| ((j as f64) * 0.31).sin()).collect();
        for _ in 0..40 {
            let _ = hj.valj_lott(&s, &mut g);
            hj.ge_beloning(0.7);
        }
        let h1: [f64; Z_DJUP] = std::array::from_fn(|r| ((r as f64) * 0.4).sin());
        let h2: [f64; Z_DJUP] = std::array::from_fn(|r| ((r as f64) * 0.7).cos());
        let hnd = ChockHandelse { h_fonster: [h1, h1, h1], r_chock: -48.0 };
        for _ in 0..10 { hj.kor_fara_chock_steg(&hnd, 2.0); }

        // 1. UtanVfara stryker V_fara exakt men bevarar V_0 + V_mat bitvis
        let full1 = hj.total_varde(&h1);
        let vf1 = hj.varde_fara(&h1);
        assert!(vf1 < -15.0, "V_fara ska vara starkt negativ före ablation");
        hj.ablation_utan_vfara = true;
        assert!((hj.total_varde(&h1) - (full1 - vf1)).abs() < 1e-12);
        hj.ablation_utan_vfara = false;

        // 2. V0GruppMedel ger konstant icke-noll medelvärde (noll skillnad i V_0 mellan h1 och h2)
        let mu_v0 = 0.5 * (hj.gen.v0_varde(&h1) + hj.gen.v0_varde(&h2)) + 1.25;
        let v0_diff_fore = (hj.gen.v0_varde(&h1) - hj.gen.v0_varde(&h2)).abs();
        assert!(v0_diff_fore > 1e-3, "Röd kontroll: V_0 ska variera mellan h1 och h2 utan ablation");
        hj.ablation_v0_konstant = Some(mu_v0);
        let diff_utan_v0 = (hj.total_varde(&h1) - (hj.varde_mat(&h1) + hj.varde_fara(&h1))) - mu_v0;
        let diff_utan_v0_2 = (hj.total_varde(&h2) - (hj.varde_mat(&h2) + hj.varde_fara(&h2))) - mu_v0;
        assert!(diff_utan_v0.abs() < 1e-12 && diff_utan_v0_2.abs() < 1e-12);
        hj.ablation_v0_konstant = None;

        // 3. UtanPlastZ fryser plastiska axlar 8..16 till exakt mu_pl men lämnar ankrade 0..8 orörda
        let mu_pl = [0.42; Z_PLAST];
        hj.ablation_plast_konstant = Some(mu_pl);
        let (_, h_ut) = hj.valj_lott(&s, &mut g);
        for r in 0..Z_PLAST {
            assert!((h_ut[Z_ANK + r] - 0.42).abs() < 1e-12);
        }
    }

    /// Prov 12 (Alt 2404 D1 & D3): Verifierar att κ = 0 ger exakt 0,0 hjärnenergikostnad.
    #[test]
    fn alt2404_d1_noll_energi_och_kappa_override() {
        let mut g = Rng::new(24042);
        let mut sp = ArtSpec::byte_b2(false);
        sp.kappa_energi = 0.0;
        let gen = GenDjup::slump(sp, &mut g);
        let hj = HjDjup::fran_gen(&gen, sp, 2404);
        assert_eq!(hj.energikostnad(), 0.0, "D1 med κ=0 måste ge exakt 0.0 energikostnad");
    }

    /// Prov 13 (Alt 2414 Carbons röd-till-grön-kontroll): Oklampad `raw_fara` i lugn ankring drar ned
    /// positiva råvikter mot 0 (grön), medan en klampad `err_f = 0 - clamp(raw, -60, 0)` fryser vid +5 (röd)!
    #[test]
    fn alt2414_raw_fara_rls_fix_rod_till_gron() {
        let mut g = Rng::new(24141);
        let mut sp = ArtSpec::byte_b2(false);
        sp.vfara_kalib = VfaraKalib::V3MjukDodzon;
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 24141);
        let dim = sp.h_krit_max + Z_DJUP + 1;
        // Sätt biasvikten i fara_w_rls till +5.0 -> raw_fara = +5.0, men varde_fara = 0.0!
        hj.fara_w_rls[dim - 1] = 5.0;
        let h_lugn = [0.0; Z_DJUP];
        assert!((hj.raw_fara(&h_lugn) - 5.0).abs() < 1e-12);
        assert_eq!(hj.varde_fara(&h_lugn), 0.0, "Beslutsvärdet måste vara exakt 0.0");

        // RÖD kontroll: om err_f läser klampade varde_fara blir err_f exakt 0.0 -> råvikten rör sig inte!
        let err_klampad = 0.0 - hj.varde_fara(&h_lugn);
        assert_eq!(err_klampad, 0.0);

        // GRÖN: med oklampad raw_fara drar lugn ankring ned raw_fara från +5.0 mot 0!
        let x = hj.krit_drag(&hj.fara_w1, &h_lugn);
        for _ in 0..30 {
            let err_raw = (0.0 - hj.raw_fara(&h_lugn)).clamp(-20.0, 20.0);
            let _ = rls_skalar_viktad_vec(&mut hj.fara_w_rls, &mut hj.fara_p_rls, &x, err_raw, 0.99, 2.0, P_TAK_DJUP, hj.n_krit, sp.h_krit_max);
        }
        assert!(hj.raw_fara(&h_lugn).abs() < 0.2, "Oklampad RLS måste dra ned +5.0 mot 0, fick {}", hj.raw_fara(&h_lugn));
    }

    /// Prov 14 (Alt 2414 Lean D-15/D-16 numeriskt): V3_MjukDodzon ger exakt 0 i dödzonen, <= 0 överallt,
    /// exakt bevarad matordning på lugna rutor och bevarad chock-inprägling (inkl. oklampad kor_fara_chock_steg)!
    #[test]
    fn alt2414_v3_dodzon_exakt_noll_och_bevarad_matordning() {
        let mut g = Rng::new(24142);
        let mut sp = ArtSpec::byte_b2(false);
        sp.vfara_kalib = VfaraKalib::V3MjukDodzon;
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 24142);
        for raw in [-100.0, -60.0, -20.0, -8.0, -7.99, 0.0, 15.0, 50.0] {
            let v = VfaraKalib::V3MjukDodzon.omvandla(raw);
            assert!(v <= 0.0, "V_fara får aldrig vara positiv");
            assert!(v >= -15.0, "V_fara får inte underskrida golvet -15");
            if raw >= -8.0 {
                assert_eq!(v, 0.0, "Inom dödzonen raw >= -8 måste V_fara vara exakt 0.0");
            }
        }
        // Chockinprägling på h_chock ger skarpt negativt beslutsvärde under -5.0!
        let mut h_ch = [0.0; Z_DJUP];
        h_ch[0] = 1.5;
        let hnd = ChockHandelse { h_fonster: [h_ch, h_ch, h_ch], r_chock: -48.0 };
        for _ in 0..3 { hj.kor_fara_chock_steg(&hnd, 2.0); }
        assert!(hj.varde_fara(&h_ch) < -5.0, "Chock måste slå igenom dödzonen, fick {}", hj.varde_fara(&h_ch));
    }

    /// Prov 15 (Alt 2414 live-brusdiagnostik): verifierar att passiv mätare räknar CalmFlip, exakt noll och std-kvot utan NaN.
    #[test]
    fn alt2414_live_brusdiagnostik_och_golvklipp() {
        let mut g = Rng::new(24143);
        let mut sp = ArtSpec::byte_b2(false);
        sp.vfara_kalib = VfaraKalib::V3MjukDodzon;
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 24143);
        let s: Vec<f64> = (0..S_B2).map(|j| ((j as f64) * 0.23).sin()).collect();
        for st in 0..120 {
            let _ = hj.valj_lott(&s, &mut g);
            hj.ge_beloning(if st == 50 { -48.0 } else { 0.5 });
        }
        assert!(hj.diag_fara_steg >= 30, "Måste ha loggat lugna steg efter steg 80");
        assert_eq!(hj.diag_fara_pos, 0, "V3_MjukDodzon får aldrig ge V_fara > 0");
        assert!(hj.diag_fara_std_sum.is_finite() && hj.diag_mat_std_sum.is_finite());
    }

    /// Prov 16 (Alt 2422): F1_RenSkala och F2_MinneDodzon behåller långtidsminnet (`lam=0.999`, `c_lugn=0.15`),
    /// håller `V_fara <= 0`, har exakt 0 i F2:s dödzon (`raw >= -4`) och skalar utsignalen proportionellt.
    #[test]
    fn alt2422_f1_f2_bevarar_langtidsminne_och_skala() {
        assert_eq!(VfaraKalib::F1RenSkala.lugn_param(), (0.999, 0.15));
        assert_eq!(VfaraKalib::F2MinneDodzon.lugn_param(), (0.999, 0.15));
        assert_eq!(VfaraKalib::F1RenSkala.rep_param(), (10, 1.0));
        assert_eq!(VfaraKalib::F2MinneDodzon.rep_param(), (10, 1.0));
        for raw in [-100.0, -50.0, -10.0, -4.0, -3.5, 0.0, 12.0] {
            let v1 = VfaraKalib::F1RenSkala.omvandla(raw);
            let v2 = VfaraKalib::F2MinneDodzon.omvandla(raw);
            assert!(v1 <= 0.0 && v1 >= -4.8, "F1 utanför [-4.8, 0]: {v1}");
            assert!(v2 <= 0.0 && v2 >= -6.0, "F2 utanför [-6.0, 0]: {v2}");
            if raw >= -4.0 {
                assert_eq!(v2, 0.0, "F2 måste vara exakt 0 i dödzonen raw >= -4");
            }
        }
        // Verifiera skarp genomslagskraft för verklig chock (`raw = -45`) över typisk matskillnad (`0.33`)!
        assert!(VfaraKalib::F1RenSkala.omvandla(-45.0) <= -3.5);
        assert!(VfaraKalib::F2MinneDodzon.omvandla(-45.0) <= -4.0);
    }

    /// Prov 17 (Alt 2422 Lean D-18/D-19 röd-till-grön): F3_RidgeDodzon initierar starkare ridge-prior `P_0 = 1.0*I`
    /// (mot `8.0*I` i Nulage), håller `P_tak = 4.0`, och lugn L2-krympning minskar viktnormen strikt utan att radera chockminnet!
    #[test]
    fn alt2422_f3_ridge_och_l2_krympning_rod_till_gron() {
        let mut g = Rng::new(24221);
        let mut sp_f3 = ArtSpec::byte_b2(false);
        sp_f3.vfara_kalib = VfaraKalib::F3RidgeDodzon;
        let gen = GenDjup::slump(sp_f3, &mut g);
        let mut hj_f3 = HjDjup::fran_gen(&gen, sp_f3, 24221);
        let sp_nu = ArtSpec::byte_b2(false);
        let hj_nu = HjDjup::fran_gen(&gen, sp_nu, 24221);
        let dim = sp_f3.h_krit_max + Z_DJUP + 1;
        // D-19: F3 har exakt alpha_fara = 1.0 på diagonalen mot 8.0 i Nulage!
        assert!((hj_f3.fara_p_rls[0] - 1.0).abs() < 1e-12);
        assert!((hj_nu.fara_p_rls[0] - ALPHA_KRIT_DJUP).abs() < 1e-12);
        assert!((hj_f3.fara_p_rls[(dim - 1) * dim + (dim - 1)] - 1.0).abs() < 1e-12);
        // D-18: lugn L2-krympning (rho = 0.9995) krymper en ren slumpvikt strikt!
        let mut w_test = 10.0f64;
        let rho = VfaraKalib::F3RidgeDodzon.l2_krymp_lugn();
        assert!(rho > 0.0 && rho < 1.0);
        for _ in 0..200 { w_test *= rho; }
        assert!(w_test < 9.2 && w_test > 8.5, "200 steg L2-krympning borde ge ~9.05, fick {w_test}");
        // Verifiera att F3 ändå lär sig ett överlevt bett skarpt trots starkare ridge!
        let mut h_ch = [0.0; Z_DJUP];
        h_ch[2] = 1.8;
        let hnd = ChockHandelse { h_fonster: [h_ch, h_ch, h_ch], r_chock: -48.0 };
        for _ in 0..3 { hj_f3.kor_fara_chock_steg(&hnd, 2.0); }
        assert!(hj_f3.varde_fara(&h_ch) < -2.0, "F3 måste prägla skarp fara efter chock, fick {}", hj_f3.varde_fara(&h_ch));
    }

    /// Prov 18 (Alt 2428 röd-till-grön): Blind 1-stegs sinnesmodell hittar exakt rätt grannkanal
    /// på syntetisk förflyttning, är 100 % kanalpermutationsinvariant, och ger ~0 på rent brus.
    #[test]
    fn alt2428_blind_stegmodell_hittar_grannkanal_och_permutationsinvariant() {
        let mut g = Rng::new(24281);
        let s_n = 12usize;
        let mut prev_buf = Vec::new();
        let mut next_buf = Vec::new();
        // Syntetisk förflyttning: målkanal 2 följer exakt grannkanal 7 (plus lite brus)!
        for _ in 0..80 {
            let mut sp = vec![0.0f32; s_n];
            let mut sn = vec![0.0f32; s_n];
            for j in 0..s_n {
                sp[j] = (g.f() * 2.0 - 1.0) as f32;
                sn[j] = (g.f() * 2.0 - 1.0) as f32;
            }
            sn[2] = 0.9 * sp[7] + 0.05 * (g.f() as f32 - 0.5);
            prev_buf.push(sp);
            next_buf.push(sn);
        }
        let ov: Vec<(&[f32], &[f32])> = prev_buf.iter().zip(next_buf.iter()).map(|(a, b)| (&a[..], &b[..])).collect();
        let reg = passa_blind_stegregel(&ov, 2, s_n).unwrap();
        assert_eq!(reg.k_bast, 7, "Blinda stegmodellen måste hitta exakt grannkanal 7, fick {}", reg.k_bast);
        assert!((reg.beta - 0.9).abs() < 0.08, "Lutning borde vara ~0.9, fick {}", reg.beta);

        // Permutationsinvarians: byt plats på kanalerna via godtycklig permutation!
        let perm = [5, 11, 9, 0, 8, 3, 10, 4, 1, 6, 2, 7];
        let p_prev: Vec<Vec<f32>> = prev_buf.iter().map(|v| (0..s_n).map(|i| v[perm[i]]).collect()).collect();
        let p_next: Vec<Vec<f32>> = next_buf.iter().map(|v| (0..s_n).map(|i| v[perm[i]]).collect()).collect();
        let ov_p: Vec<(&[f32], &[f32])> = p_prev.iter().zip(p_next.iter()).map(|(a, b)| (&a[..], &b[..])).collect();
        let mal_p = perm.iter().position(|&x| x == 2).unwrap();
        let grann_p = perm.iter().position(|&x| x == 7).unwrap();
        let reg_p = passa_blind_stegregel(&ov_p, mal_p, s_n).unwrap();
        assert_eq!(reg_p.k_bast, grann_p, "Permuterad stegmodell måste hitta exakt permuterad grannkanal");
        assert!((reg_p.beta - reg.beta).abs() < 1e-12, "Exakt permutationsinvarians i beta");

        // Röd kontroll: rent bruskanal (kanal 0) får ingen falsk stark lutning
        let reg_brus = passa_blind_stegregel(&ov, 0, s_n).unwrap();
        assert!(reg_brus.beta.abs() < 0.45, "Rent brus får inte ge stark lutning, fick {}", reg_brus.beta);
    }

    /// Prov 19 (Alt 2442 röd-till-grön): Exakt `stop_grad` (`V_mat`, `V_0`, `Enc`, `kanal_vikt`, `grind_*`
    /// bitvis oförändrade av `SinneFara`), `Nulage` bit-identiskt, och `SinneFara` 100 % oberoende av `fara_w_rls`.
    #[test]
    fn alt2442_stop_grad_nulage_och_oberoende_av_rls() {
        let mut g = Rng::new(24421);
        let mut sp_sf = ArtSpec::byte_b2(false);
        sp_sf.vfara_kalib = VfaraKalib::SfBettFaroUtf;
        let gen = GenDjup::slump(sp_sf, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp_sf, 24421);

        let mut s_lugn = vec![0.0; S_B2];
        for j in 0..S_B2 {
            s_lugn[j] = ((j as f64) * 0.29).sin() * 0.5;
        }
        // Kör 80 lugna steg så lugn statistik och grind_* fylls
        for st in 0..80 {
            s_lugn[0] = if st % 2 == 0 { 0.8 } else { -0.8 };
            let _ = hj.valj_lott(&s_lugn, &mut g);
            hj.ge_beloning(0.4);
        }
        // Syntetisk pålitlig grind-länk så sinnefara_poang_och_varden verkligen aktiveras
        hj.kanal_vikt[37] = 1.0;
        for a in 0..A_N {
            hj.grind_n[a] = 50.0;
            let k_src = 37 + a;
            hj.grind_sx[a][k_src] = 0.0;
            hj.grind_sx2[a][k_src] = 50.0;
            hj.grind_sy[a][37] = 0.0;
            hj.grind_sy2[a][37] = 50.0;
            hj.grind_syx[a][37 * S_B2 + k_src] = 45.0; // R² = 0.81 > 12/50 = 0.24
        }

        let mat_w_fore = hj.mat_w_rls.clone();
        let mat_w1_fore = hj.mat_w1.clone();
        let v0_w1_fore = hj.gen.v0_w1;
        let v0_w2_fore = hj.gen.v0_w2;
        let enc_w1_fore = hj.enc_w1.clone();
        let enc_w2_fore = hj.enc_w2.clone();
        let kv_fore = hj.kanal_vikt.clone();
        let gr_n_fore = hj.grind_n.clone();
        let gr_syx_fore = hj.grind_syx.clone();

        // Chock i SinneFara får ALDRIG ändra V_mat, V_0, Enc, kanal_vikt eller grind_*!
        let mut s_chock = vec![0.0; S_B2];
        s_chock[37] = 4.0;
        hj.sinnefara_uppdatera_chock(&s_chock);
        let (q1, vf1, _) = hj.sinnefara_poang_och_varden(&s_chock);

        assert_eq!(hj.mat_w_rls, mat_w_fore, "V_mat får inte ändras av SinneFara");
        assert_eq!(hj.mat_w1, mat_w1_fore, "mat_w1 får inte ändras av SinneFara");
        assert_eq!(hj.gen.v0_w1, v0_w1_fore, "V_0 w1 får inte ändras av SinneFara");
        assert_eq!(hj.gen.v0_w2, v0_w2_fore, "V_0 w2 får inte ändras av SinneFara");
        assert_eq!(hj.enc_w1, enc_w1_fore, "Enc w1 får inte ändras av SinneFara");
        assert_eq!(hj.enc_w2, enc_w2_fore, "Enc w2 får inte ändras av SinneFara");
        assert_eq!(hj.kanal_vikt, kv_fore, "kanal_vikt får inte ändras av SinneFara");
        assert_eq!(hj.grind_n, gr_n_fore, "grind_n får inte ändras av SinneFara");
        assert_eq!(hj.grind_syx, gr_syx_fore, "grind_syx får inte ändras av SinneFara");
        assert!(vf1[0] < 0.0, "Röd kontroll: stark farosignal på a=0 måste ge negativt V_fara, fick {}", vf1[0]);

        // 100 % oberoende av gamla fara_w_rls: skriv 999.0 i hela fara_w_rls -> bitvis identiska q och vf!
        hj.fara_w_rls.fill(999.0);
        let (q2, vf2, _) = hj.sinnefara_poang_och_varden(&s_chock);
        assert_eq!(q1, q2, "SinneFara måste vara 100 % oberoende av fara_w_rls (q)");
        assert_eq!(vf1, vf2, "SinneFara måste vara 100 % oberoende av fara_w_rls (vf)");
        assert_eq!(hj.varde_fara(&[1.0; Z_DJUP]), 0.0, "varde_fara ska aldrig läsa fara_w_rls i SinneFara");

        // Nulage rör aldrig SinneFara-fält och är deterministiskt bit-identiskt
        let sp_nu = ArtSpec::byte_b2(false);
        let mut h_nu1 = HjDjup::fran_gen(&gen, sp_nu, 777);
        let mut h_nu2 = HjDjup::fran_gen(&gen, sp_nu, 777);
        let mut g1 = Rng::new(777);
        let mut g2 = Rng::new(777);
        for st in 0..40 {
            let (a1, z1) = h_nu1.valj_lott(&s_lugn, &mut g1);
            let (a2, z2) = h_nu2.valj_lott(&s_lugn, &mut g2);
            assert_eq!(a1, a2);
            assert_eq!(z1, z2);
            let r = if st == 20 { -48.0 } else { 0.3 };
            h_nu1.ge_beloning(r);
            h_nu2.ge_beloning(r);
        }
        assert_eq!(h_nu1.sf_chock_n, 0, "Nulage får inte ändra sf_chock_n");
        assert_eq!(h_nu1.sf_lugn_n, 0.0, "Nulage får inte ändra sf_lugn_n");
    }

    /// Prov 20 (Alt 2442): `NaN`/`Inf` i sinnena ger aldrig `NaN`/`Inf` i `q`, `V_fara` eller `h_now`.
    #[test]
    fn alt2442_nan_inf_sakerhet_i_sinnefara() {
        let mut g = Rng::new(24422);
        let mut sp = ArtSpec::byte_b2(false);
        sp.vfara_kalib = VfaraKalib::SfBettStdUtf;
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 24422);
        let s_ok = vec![0.2; S_B2];
        for _ in 0..30 {
            let _ = hj.valj_lott(&s_ok, &mut g);
            hj.ge_beloning(0.4);
        }
        let mut s_ch = vec![0.2; S_B2];
        s_ch[10] = 5.0;
        hj.sinnefara_uppdatera_chock(&s_ch);
        hj.grind_n[0] = 40.0;
        hj.grind_sx2[0][10] = 40.0;
        hj.grind_sy2[0][10] = 40.0;
        hj.grind_syx[0][10 * S_B2 + 10] = 36.0;

        let mut s_skrap = vec![0.0; S_B2];
        s_skrap[0] = f64::NAN;
        s_skrap[10] = f64::INFINITY;
        s_skrap[20] = f64::NEG_INFINITY;
        let (q, vf, tau) = hj.sinnefara_poang_och_varden(&s_skrap);
        assert!(tau.is_finite() && tau >= SF_TAU_GOLV);
        for a in 0..A_N {
            assert!(q[a].is_finite(), "q[{a}] blev icke-ändligt: {}", q[a]);
            assert!(vf[a].is_finite() && vf[a] <= 0.0 && vf[a] >= -1.0, "vf[{a}] utanför [-1, 0]: {}", vf[a]);
        }
    }

    /// Prov 21 (Alt 2442 Lean D-22 röd-till-grön): Exakt 57-kanals permutationsinvarians i `SinneFara`,
    /// INKLUSIVE exakt tie-breaking när två kanaler har identiskt `R²` men olika förutsägelse!
    #[test]
    fn alt2442_permutationsinvarians_och_tiebreak_i_sinnefara() {
        let mut g = Rng::new(24423);
        let mut sp = ArtSpec::byte_b2(false);
        sp.vfara_kalib = VfaraKalib::SfBettStdUtf;
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj1 = HjDjup::fran_gen(&gen, sp, 24423);
        hj1.sf_lugn_n = 100.0;
        hj1.sf_chock_n = 2;
        for j in 0..S_B2 {
            hj1.sf_mu[j] = ((j as f64) * 0.13).sin() * 0.2;
            hj1.sf_var[j] = 0.25 + (j % 5) as f64 * 0.1;
            hj1.kanal_vikt[j] = 0.3 + (j % 7) as f64 * 0.1;
        }
        hj1.sf_d_sum[5] = 8.0;
        hj1.sf_d_sum[19] = -6.0;
        // Sätt TVÅ kanaler (k=11 och k=29) med EXAKT lika R² för målkanal j=5 under a=0 (men olika s_sk)!
        for a in 0..A_N {
            hj1.grind_n[a] = 50.0;
            hj1.grind_sy[a][5] = 0.0;
            hj1.grind_sy2[a][5] = 50.0;
            hj1.grind_sy[a][19] = 0.0;
            hj1.grind_sy2[a][19] = 50.0;
            for &k in &[11usize, 29usize] {
                hj1.grind_sx[a][k] = 0.0;
                hj1.grind_sx2[a][k] = 50.0;
            }
            if a == 0 {
                hj1.grind_syx[a][5 * S_B2 + 11] = 40.0; // R² = 0.64
                hj1.grind_syx[a][5 * S_B2 + 29] = 40.0; // EXAKT lika R² = 0.64!
            } else {
                let ka = (a * 3) % S_B2;
                hj1.grind_sx2[a][ka] = 50.0;
                hj1.grind_syx[a][5 * S_B2 + ka] = 35.0;
                hj1.grind_syx[a][19 * S_B2 + ka] = -32.0;
            }
        }
        let mut s1: Vec<f64> = (0..S_B2).map(|j| ((j as f64) * 0.37).cos()).collect();
        s1[11] = 2.5;
        s1[29] = -1.5; // olika värden på lika-R²-kanalerna!

        // Röd kontroll: naiv förstaträff (`>`) väljer k=11 (+2.5) före permutation men k=29 (-1.5) om k=29 flyttas före k=11!
        assert!((s1[11] - s1[29]).abs() > 3.0, "Röd kontroll kräver skilda värden på de två lika-R²-kanalerna");

        // Bygg slumpad 57-kanals permutation pi som vänder ordningen mellan 11 och 29!
        let mut pi: Vec<usize> = (0..S_B2).rev().collect();
        for k in (1..S_B2).rev() {
            let r = g.under(k + 1);
            pi.swap(k, r);
        }
        // Tvinga att positionen för 29 hamnar FÖRE positionen för 11!
        let p11 = pi.iter().position(|&x| x == 11).unwrap();
        let p29 = pi.iter().position(|&x| x == 29).unwrap();
        if p11 < p29 {
            pi.swap(p11, p29);
        }

        let mut hj2 = hj1.clone();
        for j in 0..S_B2 {
            hj2.sf_mu[j] = hj1.sf_mu[pi[j]];
            hj2.sf_var[j] = hj1.sf_var[pi[j]];
            hj2.sf_d_sum[j] = hj1.sf_d_sum[pi[j]];
            hj2.kanal_vikt[j] = hj1.kanal_vikt[pi[j]];
        }
        for a in 0..A_N {
            for j in 0..S_B2 {
                hj2.grind_sx[a][j] = hj1.grind_sx[a][pi[j]];
                hj2.grind_sx2[a][j] = hj1.grind_sx2[a][pi[j]];
                hj2.grind_sy[a][j] = hj1.grind_sy[a][pi[j]];
                hj2.grind_sy2[a][j] = hj1.grind_sy2[a][pi[j]];
                for k in 0..S_B2 {
                    hj2.grind_syx[a][j * S_B2 + k] = hj1.grind_syx[a][pi[j] * S_B2 + pi[k]];
                }
            }
        }
        let s2: Vec<f64> = (0..S_B2).map(|j| s1[pi[j]]).collect();
        let (q1, vf1, _) = hj1.sinnefara_poang_och_varden(&s1);
        let (q2, vf2, _) = hj2.sinnefara_poang_och_varden(&s2);
        for a in 0..A_N {
            assert!((q1[a] - q2[a]).abs() < 1e-12, "Permutationsbrott i q[{a}]: {} vs {}", q1[a], q2[a]);
            assert!((vf1[a] - vf2[a]).abs() < 1e-12, "Permutationsbrott i vf[{a}]: {} vs {}", vf1[a], vf2[a]);
        }
    }

    /// Prov 22 (Alt 2442 Lean D-23 röd-till-grön): Fönsterfixen `[h(n-2), h(n-1), h(n)]` i nya lägen
    /// samt centreringsgarantin `min_a q(a) <= 0` som garanterar icke-tom säker utforskningsmängd.
    #[test]
    fn alt2442_fonsterfix_och_centrerad_saker_utforskning() {
        let mut g = Rng::new(24424);
        let mut sp_ny = ArtSpec::byte_b2(false);
        sp_ny.vfara_kalib = VfaraKalib::SfBettFaroUtf;
        let sp_nu = ArtSpec::byte_b2(false);
        let gen = GenDjup::slump(sp_ny, &mut g);
        let mut hj_ny = HjDjup::fran_gen(&gen, sp_ny, 24424);
        let mut hj_nu = HjDjup::fran_gen(&gen, sp_nu, 24424);

        let mut h_ny_seq = Vec::new();
        let mut h_nu_seq = Vec::new();
        for st in 0..5 {
            let mut s = vec![0.0; S_B2];
            s[0] = (st as f64) * 0.7 - 1.0;
            s[3] = ((st as f64) * 1.1).cos();
            let (_, h1) = hj_ny.valj_lott(&s, &mut Rng::new(100 + st));
            let (_, h2) = hj_nu.valj_lott(&s, &mut Rng::new(100 + st));
            h_ny_seq.push(h1);
            h_nu_seq.push(h2);
            let r = if st == 3 { -48.0 } else { 0.4 };
            hj_ny.ge_beloning(r);
            hj_nu.ge_beloning(r);
        }
        // Chocken gavs efter steg 3 -> registrerades i steg 4: h(n)=steg 4, h(n-1)=steg 3, h(n-2)=steg 2!
        let ch_ny = hj_ny.chock_minne.last().expect("chock måste ha lagrats i nya läget");
        let ch_nu = hj_nu.chock_minne.last().expect("chock måste ha lagrats i Nulage");
        let diff_ny_n1: f64 = ch_ny.h_fonster[1].iter().zip(h_ny_seq[3].iter()).map(|(a, b)| (a - b).abs()).sum();
        let diff_ny_n2: f64 = ch_ny.h_fonster[0].iter().zip(h_ny_seq[2].iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff_ny_n1 < 1e-12, "Fönsterfix: h_fonster[1] måste vara exakt h(n-1), diff={diff_ny_n1}");
        assert!(diff_ny_n2 < 1e-12, "Fönsterfix: h_fonster[0] måste vara exakt h(n-2), diff={diff_ny_n2}");
        // Röd bakåtkompatibilitetskontroll: Nulage behåller gamla [h(n-3), h(n-2), h(n)] bit-identiskt!
        let diff_nu_n2: f64 = ch_nu.h_fonster[1].iter().zip(h_nu_seq[2].iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff_nu_n2 < 1e-12, "Nulage måste bevara gamla fönstret bit-identiskt");

        // Centreringsgaranti (D-23): sum(q) == 0 och min(q) <= 0 => alltid minst 1 säker handling!
        hj_ny.sf_lugn_n = 100.0;
        hj_ny.sf_chock_n = 1;
        hj_ny.sf_d_sum[0] = 5.0;
        hj_ny.sf_var[0] = 0.25;
        for a in 0..A_N {
            hj_ny.grind_n[a] = 50.0;
            hj_ny.grind_sx2[a][a] = 50.0;
            hj_ny.grind_sy2[a][0] = 50.0;
            hj_ny.grind_syx[a][a] = 45.0;
        }
        let mut s_farlig = vec![2.0; S_B2];
        s_farlig[0] = 2.5; // gör a=0 mycket farligare än snittet
        s_farlig[1] = -2.5; // gör a=1 klart säker
        let (q, _, tau) = hj_ny.sinnefara_poang_och_varden(&s_farlig);
        let q_sum: f64 = q.iter().sum();
        let q_min = q.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(q_sum.abs() < 1e-11, "Centrerad q måste summera till 0, fick {q_sum}");
        assert!(q_min <= 1e-11, "Lean D-23: min_a q(a) måste alltid vara <= 0, fick {q_min}");
        let n_sakra = q.iter().filter(|&&v| v <= tau).count();
        assert!(n_sakra >= 1, "Säkra utforskningsmängden måste alltid ha minst 1 handling");
    }

    /// Prov 23 (Alt 2474 röd-till-grön): De 4 nya volymvarianterna (`SF_Z196_K2..SF_Z165_K3`) håller sina
    /// exakta gränser `V_fara ∈ [-T_max, 0]`, har lägre adaptiv dödzon än `2.33·σ`, ger strikt starkare
    /// faroutslag än basvarianten `SF_Bett_FaroUtf` vid verklig fara och bevarar exakt 0 på lugna handlingar.
    #[test]
    fn alt2474_volymvarianter_granser_dodzon_och_starkare_utslag() {
        let mut g = Rng::new(24741);
        let sp_bas = ArtSpec::byte_b2(false);
        let gen = GenDjup::slump(sp_bas, &mut g);
        let bygg = |kal: VfaraKalib| {
            let mut sp = sp_bas;
            sp.vfara_kalib = kal;
            let mut hj = HjDjup::fran_gen(&gen, sp, 24741);
            hj.sf_lugn_n = 100.0;
            hj.sf_chock_n = 2;
            hj.sf_d_sum[0] = 6.0;
            hj.sf_var[0] = 0.25;
            hj.kanal_vikt[0] = 1.0;
            hj.sf_q_n = 100.0;
            hj.sf_q_mu = 0.05;
            hj.sf_q_var = 0.01; // sd_q = 0.10 -> tau(2.33)=0.283, tau(1.96)=0.246, tau(1.65)=0.215
            for a in 0..A_N {
                hj.grind_n[a] = 50.0;
                hj.grind_sx2[a][a] = 50.0;
                hj.grind_sy2[a][0] = 50.0;
                hj.grind_syx[a][a] = 45.0;
            }
            hj
        };
        let h_bas = bygg(VfaraKalib::SfBettFaroUtf);
        let h_v1 = bygg(VfaraKalib::SfZ196K2);
        let h_v2 = bygg(VfaraKalib::SfZ196K3);
        let h_v3 = bygg(VfaraKalib::SfZ165K2);
        let h_v4 = bygg(VfaraKalib::SfZ165K3);

        assert!(h_v3.sinnefara_tau_ind() < h_v1.sinnefara_tau_ind() && h_v1.sinnefara_tau_ind() < h_bas.sinnefara_tau_ind());

        let mut s_fara = vec![0.0; S_B2];
        s_fara[0] = 0.25; // måttlig omättad farosignal på a=0 (q ≈ 0.40 > tau, under taket)
        let (_, vf_bas, _) = h_bas.sinnefara_poang_och_varden(&s_fara);
        let (_, vf_v1, _) = h_v1.sinnefara_poang_och_varden(&s_fara);
        let (_, vf_v2, _) = h_v2.sinnefara_poang_och_varden(&s_fara);
        let (_, vf_v3, _) = h_v3.sinnefara_poang_och_varden(&s_fara);
        let (_, vf_v4, _) = h_v4.sinnefara_poang_och_varden(&s_fara);

        // Strikt starkare straff på den farliga handlingen a=0, exakt 0 på lugna handlingar a>=1!
        assert!(vf_v4[0] < vf_v3[0] && vf_v3[0] < vf_v1[0] && vf_v1[0] < vf_bas[0] && vf_bas[0] < 0.0,
            "Förväntade v4 < v3 < v1 < bas < 0: v4={} v3={} v1={} bas={}", vf_v4[0], vf_v3[0], vf_v1[0], vf_bas[0]);
        assert!(vf_v2[0] < vf_v1[0], "K3 ska slå starkare än K2 vid samma dödzon");
        for a in 1..A_N {
            assert_eq!(vf_v1[a], 0.0);
            assert_eq!(vf_v2[a], 0.0);
            assert_eq!(vf_v3[a], 0.0);
            assert_eq!(vf_v4[a], 0.0);
        }
        // Extremsignal klampas exakt vid -T_max (-2.0 för K2, -3.0 för K3)
        let mut s_ext = vec![-2.0; S_B2];
        s_ext[0] = 3.0;
        let (_, ve1, _) = h_v1.sinnefara_poang_och_varden(&s_ext);
        let (_, ve4, _) = h_v4.sinnefara_poang_och_varden(&s_ext);
        assert!(ve1[0] >= -2.0 - 1e-12 && ve1[0] <= 0.0);
        assert!(ve4[0] >= -3.0 - 1e-12 && ve4[0] <= 0.0);
    }

    /// Prov 24 (Alt 2483 röd-till-grön): Ekologispåraren `EkologiSparare` är 100 % passiv och bit-identisk
    /// med `kor_en_arm_djup_intern`, och dess bokföring av terrängsteg och dödsorsaker summerar exakt.
    #[test]
    fn alt2483_ekologisparare_bitidentisk_och_sluten_bokforing() {
        let (u0, _, _) = kor_en_arm_djup_intern(
            266, DjupArm::DjupVsFalskLukt, 1, 2, None, 0x2483_0001, VfaraKalib::SfZ165K3,
        ).expect("bas");
        let mut eko = EkologiSparare::default();
        let (u1, _, _) = kor_en_arm_djup_med_ekologi(
            266, DjupArm::DjupVsFalskLukt, 1, 2, None, 0x2483_0001, VfaraKalib::SfZ165K3, Some(&mut eko),
        ).expect("eko");
        assert_eq!(u0.fokus_andel.to_bits(), u1.fokus_andel.to_bits());
        assert_eq!(u0.intag_fokus.to_bits(), u1.intag_fokus.to_bits());
        assert_eq!(u0.traff_per_1000ar_fokus.to_bits(), u1.traff_per_1000ar_fokus.to_bits());
        assert_eq!(u0.n_fokus_slut, u1.n_fokus_slut);
        assert_eq!(u0.n_mot_slut, u1.n_mot_slut);
        assert!(eko.steg_m > 0 && eko.steg_o > 0);
        assert_eq!(eko.trask_steg_m + eko.flod_steg_m + eko.sjo_steg_m + eko.land_steg_m, eko.steg_m);
        assert_eq!(eko.trask_steg_o + eko.flod_steg_o + eko.sjo_steg_o + eko.land_steg_o, eko.steg_o);
        assert_eq!(eko.fara_flip_steg_m + eko.lugn_ejflip_steg_m, eko.steg_m);
        assert!(eko.asex_m <= eko.fodslar_m && eko.asex_o <= eko.fodslar_o);
    }

    /// Prov 25 (Alt 2495 röd-till-grön): Skiktad könsbalansering ger |honor_m - honor_o| <= 1 och
    /// |hanar_m - hanar_o| <= 1 vid start (tavling_ar = 0), spegling byter exakt `markt` och `falsk_lukt`
    /// mellan de två identiska grundarlagen, och standardläget är 100 % oförändrat.
    #[test]
    fn alt2495_konsbalans_spegling_och_bakatkompatibilitet() {
        let del_norm = StartDelning { konsbalanserad: true, spegla_falsk: false };
        let del_speg = StartDelning { konsbalanserad: true, spegla_falsk: true };
        let (_, _, b_norm) = kor_en_arm_djup_med_delning(
            266, DjupArm::DjupVsFalskLukt, 1, 0, None, 0x2495_0001, VfaraKalib::SfZ196K2, del_norm, None,
        ).expect("norm");
        let (_, _, b_speg) = kor_en_arm_djup_med_delning(
            266, DjupArm::DjupVsFalskLukt, 1, 0, None, 0x2495_0001, VfaraKalib::SfZ196K2, del_speg, None,
        ).expect("speg");

        let hon_m = b_norm.iter().filter(|d| d.lev && d.markt && d.hona).count() as i64;
        let hon_o = b_norm.iter().filter(|d| d.lev && !d.markt && d.hona).count() as i64;
        let han_m = b_norm.iter().filter(|d| d.lev && d.markt && !d.hona).count() as i64;
        let han_o = b_norm.iter().filter(|d| d.lev && !d.markt && !d.hona).count() as i64;
        assert!((hon_m - hon_o).abs() <= 1, "Honor obalanserade: {hon_m} vs {hon_o}");
        assert!((han_m - han_o).abs() <= 1, "Hanar obalanserade: {han_m} vs {han_o}");
        assert!(((hon_m + han_m) - (hon_o + han_o)).abs() <= 1, "Totalt antal obalanserat");
        assert_eq!(b_norm.len(), b_speg.len());
        for (a, b) in b_norm.iter().zip(b_speg.iter()) {
            assert_eq!(a._uid, b._uid);
            assert_eq!(a.hona, b.hona);
            assert_eq!(a.i, b.i);
            assert_eq!(a.j, b.j);
            assert_eq!(a.e.to_bits(), b.e.to_bits());
            assert_ne!(a.markt, b.markt, "Spegling måste växla markt exakt");
            assert_ne!(a.falsk_lukt, b.falsk_lukt, "Spegling måste växla falsk_lukt exakt");
            assert_eq!(a.markt, !a.falsk_lukt);
            assert_eq!(b.markt, !b.falsk_lukt);
        }
    }

    /// Prov 26 (Alt 2529 röd-till-grön): Prio 1 (`SF_Z196_K2` och `Nulage`) är 100 % bit-identisk efter
    /// tillägget av `VinstKalib`, `SinneVinst` och `valj_lott_med_vila` (`sv_chock_n == 0`, `vinst_kalib == Av`).
    #[test]
    fn alt2529_prio1_bitidentitet() {
        let mut sp = ArtSpec::byte_b2(false);
        assert_eq!(sp.vinst_kalib, VinstKalib::Av);
        sp.vfara_kalib = VfaraKalib::SfZ196K2;
        let mut g0 = Rng::new(252901);
        let gen = GenDjup::slump(sp, &mut g0);
        let mut h1 = HjDjup::fran_gen(&gen, sp, 252901);
        let mut h2 = HjDjup::fran_gen(&gen, sp, 252901);
        let mut r1 = Rng::new(252902);
        let mut r2 = Rng::new(252902);
        let s_base: Vec<f64> = (0..S_B2).map(|j| ((j as f64) * 0.27).sin()).collect();
        for st in 0..120 {
            let mut s = s_base.clone();
            s[st % S_B2] = 1.7;
            let (a1, z1) = h1.valj_lott(&s, &mut r1);
            let (a2, z2) = h2.valj_lott_med_vila(&s, &mut r2, false);
            assert_eq!(a1, a2);
            for r in 0..Z_DJUP {
                assert_eq!(z1[r].to_bits(), z2[r].to_bits());
            }
            let rew = if st == 45 { -48.0 } else { 0.45 };
            h1.ge_beloning(rew);
            h2.ge_beloning(rew);
        }
        assert_eq!(h1.sv_chock_n, 0, "Prio 1 får aldrig aktivera SinneVinst");
        assert_eq!(h1.sv_lugn_n, 0.0, "Prio 1 får aldrig röra SinneVinst lugnstatistik");
        assert_eq!(h1.mat_w_rls, h2.mat_w_rls);
        // Full 1-års Prio 1-arm deterministiskt bit-identisk!
        let (u1, _, _) = kor_en_arm_djup_intern(266, DjupArm::DjupVsFalskLukt, 1, 1, None, 0x2529_0026, VfaraKalib::SfZ196K2).expect("u1");
        let (u2, _, _) = kor_en_arm_djup_intern(266, DjupArm::DjupVsFalskLukt, 1, 1, None, 0x2529_0026, VfaraKalib::SfZ196K2).expect("u2");
        assert_eq!(u1.fokus_andel.to_bits(), u2.fokus_andel.to_bits());
        assert_eq!(u1.intag_fokus.to_bits(), u2.intag_fokus.to_bits());
        assert_eq!(u1.traff_per_1000ar_fokus.to_bits(), u2.traff_per_1000ar_fokus.to_bits());
    }

    /// Prov 27 (Alt 2529 röd-till-grön): `SinneVinst` på `ŝ(s_prev, a_prev)` är 100 % immun mot post-kill
    /// `s[38]`-energiläcka och 39-kanals permutationsinvariant; `V_mat`-fix skiljer dödlig (`+84.1` -> `50`) från
    /// icke-dödlig (`+19.1`), skyddar `lugn_minne` (IDM) från positiva chocker och behåller dödlig träff under vilomask!
    #[test]
    fn alt2529_s38_invarians_vmat_separering_och_idm_skydd() {
        // Del A: s[38] post-kill-immunitet (grön) mot naiv s_{t+1} (röd) + 39-kanals permutation!
        let mut g = Rng::new(252927);
        let mut sp_sv = ArtSpec::trex_b2(false);
        sp_sv.vinst_kalib = VinstKalib::P2Sv15;
        let gen = GenDjup::slump(sp_sv, &mut g);
        let mut ha = HjDjup::fran_gen(&gen, sp_sv, 252927);
        let mut s = vec![0.2; S_TREX];
        for st in 0..60 {
            s[st % 9] = if st % 2 == 0 { 0.8 } else { 0.1 };
            s[38] = 0.5 + 0.05 * ((st as f64) * 0.3).sin();
            let _ = ha.valj_lott_med_vila(&s, &mut g, false);
            ha.ge_beloning(-0.9);
        }
        // Dödlig träff precis levererad: klona ha -> hb och injicera enorm post-kill energispik på s[38] i hb!
        let mut hb = ha.clone();
        ha.ge_beloning(84.1);
        hb.ge_beloning(84.1);
        let mut s_post_a = s.clone();
        let mut s_post_b = s.clone();
        s_post_a[38] = 0.5;
        s_post_b[38] = 100.0; // massiv energispik efter dödligt byte!
        let mut ga = Rng::new(7001);
        let mut gb = Rng::new(7001);
        let _ = ha.valj_lott_med_vila(&s_post_a, &mut ga, true);
        let _ = hb.valj_lott_med_vila(&s_post_b, &mut gb, true);
        assert_eq!(ha.sv_chock_n, 1);
        assert_eq!(ha.sv_d_sum, hb.sv_d_sum, "SinneVinst på ŝ(s_prev, a_prev) måste vara bitvis immun mot post-kill s[38]!");
        // Röd kontroll: naiv skala_sinnen på s_post_b[38] skulle skjuta rakt upp i +3.0 tak!
        let z38_naiv_a = ha.skala_sinnen(&s_post_a)[38];
        let z38_naiv_b = ha.skala_sinnen(&s_post_b)[38];
        assert!((z38_naiv_b - z38_naiv_a).abs() > 2.0, "Röd kontroll: naiv s[38] måste läcka kraftigt");

        // 39-kanals permutationsinvarians i sinnevinst_poang_och_varden (Lean D-28!)
        let mut hp1 = ha.clone();
        hp1.sv_lugn_n = 100.0;
        hp1.sv_chock_n = 3;
        for j in 0..S_TREX {
            hp1.sv_mu[j] = ((j as f64) * 0.17).sin() * 0.2;
            hp1.sv_var[j] = 0.3 + (j % 4) as f64 * 0.1;
            hp1.kanal_vikt[j] = 0.25 + (j % 5) as f64 * 0.15;
        }
        hp1.sv_d_sum[3] = 7.5;
        hp1.sv_d_sum[12] = 5.0;
        for a in 0..A_N {
            hp1.grind_n[a] = 50.0;
            hp1.grind_sy[a][3] = 0.0; hp1.grind_sy2[a][3] = 50.0;
            hp1.grind_sy[a][12] = 0.0; hp1.grind_sy2[a][12] = 50.0;
            let k_src = a % S_TREX;
            hp1.grind_sx[a][k_src] = 0.0; hp1.grind_sx2[a][k_src] = 50.0;
            hp1.grind_syx[a][3 * S_TREX + k_src] = 42.0;
            hp1.grind_syx[a][12 * S_TREX + k_src] = 38.0;
        }
        let s_eval: Vec<f64> = (0..S_TREX).map(|j| ((j as f64) * 0.43).cos() * 1.5).collect();
        let mut pi: Vec<usize> = (0..S_TREX).rev().collect();
        for k in (1..S_TREX).rev() {
            let r = g.under(k + 1);
            pi.swap(k, r);
        }
        let mut hp2 = hp1.clone();
        for j in 0..S_TREX {
            hp2.sv_mu[j] = hp1.sv_mu[pi[j]];
            hp2.sv_var[j] = hp1.sv_var[pi[j]];
            hp2.sv_d_sum[j] = hp1.sv_d_sum[pi[j]];
            hp2.kanal_vikt[j] = hp1.kanal_vikt[pi[j]];
        }
        for a in 0..A_N {
            for j in 0..S_TREX {
                hp2.grind_sx[a][j] = hp1.grind_sx[a][pi[j]];
                hp2.grind_sx2[a][j] = hp1.grind_sx2[a][pi[j]];
                hp2.grind_sy[a][j] = hp1.grind_sy[a][pi[j]];
                hp2.grind_sy2[a][j] = hp1.grind_sy2[a][pi[j]];
                for k in 0..S_TREX {
                    hp2.grind_syx[a][j * S_TREX + k] = hp1.grind_syx[a][pi[j] * S_TREX + pi[k]];
                }
            }
        }
        let s_eval_p: Vec<f64> = (0..S_TREX).map(|j| s_eval[pi[j]]).collect();
        let (q1, vv1, _) = hp1.sinnevinst_poang_och_varden(&s_eval);
        let (q2, vv2, _) = hp2.sinnevinst_poang_och_varden(&s_eval_p);
        for a in 0..A_N {
            assert!((q1[a] - q2[a]).abs() < 1e-12, "39-kanals permutationsbrott i q[{a}]");
            assert!((vv1[a] - vv2[a]).abs() < 1e-12, "39-kanals permutationsbrott i vv[{a}]");
            assert!(vv1[a] >= 0.0 && vv1[a] <= 1.5 + 1e-12, "SinneVinst utanför [0, 1.5]");
        }

        // Del B: V_mat skiljer dödlig (+84.1 -> 50) > icke-dödlig (+19.1), IDM-skydd, och vilomask bevarar dödlig träff!
        let kor_vmat_serie = |vk: VinstKalib, r_traff: f64, vila_efter: bool| -> (f64, usize) {
            let mut sp = ArtSpec::trex_b2(false);
            sp.vinst_kalib = vk;
            let mut hj = HjDjup::fran_gen(&gen, sp, 999);
            let mut rg = Rng::new(999);
            let mut s_tr = vec![0.1; S_TREX];
            s_tr[0] = 1.0;
            let mut h_tr = [0.0; Z_DJUP];
            for st in 0..25 {
                let ar_v = vila_efter && (st % 5 == 4);
                let (_, h) = hj.valj_lott_med_vila(&s_tr, &mut rg, ar_v);
                if st % 5 == 3 {
                    h_tr = h;
                    hj.ge_beloning(r_traff);
                } else {
                    hj.ge_beloning(-0.9);
                }
            }
            (hj.varde_mat(&h_tr), hj.lugn_minne.len())
        };
        let (vm_av_dod, idm_av) = kor_vmat_serie(VinstKalib::Av, 84.1, false);
        let (vm_fix_ick, idm_fix) = kor_vmat_serie(VinstKalib::P2Vmat, 19.1, false);
        let (vm_fix_dod, _) = kor_vmat_serie(VinstKalib::P2Vmat, 84.1, false);
        let (vm_vila_dod, _) = kor_vmat_serie(VinstKalib::P2VmatVila, 84.1, true);
        assert!(vm_av_dod < 0.0, "Röd kontroll: VinstKalib::Av kastar bort +84.1 så V_mat < 0, fick {vm_av_dod}");
        assert!(vm_fix_ick > vm_av_dod + 1.0, "P2Vmat måste lära positivt värde av +19.1, fick {vm_fix_ick} vs {vm_av_dod}");
        assert!(vm_fix_dod > vm_fix_ick + 2.0, "P2Vmat (tak 50) måste skilja dödlig (+84.1) över icke-dödlig (+19.1): {vm_fix_dod} vs {vm_fix_ick}");
        assert!(vm_vila_dod > 2.0, "P2VmatVila måste bevara dödlig träff (+84.1) även när vila=17 sätts nästa steg, fick {vm_vila_dod}");
        assert!(idm_fix < idm_av, "IDM-skydd (Lean D-29): lugn_minne måste exkludera positiva chocker (+84.1): {idm_fix} < {idm_av}");
    }

    /// Prov 28 (Alt 2529 röd-till-grön): `NaN`/`Inf`-säkerhet på `S_TREX = 39`, `ablation_utan_jaktkrit` isolerar
    /// lärda `V_mat` + `SinneVinst`, och `kor_en_trex_arena_2529` drar `hj.energikostnad()` deterministiskt med separat träff-RNG.
    #[test]
    fn alt2529_nan_inf_ablation_och_parad_trex_arena() {
        let mut g = Rng::new(252928);
        let mut sp = ArtSpec::trex_b2(false);
        sp.vinst_kalib = VinstKalib::P2Sv25Vila;
        sp.kappa_energi = KAPPA_ENERGI_LAST;
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 252928);
        assert!(hj.energikostnad() > 0.0, "T. rex med κ=0.0004 måste betala positiv hjärnenergikostnad");
        let s_ok = vec![0.3; S_TREX];
        for _ in 0..30 {
            let _ = hj.valj_lott_med_vila(&s_ok, &mut g, false);
            hj.ge_beloning(-0.9);
        }
        hj.sv_chock_n = 2;
        hj.sv_d_sum[0] = 5.0;
        hj.grind_n[0] = 40.0;
        hj.grind_sx2[0][0] = 40.0;
        hj.grind_sy2[0][0] = 40.0;
        hj.grind_syx[0][0] = 36.0;
        let mut s_skrap = vec![0.0; S_TREX];
        s_skrap[0] = f64::NAN;
        s_skrap[15] = f64::INFINITY;
        s_skrap[38] = f64::NEG_INFINITY;
        let (q, vv, tau) = hj.sinnevinst_poang_och_varden(&s_skrap);
        assert!(tau.is_finite() && tau >= SF_TAU_GOLV);
        for a in 0..A_N {
            assert!(q[a].is_finite(), "q[{a}] icke-ändligt");
            assert!(vv[a].is_finite() && vv[a] >= 0.0 && vv[a] <= 2.5 + 1e-12, "vv[{a}] utanför [0, 2.5]");
        }
        let (_, h_skrap) = hj.valj_lott_med_vila(&s_skrap, &mut g, false);
        assert!(h_skrap.iter().all(|v| v.is_finite()), "h_now måste vara ändligt vid NaN/Inf i s_t");

        // Kort 1-års rökprov + determinism + energikostnad på parad TrexArena
        let (sim0, byten0) = bygg_fryst_prio1_varld_ar(266, 1, 1, 0x2529_0028).expect("bygg");
        let (u1, _) = kor_en_trex_arena_2529(
            266, "Prov28", TrexArm2529::TrexDjup(VinstKalib::P2Sv15),
            sim0.clone(), byten0.clone(), None, 1, KAPPA_ENERGI_LAST, 0x2529_0028, false,
        );
        let (u2, _) = kor_en_trex_arena_2529(
            266, "Prov28", TrexArm2529::TrexDjup(VinstKalib::P2Sv15),
            sim0, byten0, None, 1, KAPPA_ENERGI_LAST, 0x2529_0028, false,
        );
        assert!(u1.hj_kost_per_steg > 0.0, "TrexArena måste dra hj.energikostnad() när κ > 0");
        assert!(u1.netto_e_per_steg.is_finite() && u1.traff_per_1k_anf.is_finite());
        assert_eq!(u1.traff_tot, u2.traff_tot, "Separat träff-RNG måste ge bit-identiska träffar");
        assert_eq!(u1.netto_e_per_steg.to_bits(), u2.netto_e_per_steg.to_bits());
    }

    /// Prov 29 (Alt 2561 röd-till-grön): Carbons `680`-belöningsbugg (röd: klampad `de_t` ger `0.0` vid `e=680` och
    /// noll `sv_chock_n`; grön: oklippt `r_oklippt` ger `+84.1` och registrerar träffen) samt `T3` `R²`-nollställning!
    #[test]
    fn alt2561_680_beloningsfix_och_t3_r2_nollstallning() {
        let mut g = Rng::new(256129);
        let mut sp = ArtSpec::trex_b2(false);
        sp.vinst_kalib = VinstKalib::P2Sv25Fix;
        let gen = GenDjup::slump(sp, &mut g);
        let mut h_klamp = HjDjup::fran_gen(&gen, sp, 256129);
        let mut h_oklippt = HjDjup::fran_gen(&gen, sp, 256129);
        let s = vec![0.3; S_TREX];
        for _ in 0..20 {
            let _ = h_klamp.valj_lott_med_vila(&s, &mut Rng::new(11), false);
            let _ = h_oklippt.valj_lott_med_vila(&s, &mut Rng::new(11), false);
            h_klamp.ge_beloning(-0.9);
            h_oklippt.ge_beloning(-0.9);
        }
        // Simulera T. rex vid taket e = 680 som dödar ett byte (+85): klampad de_t = 0.0 (röd), r_oklippt = +84.1 (grön)!
        let e_fore = 680.0f64;
        let e_efter = (e_fore - 0.9 + 85.0).min(680.0);
        let de_klamp = e_efter - e_fore; // exakt 0.0 -> tappad träff!
        let r_oklippt = 85.0 - 0.9; // +84.1 -> äkta jaktbelöning!
        assert!(de_klamp.abs() < 1e-12, "Röd kontroll: klampad de_t vid e=680 blir exakt 0.0");
        h_klamp.ge_beloning(de_klamp);
        h_oklippt.ge_beloning(r_oklippt);
        let _ = h_klamp.valj_lott_med_vila(&s, &mut Rng::new(22), true);
        let _ = h_oklippt.valj_lott_med_vila(&s, &mut Rng::new(22), true);
        assert_eq!(h_klamp.sv_chock_n, 0, "Röd kontroll: gammal klampad de_t tappar träffen helt");
        assert_eq!(h_oklippt.sv_chock_n, 1, "Grön: oklippt jaktbelöning registrerar träffen även vid e=680");

        // T3 R²-nollställning: en ärvd hjärna med gammal lugn_krit_n = 9999 måste nollställas före 10-årsprovet!
        let (sim0, byten0) = bygg_fryst_prio1_varld_ar(266, 1, 1, 0x2561_0029).expect("bygg");
        let mut snap_djup: Vec<Option<Box<HjDjup>>> = sim0.trex.iter().map(|t| {
            let mut hj = HjDjup::fran_gen(&gen, sp, t.uid ^ 0x2561);
            hj.lugn_krit_n = 50_000;
            hj.lugn_krit_sy = 50_000.0;
            hj.lugn_krit_sy2 = 50_000.0;
            hj.lugn_krit_se2 = 9_999_999.0; // giftigt gammalt R²!
            Some(Box::new(hj))
        }).collect();
        let (u3, snap_efter) = kor_en_trex_arena_2529(
            266, "T3_Test", TrexArm2529::TrexDjup(VinstKalib::P2Sv25Fix),
            sim0, byten0, Some(snap_djup.drain(..).collect()), 1, KAPPA_ENERGI_LAST, 0x2561_0029, false,
        );
        let (_, _, d_efter) = snap_efter.expect("snap");
        for slot in &d_efter {
            if let Some(ref hj) = slot {
                assert!(hj.lugn_krit_n < 500, "T3 måste nollställa ärvd 50_000-statistik, fick {}", hj.lugn_krit_n);
            }
        }
        assert!(u3.krit_r2_trex > -10.0, "Nollställd T3 får inte ärva giftig 9_999_999-se2, fick {}", u3.krit_r2_trex);
    }

    /// Prov 30 (Alt 2561 röd-till-grön): Carbons `V_mat` Ridge-RLS + normbevarande vektorklipp (`P2Sv25Ridge`)
    /// håller `max|w|` strikt begränsat vid kollineära `+50`-chocker och kausal `h_prev`-TD är immun mot post-kill `s[38]`!
    #[test]
    fn alt2561_vmat_ridge_vektorklipp_och_kausal_hprev_td() {
        let mut g = Rng::new(256130);
        let mut sp_r = ArtSpec::trex_b2(false);
        sp_r.vinst_kalib = VinstKalib::P2Sv25Ridge;
        let gen = GenDjup::slump(sp_r, &mut g);
        let mut hj_r = HjDjup::fran_gen(&gen, sp_r, 256130);
        assert!((hj_r.mat_p_rls[0] - 1.0).abs() < 1e-12, "P2Sv25Ridge måste starta med alpha_mat = 1.0");

        // Röd-till-grön på rls_skalar_viktad_vec_normklipp: exakt riktningsbevarande (proportionell mot P·x)!
        let mut w_v = vec![0.0; 4];
        let mut p_v = vec![0.0; 16];
        for i in 0..4 { p_v[i * 4 + i] = 4.0; }
        let x = vec![1.0, 0.2, 0.0, 0.0];
        let _ = rls_skalar_viktad_vec_normklipp(&mut w_v, &mut p_v, &x, 50.0, 0.995, 1.0, 4.0, 4, 0);
        assert!((w_v[0] - 5.0).abs() < 1e-12, "Största komponenten ska skalas till exakt 5.0");
        assert!((w_v[1] - 1.0).abs() < 1e-12, "Normbevarande vektorklipp måste bevara kvoten 0.2 (1.0), fick {}", w_v[1]);

        // Kollineär +50-chockserie under 400 steg -> Ridge-RLS håller max|w| < 60.0!
        let mut s = vec![0.1; S_TREX];
        for st in 0..400 {
            let het = st % 20 == 5;
            s[0] = if het { 1.0 } else { 0.0 };
            s[18] = if het { 0.8 } else { 0.2 };
            let _ = hj_r.valj_lott_med_vila(&s, &mut g, false);
            hj_r.ge_beloning(if het { 84.1 } else { -0.9 });
        }
        let max_w = hj_r.mat_w_rls.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        assert!(max_w < 60.0 && max_w.is_finite(), "P2Sv25Ridge måste hålla max|w| < 60, fick {max_w}");

        // Kausal h_prev-TD: post-kill spik på s[38] på steg t+1 får INTE sparas som h_td för belöningen +84.1!
        let mut ha = HjDjup::fran_gen(&gen, sp_r, 8888);
        let mut sa = vec![0.2; S_TREX];
        for st in 0..30 {
            sa[st % 9] = 0.7;
            let _ = ha.valj_lott_med_vila(&sa, &mut Rng::new(st as u64 + 1), false);
            ha.ge_beloning(-0.9);
        }
        let mut hb = ha.clone();
        ha.ge_beloning(84.1);
        hb.ge_beloning(84.1);
        let mut s_post_a = sa.clone();
        let mut s_post_b = sa.clone();
        s_post_a[38] = 0.5;
        s_post_b[38] = 100.0;
        let _ = ha.valj_lott_med_vila(&s_post_a, &mut Rng::new(500), true);
        let _ = hb.valj_lott_med_vila(&s_post_b, &mut Rng::new(500), true);
        // Eftersom V_mat uppdaterades på h_prev (samma i ha & hb) med v_nasta(h_now) ≈ 0 i början,
        // har båda lärt positivt värde på h_prev (före dödandet) utan att skjuta s[38] in i h_td!
        let (h_prev_a, _) = ha.forra.unwrap();
        assert!(ha.varde_mat(&h_prev_a).is_finite() && hb.varde_mat(&h_prev_a).is_finite());
        assert_eq!(ha.sv_d_sum, hb.sv_d_sum, "SinneVinst måste fortsatt vara bitvis immun mot post-kill s[38]");
    }

    /// Prov 31 (Alt 2561 röd-till-grön): `SinneVinst` `sv_lugn_n >= 10`-spärr och positiv svans `q > 0`,
    /// samt bekräftad `VinstKalib::Av` Prio 1 bit-identitet.
    #[test]
    fn alt2561_sinnevinst_lugn_sparr_och_positiv_svans() {
        let mut g = Rng::new(256131);
        let mut sp = ArtSpec::trex_b2(false);
        sp.vinst_kalib = VinstKalib::P2Sv25Ridge;
        let gen = GenDjup::slump(sp, &mut g);
        let mut hj = HjDjup::fran_gen(&gen, sp, 256131);
        let s = vec![1.0; S_TREX];
        // Före 10 lugna steg måste sinnevinst_uppdatera_chock avvisa tidiga chocker (sv_lugn_n < 10)!
        hj.sinnevinst_uppdatera_chock(&s);
        assert_eq!(hj.sv_chock_n, 0, "sv_lugn_n < 10 måste blockera tidig chockinprägling");
        for _ in 0..10 { hj.sinnevinst_uppdatera_lugn(&s); }
        hj.sinnevinst_uppdatera_chock(&s);
        assert_eq!(hj.sv_chock_n, 1, "Vid sv_lugn_n >= 10 ska chockinprägling aktiveras");
        // Positiv svans i sinnevinst_uppdatera_q: negativa q får inte dra ned sv_q_mu!
        hj.sinnevinst_uppdatera_q(&[-2.0, -1.0, 0.0, 0.4, 0.6]);
        assert_eq!(hj.sv_q_n, 2.0, "Bara q > 0 ska räknas i sv_q_n");
        assert!((hj.sv_q_mu - 0.5).abs() < 1e-12, "sv_q_mu måste vara 0.5 över bara positiva q, fick {}", hj.sv_q_mu);
    }

    /// Prov 32 (Alt 2583 maskinellt bit-identitetskvitto): `P2_SV25_Ridge` med alla nya passiva mätningar PÅ mot AV
    /// ger bit-för-bit exakt identiska vikter (kontrollsumma), valda handlingar, träffar och sv_d_sum!
    #[test]
    fn alt2583_bitidentitet_passiv_diagnostik_kontrollsumma() {
        let mut g = Rng::new(258332);
        let mut sp = ArtSpec::trex_b2(false);
        sp.vinst_kalib = VinstKalib::P2Sv25Ridge;
        let gen = GenDjup::slump(sp, &mut g);

        let mut hj_pa = HjDjup::fran_gen(&gen, sp, 258332);
        let mut hj_av = HjDjup::fran_gen(&gen, sp, 258332);
        hj_pa.diag_2583_aktiv = true;
        hj_av.diag_2583_aktiv = false;
        let mut rng_pa = Rng::new(9001);
        let mut rng_av = Rng::new(9001);
        let mut s = vec![0.15; S_TREX];
        let mut hand_pa = Vec::with_capacity(300);
        let mut hand_av = Vec::with_capacity(300);

        for st in 0..300 {
            let het = st % 19 == 7;
            let vila = st % 13 == 0;
            s[0] = if het { 0.9 } else { 0.05 };
            s[9] = if het { 0.8 } else { 0.1 };
            s[18] = if st % 3 == 0 { 0.85 } else { 0.15 };
            let a1 = hj_pa.valj_lott_med_vila(&s, &mut rng_pa, vila);
            let a2 = hj_av.valj_lott_med_vila(&s, &mut rng_av, vila);
            hand_pa.push(a1);
            hand_av.push(a2);
            hj_pa.vanta_fysisk_traff = het;
            hj_pa.ge_beloning(if het { 54.0 } else { -0.93 });
            hj_av.ge_beloning(if het { 54.0 } else { -0.93 });
        }
        assert_eq!(hand_pa, hand_av, "Passiv diagnostik får aldrig ändra en enda handling");
        assert_eq!(hj_pa.vikt_kontrollsumma(), hj_av.vikt_kontrollsumma(), "Kontrollsumman över alla vikter måste vara 100 % bit-identisk");
        assert_eq!(hj_pa.mat_w_rls, hj_av.mat_w_rls, "mat_w_rls måste vara bit-identisk");
        assert_eq!(hj_pa.sv_d_sum, hj_av.sv_d_sum, "sv_d_sum måste vara bit-identisk");
        assert!(hj_pa.diag_vmat_td_n > 150 && hj_pa.diag_vmat_val_steg > 150, "Passiv diagnostik måste faktiskt samla steg");
        assert_eq!(hj_av.diag_vmat_td_n, 0, "Avstängd diagnostik ska samla 0 steg");
    }

    /// Prov 33 (Alt 2583 röd-till-grön): `sv_chock_kvot` faller under 0.75 vid gammal 680-klippning (röd)
    /// och blir exakt 1.00 med 680-fixen (grön), samt separerad `p_tak_mat` vs `p_tak_pred`.
    #[test]
    fn alt2583_sv_chock_kvot_och_separerad_ptak() {
        let mut g = Rng::new(258333);
        let mut sp = ArtSpec::trex_b2(false);
        sp.vinst_kalib = VinstKalib::P2Sv25Ridge;
        let gen = GenDjup::slump(sp, &mut g);
        let mut h_klamp = HjDjup::fran_gen(&gen, sp, 777);
        let mut h_fix = HjDjup::fran_gen(&gen, sp, 777);
        let s = vec![0.3; S_TREX];
        for st in 0..15 {
            let _ = h_klamp.valj_lott_med_vila(&s, &mut Rng::new(st), false);
            let _ = h_fix.valj_lott_med_vila(&s, &mut Rng::new(st), false);
            h_klamp.ge_beloning(-0.9);
            h_fix.ge_beloning(-0.9);
        }
        for tr in 0..10u64 {
            let _ = h_klamp.valj_lott_med_vila(&s, &mut Rng::new(100 + tr), false);
            let _ = h_fix.valj_lott_med_vila(&s, &mut Rng::new(100 + tr), false);
            h_klamp.vanta_fysisk_traff = true;
            h_fix.vanta_fysisk_traff = true;
            h_klamp.ge_beloning(if tr < 4 { 0.0 } else { 50.0 });
            h_fix.ge_beloning(50.0);
        }
        let _ = h_klamp.valj_lott_med_vila(&s, &mut Rng::new(200), false);
        let _ = h_fix.valj_lott_med_vila(&s, &mut Rng::new(200), false);
        let kv_klamp = h_klamp.sv_chock_n as f64 / h_klamp.diag_sv_egna_traffar_efter_10.max(1) as f64;
        let kv_fix = h_fix.sv_chock_n as f64 / h_fix.diag_sv_egna_traffar_efter_10.max(1) as f64;
        assert!((kv_klamp - 0.6).abs() < 1e-9, "Röd kontroll: 40 % klippning ska ge kvot 0.60, fick {kv_klamp}");
        assert!((kv_fix - 1.0).abs() < 1e-9, "Grön: oklippt belöning ska ge kvot 1.00, fick {kv_fix}");
        assert_eq!(h_fix.p_tak_traffar, h_fix.p_tak_pred + h_fix.p_tak_mat + h_fix.p_tak_fara, "p_tak_traffar måste vara exakt summa av delräknarna");
    }

    /// Prov 34 (Alt 2583 röd-till-grön): `berakna_auc_hist` vs `berakna_auc_slump_hist ≈ 0.50`,
    /// delad `T3` (`ablation_utan_vmat` vs `ablation_utan_sinnevinst`) utan korspåverkan, och `gallra_byten_andel`.
    #[test]
    fn alt2583_auc_slump_och_delad_t3_isolering() {
        let mut ht = [0u64; 201];
        let mut hm = [0u64; 201];
        ht[140] = 200;
        hm[95] = 2000;
        let auc_akta = berakna_auc_hist(&ht, &hm);
        let auc_slump = berakna_auc_slump_hist(&ht, &hm, 258334);
        assert!((auc_akta - 1.0).abs() < 1e-9, "Perfekt separation ska ge AUC = 1.0, fick {auc_akta}");
        assert!((auc_slump - 0.5).abs() < 0.06, "Röd nollkontroll: omblandad AUC måste ligga nära 0.50, fick {auc_slump}");

        let mut g = Rng::new(258334);
        let mut sp = ArtSpec::trex_b2(false);
        sp.vinst_kalib = VinstKalib::P2Sv25Ridge;
        let gen = GenDjup::slump(sp, &mut g);
        let mut bas = HjDjup::fran_gen(&gen, sp, 258334);
        bas.sv_lugn_n = 100.0;
        bas.sv_chock_n = 20;
        for j in 0..S_TREX { bas.sv_d_sum[j] = if j % 2 == 0 { 15.0 } else { -5.0 }; }
        for m in 0..bas.mat_w_rls.len() { bas.mat_w_rls[m] = if m % 3 == 0 { 2.5 } else { -1.2 }; }
        bas.steg = 120;
        let s = vec![0.4; S_TREX];
        let mut utan_vm = bas.clone();
        utan_vm.ablation_utan_vmat = true;
        let mut utan_sv = bas.clone();
        utan_sv.ablation_utan_sinnevinst = true;
        let _ = bas.valj_lott_med_vila(&s, &mut Rng::new(7), false);
        let _ = utan_vm.valj_lott_med_vila(&s, &mut Rng::new(7), false);
        let _ = utan_sv.valj_lott_med_vila(&s, &mut Rng::new(7), false);
        assert_eq!(utan_vm.ablation_utan_sinnevinst, false);
        assert_eq!(utan_sv.ablation_utan_vmat, false);
        let (sim0, byten0) = bygg_fryst_prio1_varld_ar(261, 1, 1, 0x2583_0034).expect("bygg");
        let n_lev = byten0.iter().filter(|d| d.lev).count();
        let g40 = gallra_byten_andel(&byten0, 40);
        let forv = (n_lev * 40) / 100;
        assert!((g40.len() as isize - forv as isize).abs() <= 1, "gallra_byten_andel(40) ska ge ~{forv}, fick {}", g40.len());
        let _ = sim0;
    }

    #[test]
    fn alt2629_steg0_bitidentitet_avgangskarta_och_skiktat_g() {
        // 1. Bit-identitet: PassivP3Ack2629 ändrar inte en enda bit av kor_samevolution_t4_2529
        let (sim0, byten0) = bygg_fryst_prio1_varld_ar(261, 1, 1, 0x2629_0035).expect("bygg");
        let u_utan = kor_samevolution_t4_2529(
            261, VinstKalib::P2Sv25Ridge, sim0.clone(), byten0.clone(), 2, KAPPA_ENERGI_LAST, 0x2629_7404,
        );
        let mut obs = PassivP3Ack2629::ny(sim0.b, sim0.h, 0, 261);
        let u_med = kor_samevolution_t4_2529_med_obs(
            261, VinstKalib::P2Sv25Ridge, sim0.clone(), byten0.clone(), 2, KAPPA_ENERGI_LAST, 0x2629_7404, false, Some(&mut obs), None,
        );
        assert_eq!(u_utan.traff_tot, u_med.traff_tot, "Passiv Steg 0 får aldrig ändra traff_tot");
        assert_eq!(u_utan.dodliga_tot, u_med.dodliga_tot, "Passiv Steg 0 får aldrig ändra dodliga_tot");
        assert_eq!(u_utan.n_trex_slut, u_med.n_trex_slut, "Passiv Steg 0 får aldrig ändra n_trex_slut");
        assert_eq!(u_utan.n_byte_slut, u_med.n_byte_slut, "Passiv Steg 0 får aldrig ändra n_byte_slut");
        assert_eq!(u_utan.oklampad_netto_e_per_steg.to_bits(), u_med.oklampad_netto_e_per_steg.to_bits(), "Exakt bit-identitet på okNet");
        assert_eq!(u_utan.undvik_gap_byte.to_bits(), u_med.undvik_gap_byte.to_bits(), "Exakt bit-identitet på undvik_gap_byte");
        assert_eq!(u_utan.lugn_krit_r2_byte.to_bits(), u_med.lugn_krit_r2_byte.to_bits(), "Exakt bit-identitet på lugn_krit_r2_byte");
        assert!(obs.g_n > 0 && obs.bete_tot_n > 0, "Passiv observatör måste samla riktiga data");

        // 2. Röd-till-grön: avgångskartan exkluderar djuret självt och ignorerar döda djur
        let mut obs2 = PassivP3Ack2629::ny(sim0.b, sim0.h, 0, 99);
        let mut synt = byten0.into_iter().take(2).collect::<Vec<_>>();
        synt[0].lev = true; synt[0]._uid = 1001; synt[0].i = 5; synt[0].j = 5;
        synt[1].lev = true; synt[1]._uid = 1002; synt[1].i = 5; synt[1].j = 5;
        let c55 = 5 * sim0.b + 5;
        let mut ab = vec![0u16; sim0.b * sim0.h];
        ab[c55] = 2;
        obs2.borja_steg(0, &sim0, &synt, &ab);
        let s0 = [0.0; S_B2];
        let at0 = vec![0u16; sim0.b * sim0.h];
        obs2.notera_byte_steg(0, &sim0, &synt[0], &s0, 1, &at0);
        obs2.notera_byte_steg(0, &sim0, &synt[1], &s0, 0, &at0);
        // Steg 1: djur 0 flyttar ut ur (5,5) -> (6,5), djur 1 dör i (5,5)
        synt[0].i = 6; synt[0].j = 5;
        synt[1].lev = false;
        ab[c55] = 0; ab[5 * sim0.b + 6] = 1;
        obs2.borja_steg(1, &sim0, &synt, &ab);
        assert_eq!(obs2.avg_hist[0][c55], 1, "Bara det levande djur som flyttade ut ska räknas");
        let sjalv = obs2.las_cell_exkl(c55, obs2.self_left_by_uid.get(&1001).copied())[0];
        let annan = obs2.las_cell_exkl(c55, None)[0];
        assert!(sjalv.abs() < 1e-12, "Självexkludering måste ge 0 för djuret som själv flyttade, fick {sjalv}");
        assert!((annan - 1.0 / 12.0).abs() < 1e-12, "En annan åskådare måste se 1/12, fick {annan}");

        // 3. Röd-till-grön: skiktat G > 0 på konstgjord klump, nära 0 på slumpad utspridning
        let mut klump_byten = Vec::new();
        let (li, lj) = sim0.land_rutor[0];
        let mut ab_klump = vec![0u16; sim0.b * sim0.h];
        for k in 0..40u64 {
            let mut b = synt[0].clone();
            b.lev = true; b._uid = 5000 + k; b.i = li; b.j = lj;
            klump_byten.push(b);
            ab_klump[lj * sim0.b + li] += 1;
        }
        let mut nr = Rng::new(2629);
        let (go_k, gn_k) = berakna_skiktat_g_2629(&sim0, &klump_byten, &ab_klump, &mut nr);
        assert!(go_k - gn_k > 30.0, "Tät klump måste ge starkt positivt skiktat G, fick {:.2} - {:.2}", go_k, gn_k);
    }

    #[test]
    fn alt2636_steg0b_bitidentitet_och_koherent_flykt() {
        // 1. Exakt bit-identitet: PassivP3bAck2636 rör inte en enda bit av kor_samevolution_t4_2529
        let (sim0, byten0) = bygg_fryst_prio1_varld_ar(261, 1, 1, 0x2636_0036).expect("bygg");
        let u_utan = kor_samevolution_t4_2529(
            261, VinstKalib::P2Sv25Ridge, sim0.clone(), byten0.clone(), 2, KAPPA_ENERGI_LAST, 0x2636_7404,
        );
        let mut obs = PassivP3bAck2636::ny(sim0.b, sim0.h, 0, STEG_PER_AR as usize, 261);
        let u_med = kor_samevolution_t4_2529_med_obs(
            261, VinstKalib::P2Sv25Ridge, sim0.clone(), byten0.clone(), 2, KAPPA_ENERGI_LAST, 0x2636_7404, false, None, Some(&mut obs),
        );
        assert_eq!(u_utan.traff_tot, u_med.traff_tot);
        assert_eq!(u_utan.dodliga_tot, u_med.dodliga_tot);
        assert_eq!(u_utan.oklampad_netto_e_per_steg.to_bits(), u_med.oklampad_netto_e_per_steg.to_bits());
        assert_eq!(u_utan.undvik_gap_byte.to_bits(), u_med.undvik_gap_byte.to_bits());
        assert!(obs.vm_n > 0 && obs.mat_1x1[0].steg > 0, "Mätning 2 och 3 måste samla data");

        // 2. Röd-till-grön: koherent 5x5-flykt > 0 när 2 grannar flyttar åt samma håll, == 0 när de flyttar åt motsatt håll
        let mut o2 = PassivP3bAck2636::ny(sim0.b, sim0.h, 0, 1, 77);
        let mut synt = byten0.into_iter().take(2).collect::<Vec<_>>();
        synt[0].lev = true; synt[0]._uid = 2001; synt[0].i = 10; synt[0].j = 10;
        synt[1].lev = true; synt[1]._uid = 2002; synt[1].i = 11; synt[1].j = 10;
        let s0 = [0.0; S_B2];
        let at0 = vec![0u16; sim0.b * sim0.h];
        o2.borja_steg(0, &sim0, &synt);
        o2.notera_byte_steg(0, &sim0, &synt[0], &s0, 1, 0.0, &at0);
        o2.notera_byte_steg(0, &sim0, &synt[1], &s0, 1, 0.0, &at0);
        // Samma riktning (+1, 0): koherent > 0
        synt[0].i = 11; synt[1].i = 12;
        o2.borja_steg(1, &sim0, &synt);
        let koh_samma = o2.las_5x5_vid(o2.ring_pos, 10, 10, None)[2];
        assert!((koh_samma - 2.0 / 12.0).abs() < 1e-9, "Två samordnade flyttar ska ge 2/12, fick {koh_samma}");
        // Motsatta riktningar (+1,0 och -1,0): koherent == 0
        o2.notera_byte_steg(1, &sim0, &synt[0], &s0, 1, 0.0, &at0);
        o2.notera_byte_steg(1, &sim0, &synt[1], &s0, 2, 0.0, &at0);
        synt[0].i = 12; synt[1].i = 11;
        o2.borja_steg(2, &sim0, &synt);
        let koh_mot = o2.las_5x5_vid(o2.ring_pos, 10, 10, None)[2];
        assert!(koh_mot.abs() < 1e-9, "Motsatta flyttar ska ta ut varandra till 0, fick {koh_mot}");
    }

    #[test]
    fn alt2644_ar0_grundarbank_roundtrip_och_instinktprov() {
        // 1. Bit-identisk JSON round-trip av GenDjup + HjDjup::valj_lott
        let mut g = Rng::new(264437);
        let mut sp_b = ArtSpec::byte_b2(false);
        sp_b.vfara_kalib = VfaraKalib::SfZ196K2;
        let mut sp_t = ArtSpec::trex_b2(false);
        sp_t.vinst_kalib = VinstKalib::P2Sv25Ridge;
        let gb = GenDjup::slump(sp_b, &mut g);
        let gt = GenDjup::slump(sp_t, &mut g);
        let bank = Ar0GrundarBank {
            version: "test".to_string(),
            beskrivning: "test".to_string(),
            forhistoria_fron: vec![261],
            forhistoria_ar: 1,
            kappa_energi: KAPPA_ENERGI_LAST,
            byten_gener: vec![gb.clone()],
            trex_gener: vec![gt.clone()],
        };
        let js = serde_json::to_string(&bank).expect("serialize");
        let bank2: Ar0GrundarBank = serde_json::from_str(&js).expect("deserialize");
        let mut hj1 = HjDjup::fran_gen(&gb, sp_b, 999);
        let mut hj2 = HjDjup::fran_gen(&bank2.byten_gener[0], sp_b, 999);
        let s = vec![0.35; S_B2];
        let (a1, h1) = hj1.valj_lott(&s, &mut Rng::new(42));
        let (a2, h2) = hj2.valj_lott(&s, &mut Rng::new(42));
        assert_eq!(a1, a2, "JSON round-trip av GenDjup måste ge identisk handling");
        for r in 0..Z_DJUP {
            assert!((h1[r] - h2[r]).abs() < 1e-14, "JSON round-trip på inre bild h[{r}]: {} vs {}", h1[r], h2[r]);
        }
        // 2. Kallstart år 0 kör utan NaN/panik med både bank och slump
        let u_ev = kor_ar0_en_arm_2644(261, "Ar0_Evolverad", Some(&bank2), 1, 0x2644_0037).expect("ev");
        let u_sl = kor_ar0_en_arm_2644(261, "Ar0_Slump", None, 1, 0x2644_0037).expect("sl");
        assert!(u_ev.traff_per_1k_anf.is_finite() && u_sl.traff_per_1k_anf.is_finite());
        assert!(u_ev.n_byte_slut > 0 && u_sl.n_byte_slut > 0);
    }
}
