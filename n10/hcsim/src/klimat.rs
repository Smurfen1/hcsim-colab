//! Klimatet: kopierat ur `n10/varld/klimat.rs` (Klimat::ny, fas, g, l, vat, ft, medel).
//! Radhänvisningar gäller källfilen 2026-11-21. Inga dalar; samma kurva överallt.

use serde::{Deserialize, Serialize};

use crate::tal;

/// Årsmedlen räknas över fasen i så många lika steg (`klimat.rs` rad 6).
pub const PUNKTER: usize = tal::PUNKTER;
/// Dygn per år i fasräkningen (`klimat.rs` rad 7).
pub const DYGN: f64 = tal::DYGN;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Klimat {
    pub ar: f64,
    pub phi: f64,
    pub eps: f64,
    pub m: f64,
    pub a: f64,
    pub fas_tmax: f64,
    pub vat_vinter: bool,
    pub w_torr: f64,
    pub platt: bool,
    q_medel: f64,
    g_norm: f64,
    pub g_medel: f64,
}

/// 0 vid 0 °C och lägre, 1 vid 20 °C och högre (`klimat.rs` rad 14).
pub fn ft(t: f64) -> f64 {
    (t / 20.0).clamp(0.0, 1.0)
}

impl Klimat {
    /// Som `Klimat::ny` i `klimat.rs` rad 18–27, med fasta tal från `tal` (KLIMAT alltid på).
    pub fn ny(ar_steg: f64) -> Klimat {
        let mut x = Klimat {
            ar: ar_steg,
            phi: tal::BREDD,
            eps: tal::LUTNING,
            m: tal::T_MEDEL,
            a: tal::T_AMPL,
            fas_tmax: 0.5 + tal::T_FORSKJ_DYGN / DYGN,
            vat_vinter: tal::VAT_VINTER > 0.0,
            w_torr: tal::W_TORR,
            platt: tal::PLATT > 0.0,
            q_medel: 1.0,
            g_norm: 1.0,
            g_medel: 1.0,
        };
        x.q_medel = medel(|f| x.q(f));
        x.g_norm = medel(|f| x.l(f) * ft(x.temp(f)));
        x.g_medel = medel(|f| x.g(f));
        x
    }

    /// Fas i året: 0 vid vintersolståndet (`klimat.rs` rad 29).
    pub fn fas(&self, t: i64) -> f64 {
        (t as f64 % self.ar) / self.ar
    }

    pub fn dekl(&self, fas: f64) -> f64 {
        -self.eps.to_radians() * (2.0 * std::f64::consts::PI * fas).cos()
    }

    fn h0(&self, fas: f64) -> f64 {
        (-(self.phi.to_radians().tan()) * self.dekl(fas).tan())
            .clamp(-1.0, 1.0)
            .acos()
    }

    fn q(&self, fas: f64) -> f64 {
        let (p, d, h) = (self.phi.to_radians(), self.dekl(fas), self.h0(fas));
        h * p.sin() * d.sin() + p.cos() * d.cos() * h.sin()
    }

    /// Ljusfaktorn L(t) (`klimat.rs` rad 36).
    pub fn l(&self, fas: f64) -> f64 {
        if self.platt {
            1.0
        } else {
            self.q(fas) / self.q_medel
        }
    }

    pub fn temp(&self, fas: f64) -> f64 {
        self.m + self.a * (2.0 * std::f64::consts::PI * (fas - self.fas_tmax)).cos()
    }

    /// Våt säsong (`klimat.rs` rad 40).
    pub fn vat(&self, fas: f64) -> bool {
        let vinter = fas >= 0.75 || fas < 0.25;
        if self.vat_vinter {
            vinter
        } else {
            !vinter
        }
    }

    pub fn w(&self, fas: f64) -> f64 {
        if self.platt || self.vat(fas) {
            1.0
        } else {
            self.w_torr
        }
    }

    /// Tillväxtfaktorn G(t) (`klimat.rs` rad 42).
    pub fn g(&self, fas: f64) -> f64 {
        if self.platt {
            1.0
        } else {
            self.l(fas) * ft(self.temp(fas)) * self.w(fas) / self.g_norm
        }
    }
}

fn medel(f: impl Fn(f64) -> f64) -> f64 {
    (0..PUNKTER)
        .map(|i| f((i as f64 + 0.5) / PUNKTER as f64))
        .sum::<f64>()
        / PUNKTER as f64
}

// --- Alt 2755 (Steg K1): Realistisk klimat- och årstidsåterväxt (Lean 4 D-38) ---

/// Köldtröskel (°C) under vilken höstliga kyldygn samlas (matchar `dinobiom::vaxtdynamik` och CLAMP Frenchman).
pub const KYLDYGN_TROSKEL_C: f64 = 11.0;
/// Minsta antal sammanhängande höstliga kyldygn innan lövfällning startar (Håkans biologiska regel 2026-11-25).
pub const MIN_KYLDYGN_FOR_FALL: f64 = 10.0;

/// Mjuk, kontinuerlig årsfuktkurva i `[0.55, 1.00]` utan mars/september-hack:
/// fuktigast under vår och försommar (`fas = 0.35`, CLAMP Frenchman växtsäsong), torrare sensommar/höst (`fas = 0.85`).
#[inline]
pub fn mjuk_fukt_kurva(fas: f64) -> f64 {
    0.775 + 0.225 * (2.0 * std::f64::consts::PI * (fas - 0.35)).cos()
}

/// Lokal markfuktighet i en ruta med grundvattenbuffert `buffert ∈ [0, 1]` vid regional fukt `reg_fukt` (Lean 4 D-38).
#[inline]
pub fn lokal_fukt(buffert: f64, reg_fukt: f64) -> f64 {
    let b = buffert.clamp(0.0, 1.0);
    let w = reg_fukt.clamp(0.15, 1.35);
    (b + (1.0 - b) * w).clamp(0.15, 1.35)
}

/// Gruppvis årstids- och fuktrespons för kartans 6 växtgrupper:
/// `0=lovtrad`, `1=barrtrad`, `2=ort`, `3=ormbunke`, `4=kottepalm_ginkgo`, `5=vattenvaxt`.
#[inline]
pub fn grupp_sasong_faktor(grupp: usize, ljus: f64, temp_c: f64, fukt_ruta: f64, lov_kvar: f64) -> f64 {
    let l = ljus.max(0.0);
    let f = fukt_ruta.clamp(0.15, 1.35);
    match grupp {
        0 => l * ft(temp_c) * f * (0.12 + 0.88 * lov_kvar.clamp(0.08, 1.0)),
        1 => 0.35 + 0.65 * (l * ft(temp_c + 2.0) * f.powf(0.65)),
        2 => 0.06 + 0.94 * (l * ft(temp_c) * f.powf(1.85)),
        3 => 0.10 + 0.90 * (l * ft(temp_c) * f.powf(1.50)),
        4 => 0.22 + 0.78 * (l * ft(temp_c + 1.0) * f.powf(0.85)),
        _ => 0.20 + 0.80 * (l * ft(temp_c + 1.5)),
    }
}

/// Deterministiskt år-till-år vädertillstånd + kyldygn-styrd höstlövfällning (Alt 2755, Steg K1; EGET VAL).
#[derive(Clone, Debug)]
pub struct KlimatK1Tillstand {
    pub med_torrar: bool,
    pub ar_regn_forra: f64,
    pub ar_regn_nu: f64,
    pub ar_dtemp_forra: f64,
    pub ar_dtemp_nu: f64,
    pub kyldygn: f64,
    pub lov_kvar: f64,
    pub aktuellt_ar: i64,
    rng_state: u64,
}

impl KlimatK1Tillstand {
    pub fn ny(fro: u64, med_torrar: bool) -> Self {
        let mut s = fro ^ 0x2755_C11A_7E01;
        if s == 0 {
            s = 0x9E37_79B9_7F4A_7C15;
        }
        Self {
            med_torrar,
            ar_regn_forra: 1.0,
            ar_regn_nu: 1.0,
            ar_dtemp_forra: 0.0,
            ar_dtemp_nu: 0.0,
            kyldygn: 0.0,
            lov_kvar: 1.0,
            aktuellt_ar: 0,
            rng_state: s,
        }
    }

    #[inline]
    fn nasta_u(&mut self) -> f64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uppdaterar årsväder och kyldygn för steg `steg` och returnerar `(reg_fukt, temp_c, lov_kvar, ar_regn_eff)`.
    pub fn uppdatera(&mut self, steg: i64, ar_steg: f64, temp_bas: f64, fas: f64) -> (f64, f64, f64, f64) {
        let ar_idx = (steg as f64 / ar_steg.max(1.0)).floor() as i64;
        if ar_idx != self.aktuellt_ar {
            self.aktuellt_ar = ar_idx;
            self.ar_regn_forra = self.ar_regn_nu;
            self.ar_dtemp_forra = self.ar_dtemp_nu;
            if self.med_torrar {
                let u1 = self.nasta_u();
                let u2 = self.nasta_u();
                let u3 = self.nasta_u();
                let u4 = self.nasta_u();
                // Naturligt år-till-år väder (EGET VAL): 22 % torrår, 22 % våtår, 56 % normalår, mild AR(1)-kvardröjning.
                let regn_mal = if u1 < 0.22 {
                    0.32 + 0.26 * u2
                } else if u1 > 0.78 {
                    1.18 + 0.24 * u2
                } else {
                    0.85 + 0.30 * u2
                };
                self.ar_regn_nu = (0.30 * self.ar_regn_forra + 0.70 * regn_mal).clamp(0.32, 1.42);
                let dt_mal = 2.4 * (u3 - u4);
                self.ar_dtemp_nu = (0.40 * self.ar_dtemp_forra + 0.60 * dt_mal).clamp(-2.2, 2.2);
            } else {
                self.ar_regn_nu = 1.0;
                self.ar_dtemp_nu = 0.0;
            }
        }
        // Mjuk cosinusövergång över årets första 10 % så årsbytet aldrig skapar något hack
        let blend = if fas < 0.10 {
            0.5 - 0.5 * (std::f64::consts::PI * (fas / 0.10)).cos()
        } else {
            1.0
        };
        let ar_regn = self.ar_regn_forra + blend * (self.ar_regn_nu - self.ar_regn_forra);
        let ar_dtemp = self.ar_dtemp_forra + blend * (self.ar_dtemp_nu - self.ar_dtemp_forra);
        let temp_c = temp_bas + ar_dtemp;
        let reg_fukt = (mjuk_fukt_kurva(fas) * ar_regn).clamp(0.18, 1.35);

        // Biologisk kyldygn-styrd höstlövfällning (0 lövfällning i vår/sommar eller varm höst)
        let dt_dygn = DYGN / ar_steg.max(1.0);
        if (0.15..0.62).contains(&fas) {
            self.kyldygn = 0.0;
            self.lov_kvar = (self.lov_kvar + 0.06 * dt_dygn).min(1.0);
        } else {
            if temp_c < KYLDYGN_TROSKEL_C {
                self.kyldygn += dt_dygn;
            }
            if self.kyldygn >= MIN_KYLDYGN_FOR_FALL {
                self.lov_kvar = (self.lov_kvar - 0.035 * dt_dygn).max(0.08);
            }
        }
        (reg_fukt, temp_c, self.lov_kvar, ar_regn)
    }
}

/// Beräknar normaliseringsfaktorn så att Steg K1 under ett neutralt medelår har samma genomsnittliga
/// årsproduktion som nuvarande `klimat.g(fas).max(0.15)` (garanterar rättvis kausal jämförelse).
pub fn klimat_k1_norm_referens(klimat: &Klimat) -> f64 {
    let n_steg = 400usize;
    let mut g_gammal_sum = 0.0;
    let mut g_k1_sum = 0.0;
    let mut st = KlimatK1Tillstand::ny(0, false);
    // Värm upp kyldygn ett år så fas=0 börjar i riktig vintervila
    for s in 0..n_steg {
        let f = (s as f64) / (n_steg as f64);
        let _ = st.uppdatera(s as i64, n_steg as f64, klimat.temp(f), f);
    }
    // Referensviktning enligt `skedeb2.rs` (`[lovtrad, barrtrad, ort, ormbunke, kottepalm, vattenvaxt]`)
    const P_REF_W: [f64; 6] = [
        0.50 * 0.574,
        0.00 * 0.062,
        0.10 * 0.664,
        0.02 * 0.345,
        0.01 * 0.574,
        0.00 * 0.600,
    ];
    let p_tot: f64 = P_REF_W.iter().sum();
    for s in 0..n_steg {
        let f = (s as f64) / (n_steg as f64);
        g_gammal_sum += klimat.g(f).max(0.15);
        let (reg_f, tc, lov, _) = st.uppdatera((n_steg + s) as i64, n_steg as f64, klimat.temp(f), f);
        let l = klimat.l(f);
        let fukt = lokal_fukt(0.20, reg_f);
        let mut gr_s = 0.0;
        for (g, &w) in P_REF_W.iter().enumerate() {
            if w > 0.0 {
                gr_s += (w / p_tot) * grupp_sasong_faktor(g, l, tc, fukt, lov);
            }
        }
        g_k1_sum += gr_s;
    }
    if g_k1_sum > 1e-9 {
        g_gammal_sum / g_k1_sum
    } else {
        1.0
    }
}
