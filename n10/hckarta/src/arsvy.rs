//! Rent Rust-årskontrakt för Hell Creek-landskapets geologi och ekologiska potential över
//! `979 000` år (Håkans Alt 2291 samt förtydligande 2026-11-26 16:02; utredning
//! `n10/docs/2026-11-26-utredning-landskap-979k.md`).
//!
//! Bygger direkt på kartans befintliga standard 2 (`karta_for_ar_lutning(..., 2, 2, 2)`), `bytesar`
//! (Alt 1828) och `rakna_basunderlag` (Alt 2180/2189), helt utan externa lådor och utan någon
//! påhittad landhöjning eller havsöversvämning i Montana-fönstret (Fowler 2020, Hasler & Renne 2025,
//! Roberts m.fl. 2026, `kust.json` Alt 1618–1621).
//!
//! **Viktig avgränsning för växtligheten (Håkans förtydligande 2026-11-26 16:02):**
//! Kartans växtfält (`vmax_rel`, `vaxt_grupp`, `kron_tathet`, `vaxt_potential_grupper` och `vmax`)
//! uttrycker **enbart ekologisk potential / habitat-tak** utifrån flodlopp, vatten, mark och
//! grundklimat — **inte** en fastlåst faktisk växtlighet. Den faktiska växtligheten i simuleringen
//! ska vara flexibel och utvecklas dynamiskt och evolutionärt av bete, årstider, naturliga
//! störningar och succession (samordnas med sessionen **Växtlighet**).
//!
//! Användning:
//! - **3Dvarlden (`dinobiom`):** anropar `arsbild_for_ar` direkt (eller CLI `--arsbild-ar`) för
//!   läget "Välj visst år (0–979 000)" i webbvyn utan att störa BRAIN:s live-simulering.
//! - **Växtlighet:** läser `vaxt_potential_grupper`, `vmax_rel`, `kron_tathet` och `vatten` som
//!   yttre habitat-tak vid flodbyten medan faktisk biomassa, art-/gruppsammansättning och
//!   evolutionära växtegenskaper styrs fritt av floramodellen.
//! - **BRAIN (`hcsim`/`kartbild2073`):** använder `bytestider_ar` / `nasta_byte_ar` för att bara
//!   räkna om landskapet vid de 69 faktiska bytesåren (0 CPU-kostnad däremellan).

use crate::{
    bytesar, karta_for_ar_lutning, kron_tathet_av, rakna_basunderlag, tillampa_fluvial100,
    vaxt_tathet_ruta_standard, Kalla, Omrade, Period, Tidtabell, Vatten, FARA_BREDD_MAX_M,
    FARA_BREDD_MIN_M, FLUVIAL100_NOTIS, VAXT_N,
};

/// Standardbredd (i rutor) för randbältet runt mittfönstret i `hcsim`:s Live-karta (`BALTE_K = 8`,
/// totalt `80 × 64` rutor med mittfönster `64 × 48`; Håkans Alt 1725 och Alt 2351).
pub const LIVE_BALTE_K: usize = 8;

/// Tidtabellens basår (år före K-Pg, Roberts m.fl. 2026) där `karta_for_ar_lutning(..., 1, 1, 1)`
/// exakt motsvarar `hcsim`:s ursprungliga `karta_full` utan föregående loppbyten.
const BASEN_T_AR: f64 = 1_081_000.0;
/// Övergången C30n/C29r (Äldre -> Övre i `tidtabell.tsv`, år före K-Pg = `ar 689 000`).
const OVRE_T_AR: f64 = 290_000.0;
const OVRE_START_AR: f64 = ARSVY_MAX_AR - OVRE_T_AR;

/// Simuleringens hela tidsspann i år: år 0 = 67,0 Ma (`t = 979 000`), år 979 000 = K-Pg (`t = 0`).
pub const ARSVY_MAX_AR: f64 = 979_000.0;

/// Visuell skala för `vmax` i `HcKartData` (`dinobiom/src/sim/hckartdata.rs` normerar mot `800.0`).
pub const ARSVY_VMAX_SKALA: f32 = 800.0;

/// Källbelagd status för kust och basnivå i Montana-fönstret (Fowler 2020, Hasler & Renne 2025,
/// Roberts m.fl. 2026, `kust.json` Alt 1618–1621).
pub const KUST_NOTIS_MONTANA: &str =
    "0 hav i Montana-fönstret (128×96 km); flack flodslätt i balans med ~25,8 cm/kyr sedimentpålagring (Roberts 2026), närmaste kända marina tunga Cantapeta ~508 km österut i North Dakota (Fowler 2020, kust.json).";

/// Obligatorisk avgränsningsmärkning enligt Håkans förtydligande 2026-11-26 16:02:
/// kartans växtfält anger bara ekologisk potential / habitat-tak, aldrig en låst faktisk växtlighet.
pub const VAXT_POTENTIAL_NOTIS: &str =
    "ekologisk_potential_ej_fast_vaxtlighet: vmax_rel, vaxt_grupp, kron_tathet, vaxt_potential_grupper och vmax anger endast ekologisk potential (habitat-tak) ur flod, mark och grundklimat; faktisk växtlighet i simuleringen ska vara dynamisk och evolutionär (bete, årstider, störningar, succession; sessionen Växtlighet).";

/// Standardfönstret för Hell Creek-kartan: 64 × 48 rutor à 2 km (128 × 96 km = 12 288 km²).
pub fn standard_omrade() -> Omrade {
    Omrade {
        lat0: 47.0,
        lon0: -108.0,
        b: 64,
        h: 48,
        ruta_m: 2000.0,
    }
}

/// Färdig årsbild av Hell Creek-landskapets geologi och ekologiska växtpotential vid
/// simuleringsåret `ar` (`0..=979 000`), direkt kompatibel med `dinobiom::sim::hckartdata::HcKartData`.
///
/// **OBS (Håkans förtydligande 2026-11-26 16:02):** `vaxt_ar_potential` är alltid `true`. Alla
/// växtfält här (`kron_tathet`, `vaxt_grupp`, `vaxt_potential_grupper`, `vmax_rel`, `vmax`) är
/// enbart **ekologisk potential / habitat-tak** utifrån flod, mark och grundklimat — inte en
/// fastlåst faktisk växtlighet. I en aktiv simulering styr bete, årstider, störningar, succession
/// och växternas egen evolution (sessionen **Växtlighet**) den faktiska växtligheten fritt.
#[derive(Clone, Debug, PartialEq)]
pub struct HcArsBild {
    pub rubrik: String,
    pub ar: f64,
    pub t_fore_kpg: f64,
    pub fro: u64,
    pub period: Period,
    pub b: usize,
    pub h: usize,
    pub nasta_byte_ar: Option<f64>,
    pub bytestider_ar: Vec<f64>,
    /// Vattenkod per ruta kompatibel med `HcKartData::vatten`:
    /// `0` = land, `1` = rinnande flodfåra (`fara_andel > 0` eller `Flodfara`), `2` = träsk, `3` = sjö, `4` = bräckt, `5` = hav.
    pub vatten: Vec<u8>,
    /// Andel land per ruta i `[0.0, 1.0]` (`1.0 - vattenyta_andel`).
    pub landandel: Vec<f32>,
    /// **Ekologisk potential (habitat-tak):** potentiellt krontäcke (lövträd + barrträd +
    /// kottepalm/ginkgo) per ruta i `[0.0, 1.0]` ur `BasUnderlag` — inte fast faktisk skog.
    pub kron_tathet: Vec<f32>,
    /// **Ekologisk potential (habitat-tak):** potentiellt dominerande växtgrupp `0..5` per ruta
    /// (0=lövträd, 1=barrträd, 2=ört, 3=ormbunke, 4=kottepalm/ginkgo, 5=vattenväxt) — inte fast
    /// faktisk artsammansättning.
    pub vaxt_grupp: Vec<u8>,
    /// **Ekologisk potential (habitat-tak) per växtgrupp** (`[f32; 6]` ur `FlodAndelar::vaxt_tathet`,
    /// inklusive vattenväxter på sjörutor) för sessionen **Växtlighet** att använda som yttre
    /// miljö-/habitat-tak vid flod- och periodbyten.
    pub vaxt_potential_grupper: Vec<[f32; VAXT_N]>,
    /// **Ekologisk potential (habitat-tak):** sammanlagd potentiell landväxttäthet per ruta i `[0.0, 1.0]`.
    pub vmax_rel: Vec<f32>,
    /// Obetad utgångsreferens i fristående geologisk årsvy (`v == vmax` i `HcKartData`-skala `0..=800`).
    /// Ersätts av faktisk, dynamisk och evolutionär växtlighet så snart djur/floramodell körs.
    pub v: Vec<f32>,
    /// **Ekologisk potential (habitat-tak)** i `HcKartData`-skala (`0..=800`).
    pub vmax: Vec<f32>,
    /// Maskinläsbar flagga: alltid `true` i `hckarta::arsbild_for_ar` (växtfälten är potential, ej fast växtlighet).
    pub vaxt_ar_potential: bool,
    /// Klartextmärkning av växtfältens betydelse (Håkans förtydligande 2026-11-26 16:02).
    pub vaxt_notis: String,
    /// Kartans höjd i meter: i `arsbild_bas_for_ar` exakt `k.hojd`, i `arsbild_for_ar` inkl.
    /// källbelagd 100–1 000-års lokal levé-/splay-/korvsjö-relief vid bevarad regional medelhöjd (Alt 2330).
    pub hojd_m: Vec<f32>,
    /// Lokal höjdändring i meter mot bas-DEM per ruta (`0.0` vid år 0 och i `arsbild_bas_for_ar`).
    pub lokal_relief_delta_m: Vec<f32>,
    /// Antal rutor vars vattenklass ändrats av 100–1 000-års floddynamik jämfört med bas-kartan.
    pub fluvial_andrade_rutor: usize,
    /// Antal sidoförskjutna flodfårerutor (lateral flodmeandring).
    pub fluvial_meander_rutor: usize,
    /// Antal aktiva korvsjörutor och igenväxande korvsjöträsk.
    pub fluvial_korvsjo_rutor: usize,
    /// Antal aktiva lokala vallgenombrott (`crevasse splays`).
    pub fluvial_splay_rutor: usize,
    /// Klartextnotis om den 100–1 000-års fluviala dynamiken (Alt 2330).
    pub fluvial_notis: String,
    pub kust_notis: String,
}

fn period_sv(p: Period) -> &'static str {
    match p {
        Period::Aldre => "Äldre",
        Period::Ovre => "Övre",
        Period::Gransen => "Gränsen",
    }
}

fn period_kod(p: Period) -> &'static str {
    match p {
        Period::Aldre => "Aldre",
        Period::Ovre => "Ovre",
        Period::Gransen => "Gransen",
    }
}

/// Returnerar samtliga flod- och periodbytesår i stigande ordning (`0 < ar <= 979 000`) för givet frö.
pub fn bytestider_ar(tt: &Tidtabell, fro: u64) -> Vec<f64> {
    // `bytesar` ger fallande `t` (år före K-Pg) i `(0..=979_000)` -> omvandla till stigande `ar = 979_000 - t`.
    let tider_t = bytesar(tt, fro, ARSVY_MAX_AR, 0.0);
    let mut ar_lista: Vec<f64> = tider_t.into_iter().map(|t| ARSVY_MAX_AR - t).collect();
    ar_lista.sort_by(|a, b| a.total_cmp(b));
    ar_lista
}

/// Bygger det utvidgade kartområdet `(b + 2k) × (h + 2k)` med `balte_k` rutor randbälte åt alla
/// fyra väderstreck (exakt samma sydvästförskjutning som `hcsim::utforsk::bygg_sim_balte`, Alt 1725
/// och Alt 2351). Vid `balte_k == 0` returneras `omr` oförändrat.
pub fn omrade_med_balte(omr: &Omrade, balte_k: usize) -> Omrade {
    if balte_k == 0 {
        return omr.clone();
    }
    let lat0 = omr.lat0 - (balte_k as f64 * omr.ruta_m) / 111_320.0;
    let lon0 = omr.lon0 - (balte_k as f64 * omr.ruta_m) / (111_320.0 * lat0.to_radians().cos());
    Omrade {
        lat0,
        lon0,
        b: omr.b + 2 * balte_k,
        h: omr.h + 2 * balte_k,
        ruta_m: omr.ruta_m,
    }
}

fn ar_till_t_live_balte(ar: f64) -> f64 {
    if ar <= OVRE_START_AR {
        (BASEN_T_AR - ar * (BASEN_T_AR - OVRE_T_AR) / OVRE_START_AR).clamp(OVRE_T_AR, BASEN_T_AR)
    } else {
        (ARSVY_MAX_AR - ar).clamp(0.0, OVRE_T_AR)
    }
}

fn t_till_ar_live_balte(t: f64) -> f64 {
    if t > OVRE_T_AR {
        ((BASEN_T_AR - t) * OVRE_START_AR / (BASEN_T_AR - OVRE_T_AR)).clamp(0.0, OVRE_START_AR)
    } else {
        (ARSVY_MAX_AR - t).clamp(OVRE_START_AR, ARSVY_MAX_AR)
    }
}

/// Returnerar samtliga storskaliga flod- och periodbytesår i stigande ordning (`0 < ar <= 979 000`)
/// för det Live-matchade randbältesläget (`arsbild_for_ar_med_balte`, Alt 2351).
pub fn bytestider_ar_med_balte(tt: &Tidtabell, fro: u64) -> Vec<f64> {
    let tider_t = bytesar(tt, fro, BASEN_T_AR, 0.0);
    let mut ar_lista: Vec<f64> = tider_t
        .into_iter()
        .filter(|&t| t < BASEN_T_AR)
        .map(t_till_ar_live_balte)
        .filter(|&a| a > 0.0)
        .collect();
    ar_lista.sort_by(|a, b| a.total_cmp(b));
    ar_lista.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    ar_lista
}

/// Som [`arsbild_bas_for_ar`], men genererad på `hcsim`:s Live-område med randbälte `balte_k`
/// (`LIVE_BALTE_K = 8` → `80 × 64` rutor, utskuret mittfönster `64 × 48`, flodversion 1 / riktning 1 /
/// lutning 1) utan 100–1 000-års överlagring (Alt 2351). Vid `ar == 0.0` och `balte_k == 8` blir
/// mittfönstrets flod-, sjö-, träsk- och landandelskarta **exakt `3 072 / 3 072` identisk** med
/// `hcsim`:s Live-karta (`kartbild-live.json`).
pub fn arsbild_bas_for_ar_med_balte(
    k: &Kalla,
    tt: &Tidtabell,
    omr: &Omrade,
    balte_k: usize,
    ar: f64,
    fro: u64,
) -> Result<HcArsBild, String> {
    arsbild_inre_med_balte(k, tt, omr, balte_k, ar, fro, false)
}

/// Som [`arsbild_for_ar`], men genererad ur `hcsim`:s exakta Live-karta med randbälte `balte_k`
/// (`LIVE_BALTE_K = 8`, mittfönster `64 × 48`) så att den geologiska årsvyn på
/// `http://192.168.1.132:8798/` startar i **exakt samma flod-, sjö-, träsk- och landandelskarta vid
/// år `0`** som `Följ live`, och låter både `100–1 000`-års floddynamik (`Alt 2330`) och långsiktiga
/// flod-/periodbyten (`0–979 000` år) utvecklas ur samma värld (Håkans Alt 2351).
pub fn arsbild_for_ar_med_balte(
    k: &Kalla,
    tt: &Tidtabell,
    omr: &Omrade,
    balte_k: usize,
    ar: f64,
    fro: u64,
) -> Result<HcArsBild, String> {
    arsbild_inre_med_balte(k, tt, omr, balte_k, ar, fro, true)
}

fn arsbild_inre_med_balte(
    k: &Kalla,
    tt: &Tidtabell,
    omr: &Omrade,
    balte_k: usize,
    ar: f64,
    fro: u64,
    med_fluvial100: bool,
) -> Result<HcArsBild, String> {
    if !ar.is_finite() || !(0.0..=ARSVY_MAX_AR).contains(&ar) {
        return Err(format!(
            "ogiltigt simuleringsår {ar}: måste ligga inom 0..={ARSVY_MAX_AR}"
        ));
    }
    let t_fore_kpg = (ARSVY_MAX_AR - ar).clamp(0.0, ARSVY_MAX_AR);
    let t_eff = ar_till_t_live_balte(ar);
    let omr_tot = omrade_med_balte(omr, balte_k);
    // Exakt samma flodversion=1, riktning=1, lutning=1 som `hcsim::utforsk::bygg_sim_balte` (`karta_full`).
    let (kart, _) = karta_for_ar_lutning(k, tt, &omr_tot, t_eff, fro, 1, 1, 1)?;

    let fb = omr.b;
    let fh = omr.h;
    let n = fb * fh;
    let period = kart.period.varden[0];
    let bt_ar = bytestider_ar_med_balte(tt, fro);
    let nasta_byte_ar = bt_ar.iter().copied().find(|&b_ar| b_ar > ar);
    let epok_start_ar = bt_ar
        .iter()
        .copied()
        .rfind(|&b_ar| b_ar <= ar)
        .unwrap_or(0.0);

    // Samma log-median av fårbreddsbandet 100–320 m som `hcsim::sim::fara_bredd_m` (Alt 1624/1625).
    let fara_med_m = (FARA_BREDD_MIN_M * FARA_BREDD_MAX_M).sqrt();
    let flod_la = (1.0 - fara_med_m / omr.ruta_m).clamp(0.0, 1.0) as f32;

    let mut vatten = Vec::with_capacity(n);
    let mut landandel = Vec::with_capacity(n);
    let mut kron_tathet = Vec::with_capacity(n);
    let mut vaxt_grupp = Vec::with_capacity(n);
    let mut vaxt_potential_grupper = Vec::with_capacity(n);
    let mut vmax_rel = Vec::with_capacity(n);
    let mut vmax = Vec::with_capacity(n);
    let mut hojd_m = Vec::with_capacity(n);

    for j in 0..fh {
        for i in 0..fb {
            let c_tot = (j + balte_k) * omr_tot.b + (i + balte_k);
            let vt = kart.vattentyp.varden[c_tot];
            let vkod: u8 = match vt {
                Vatten::Hav => 5,
                Vatten::Brackt => 4,
                Vatten::Sjo => 3,
                Vatten::Trask => 2,
                Vatten::Flodfara => 1,
                Vatten::Land => 0,
            };
            vatten.push(vkod);

            // Exakt samma landandelsregel som `hcsim::sim::landandel_av` (så år 0 matchar Live 100 %).
            let la: f32 = match vt {
                Vatten::Land | Vatten::Trask => 1.0,
                Vatten::Flodfara => flod_la,
                Vatten::Sjo | Vatten::Brackt | Vatten::Hav => 0.0,
            };
            landandel.push(la);

            let (balte_proxy, vall_proxy) = if vt == Vatten::Flodfara {
                (0.40_f32, 0.20_f32)
            } else {
                (0.0_f32, 0.0_f32)
            };
            let vt_arr = vaxt_tathet_ruta_standard(vt, period, balte_proxy, vall_proxy);
            let mut pot_g = [0.0f32; VAXT_N];
            let mut bast_g = 0u8;
            let mut bast_v = -1.0f32;
            let mut tot = 0.0f32;
            for g in 0..VAXT_N {
                let val = vt_arr[g].max(0.0);
                pot_g[g] = val;
                tot += val;
                if val > bast_v {
                    bast_v = val;
                    bast_g = g as u8;
                }
            }
            let kron = if vkod >= 3 { 0.0 } else { kron_tathet_av(pot_g) };
            kron_tathet.push(kron);
            vaxt_potential_grupper.push(pot_g);
            vaxt_grupp.push(bast_g);

            let rel = if vkod >= 3 {
                0.0
            } else {
                tot.clamp(0.0, 1.0)
            };
            vmax_rel.push(rel);
            let vm = if vkod >= 3 {
                0.0
            } else {
                (rel / 0.65).clamp(0.0, 1.0) * ARSVY_VMAX_SKALA
            };
            vmax.push(vm);
            hojd_m.push(kart.hojd.varden[c_tot]);
        }
    }

    let mut v = vmax.clone();

    let (
        lokal_relief_delta_m,
        fluvial_andrade_rutor,
        fluvial_meander_rutor,
        fluvial_korvsjo_rutor,
        fluvial_splay_rutor,
        fluvial_notis,
    ) = if med_fluvial100 {
        let ut = tillampa_fluvial100(
            fb,
            fh,
            ar,
            epok_start_ar,
            fro,
            None,
            &mut vatten,
            &mut landandel,
            &mut kron_tathet,
            &mut vaxt_grupp,
            &mut vaxt_potential_grupper,
            &mut vmax_rel,
            &mut vmax,
            &mut v,
            &mut hojd_m,
            ARSVY_VMAX_SKALA,
        );
        (
            ut.lokal_relief_delta_m,
            ut.andrade_rutor,
            ut.meander_rutor,
            ut.korvsjo_rutor,
            ut.splay_rutor,
            FLUVIAL100_NOTIS.to_string(),
        )
    } else {
        (
            vec![0.0f32; n],
            0,
            0,
            0,
            0,
            format!(
                "bas_arsvy_med_balte (bälte {} rutor, Live-matchad år 0, Alt 2351).",
                balte_k
            ),
        )
    };

    let rubrik = if med_fluvial100 && ar > 0.0 {
        format!(
            "Hell Creek år {:.0} ({}, frö {}, bälte {}) — Live-synkat landskap & 100–1000-års floddynamik (0 hav i Montana)",
            ar,
            period_sv(period),
            fro,
            balte_k
        )
    } else {
        format!(
            "Hell Creek år {:.0} ({}, frö {}, bälte {}) — Live-synkat landskap & växtpotential ur hckarta (0 hav i Montana)",
            ar,
            period_sv(period),
            fro,
            balte_k
        )
    };

    Ok(HcArsBild {
        rubrik,
        ar,
        t_fore_kpg,
        fro,
        period,
        b: fb,
        h: fh,
        nasta_byte_ar,
        bytestider_ar: bt_ar,
        vatten,
        landandel,
        kron_tathet,
        vaxt_grupp,
        vaxt_potential_grupper,
        vmax_rel,
        v,
        vmax,
        vaxt_ar_potential: true,
        vaxt_notis: VAXT_POTENTIAL_NOTIS.to_string(),
        hojd_m,
        lokal_relief_delta_m,
        fluvial_andrade_rutor,
        fluvial_meander_rutor,
        fluvial_korvsjo_rutor,
        fluvial_splay_rutor,
        fluvial_notis,
        kust_notis: KUST_NOTIS_MONTANA.to_string(),
    })
}

/// Beräknar den rena storskaliga bas-årsbilden för simuleringsåret `ar` (`0.0..=979_000.0`) i
/// standard 2 utan 100–1 000-års fluvial överlagring (Alt 2291-basen; ändras bara vid de stora
/// kanalbältes- och periodbytena i `bytestider_ar`, `hojd_m == k.hojd`).
pub fn arsbild_bas_for_ar(
    k: &Kalla,
    tt: &Tidtabell,
    omr: &Omrade,
    ar: f64,
    fro: u64,
) -> Result<HcArsBild, String> {
    arsbild_inre(k, tt, omr, ar, fro, false)
}

/// Beräknar en komplett, deterministisk årsbild för simuleringsåret `ar` (`0.0..=979_000.0`) i
/// standard 2 inklusive källbelagd 100–1 000-års fluvial dynamik (Alt 2291 + Alt 2330: lateral
/// flodmeandring, korvsjöar/träsklivscykel, lokala vallgenombrott och lokal levé-relief med
/// bevarad regional medelhöjd). Lämnar `k.mark` (`[0.25; 4]`) och `karta.json` helt orörda.
pub fn arsbild_for_ar(
    k: &Kalla,
    tt: &Tidtabell,
    omr: &Omrade,
    ar: f64,
    fro: u64,
) -> Result<HcArsBild, String> {
    arsbild_inre(k, tt, omr, ar, fro, true)
}

fn arsbild_inre(
    k: &Kalla,
    tt: &Tidtabell,
    omr: &Omrade,
    ar: f64,
    fro: u64,
    med_fluvial100: bool,
) -> Result<HcArsBild, String> {
    if !ar.is_finite() || !(0.0..=ARSVY_MAX_AR).contains(&ar) {
        return Err(format!(
            "ogiltigt simuleringsår {ar}: måste ligga inom 0..={ARSVY_MAX_AR}"
        ));
    }
    let t_fore_kpg = (ARSVY_MAX_AR - ar).clamp(0.0, ARSVY_MAX_AR);
    let (kart, and_opt) = karta_for_ar_lutning(k, tt, omr, t_fore_kpg, fro, 2, 2, 2)?;
    let and = and_opt.ok_or_else(|| "standard 2 måste returnera FlodAndelar".to_string())?;
    let bu = rakna_basunderlag(&kart, Some(&and))?;

    let n = omr.b * omr.h;
    let period = kart.period.varden[0];
    let bt_ar = bytestider_ar(tt, fro);
    let nasta_byte_ar = bt_ar.iter().copied().find(|&b_ar| b_ar > ar);
    let epok_start_ar = bt_ar
        .iter()
        .copied()
        .rfind(|&b_ar| b_ar <= ar)
        .unwrap_or(0.0);

    let mut vatten = Vec::with_capacity(n);
    let mut landandel = Vec::with_capacity(n);
    let mut vaxt_grupp = Vec::with_capacity(n);
    let mut vaxt_potential_grupper = Vec::with_capacity(n);
    let mut vmax_rel = Vec::with_capacity(n);
    let mut vmax = Vec::with_capacity(n);

    for c in 0..n {
        let vt = kart.vattentyp.varden[c];
        let fa = and.fara_andel.varden[c];
        // I standard 2 ligger flodfåror i `fara_andel > 0` på Land-rutor; mappa dem till kod 1 (Flod)
        // så att `dinobiom` (`HcKartData`) och `hcsim` ser alla aktiva flodlopp direkt.
        let vkod: u8 = match vt {
            Vatten::Hav => 5,
            Vatten::Brackt => 4,
            Vatten::Sjo => 3,
            Vatten::Trask => 2,
            Vatten::Flodfara => 1,
            Vatten::Land => {
                if fa > 0.0 {
                    1
                } else {
                    0
                }
            }
        };
        vatten.push(vkod);

        let la = (1.0 - bu.vattenyta_andel.varden[c]).clamp(0.0, 1.0);
        landandel.push(la);

        let vt_arr = and.vaxt_tathet.varden[c];
        let mut pot_g = [0.0f32; VAXT_N];
        let mut bast_g = 0u8;
        let mut bast_v = -1.0f32;
        let mut tot = 0.0f32;
        for g in 0..VAXT_N {
            let val = vt_arr[g].max(0.0);
            pot_g[g] = val;
            tot += val;
            if val > bast_v {
                bast_v = val;
                bast_g = g as u8;
            }
        }
        vaxt_potential_grupper.push(pot_g);
        vaxt_grupp.push(bast_g);

        let rel = if vkod >= 3 {
            0.0
        } else {
            tot.clamp(0.0, 1.0)
        };
        vmax_rel.push(rel);
        // Normera så en fullt bevuxen Hell Creek-ruta (~0,65 sammanlagd täthet) når ~800 i `HcKartData`-skalan.
        let vm = if vkod >= 3 {
            0.0
        } else {
            (rel / 0.65).clamp(0.0, 1.0) * ARSVY_VMAX_SKALA
        };
        vmax.push(vm);
    }

    let mut kron_tathet = bu.kron_tathet.varden;
    let mut v = vmax.clone();
    let mut hojd_m = kart.hojd.varden;

    let (
        lokal_relief_delta_m,
        fluvial_andrade_rutor,
        fluvial_meander_rutor,
        fluvial_korvsjo_rutor,
        fluvial_splay_rutor,
        fluvial_notis,
    ) = if med_fluvial100 {
        let ut = tillampa_fluvial100(
            omr.b,
            omr.h,
            ar,
            epok_start_ar,
            fro,
            Some(&and),
            &mut vatten,
            &mut landandel,
            &mut kron_tathet,
            &mut vaxt_grupp,
            &mut vaxt_potential_grupper,
            &mut vmax_rel,
            &mut vmax,
            &mut v,
            &mut hojd_m,
            ARSVY_VMAX_SKALA,
        );
        (
            ut.lokal_relief_delta_m,
            ut.andrade_rutor,
            ut.meander_rutor,
            ut.korvsjo_rutor,
            ut.splay_rutor,
            FLUVIAL100_NOTIS.to_string(),
        )
    } else {
        (
            vec![0.0f32; n],
            0,
            0,
            0,
            0,
            "bas_arsvy_utan_fluvial100: endast storskaliga kanalbältes- och periodbyten (Alt 2291).".to_string(),
        )
    };

    let rubrik = if med_fluvial100 && ar > 0.0 {
        format!(
            "Hell Creek år {:.0} ({}, frö {}) — landskap, växtpotential & 100–1000-års floddynamik (0 hav i Montana)",
            ar,
            period_sv(period),
            fro
        )
    } else {
        format!(
            "Hell Creek år {:.0} ({}, frö {}) — landskap & växtpotential ur hckarta (ej fast växtlighet, 0 hav i Montana)",
            ar,
            period_sv(period),
            fro
        )
    };

    Ok(HcArsBild {
        rubrik,
        ar,
        t_fore_kpg,
        fro,
        period,
        b: omr.b,
        h: omr.h,
        nasta_byte_ar,
        bytestider_ar: bt_ar,
        vatten,
        landandel,
        kron_tathet,
        vaxt_grupp,
        vaxt_potential_grupper,
        vmax_rel,
        v,
        vmax,
        vaxt_ar_potential: true,
        vaxt_notis: VAXT_POTENTIAL_NOTIS.to_string(),
        hojd_m,
        lokal_relief_delta_m,
        fluvial_andrade_rutor,
        fluvial_meander_rutor,
        fluvial_korvsjo_rutor,
        fluvial_splay_rutor,
        fluvial_notis,
        kust_notis: KUST_NOTIS_MONTANA.to_string(),
    })
}

fn json_str(s: &str) -> String {
    let mut ut = String::with_capacity(s.len() + 2);
    ut.push('"');
    for ch in s.chars() {
        match ch {
            '"' => ut.push_str("\\\""),
            '\\' => ut.push_str("\\\\"),
            '\n' => ut.push_str("\\n"),
            '\r' => ut.push_str("\\r"),
            '\t' => ut.push_str("\\t"),
            c => ut.push(c),
        }
    }
    ut.push('"');
    ut
}

fn skriv_f32_lista(ut: &mut String, xs: &[f32], dec: usize) {
    use std::fmt::Write;
    ut.push('[');
    for (i, &x) in xs.iter().enumerate() {
        if i > 0 {
            ut.push(',');
        }
        let _ = write!(ut, "{x:.dec$}");
    }
    ut.push(']');
}

fn skriv_u8_lista(ut: &mut String, xs: &[u8]) {
    use std::fmt::Write;
    ut.push('[');
    for (i, &x) in xs.iter().enumerate() {
        if i > 0 {
            ut.push(',');
        }
        let _ = write!(ut, "{x}");
    }
    ut.push(']');
}

fn skriv_f64_lista(ut: &mut String, xs: &[f64]) {
    use std::fmt::Write;
    ut.push('[');
    for (i, &x) in xs.iter().enumerate() {
        if i > 0 {
            ut.push(',');
        }
        let _ = write!(ut, "{x:.0}");
    }
    ut.push(']');
}

/// Serialiserar en `HcArsBild` till en enda kompakt JSON-rad som `dinobiom::sim::hckartdata::HcKartData::tolka`
/// läser direkt (bakåtkompatibelt format, utan externa JSON-lådor).
pub fn arsbild_till_hckartdata_json(b: &HcArsBild) -> String {
    use std::fmt::Write;
    let n = b.b * b.h;
    let mut ut = String::with_capacity(n * 36 + 1024);
    let _ = write!(
        ut,
        "{{\"rubrik\":{},\"t\":0,\"ar\":{:.2},\"t_fore_kpg\":{:.2},\"fro\":{},\"period\":{},\"markerad\":false,\"b\":{},\"h\":{},\"nasta_byte_ar\":",
        json_str(&b.rubrik),
        b.ar,
        b.t_fore_kpg,
        b.fro,
        json_str(period_kod(b.period)),
        b.b,
        b.h,
    );
    match b.nasta_byte_ar {
        Some(ny) => {
            let _ = write!(ut, "{ny:.0}");
        }
        None => ut.push_str("null"),
    }
    ut.push_str(",\"bytestider_ar\":");
    skriv_f64_lista(&mut ut, &b.bytestider_ar);
    ut.push_str(",\"kust_notis\":");
    ut.push_str(&json_str(&b.kust_notis));
    let _ = write!(ut, ",\"vaxt_ar_potential\":{},\"vaxt_notis\":", b.vaxt_ar_potential);
    ut.push_str(&json_str(&b.vaxt_notis));
    ut.push_str(",\"v\":");
    skriv_f32_lista(&mut ut, &b.v, 2);
    ut.push_str(",\"vmax\":");
    skriv_f32_lista(&mut ut, &b.vmax, 2);
    ut.push_str(",\"vatten\":");
    skriv_u8_lista(&mut ut, &b.vatten);
    ut.push_str(",\"djur\":[],\"kron_tathet\":");
    skriv_f32_lista(&mut ut, &b.kron_tathet, 3);
    ut.push_str(",\"vaxt_grupp\":");
    skriv_u8_lista(&mut ut, &b.vaxt_grupp);
    ut.push_str(",\"landandel\":");
    skriv_f32_lista(&mut ut, &b.landandel, 3);
    ut.push_str(",\"hojd_m\":");
    skriv_f32_lista(&mut ut, &b.hojd_m, 1);
    ut.push_str(",\"lokal_relief_delta_m\":");
    skriv_f32_lista(&mut ut, &b.lokal_relief_delta_m, 2);
    let _ = write!(
        ut,
        ",\"fluvial_andrade_rutor\":{},\"fluvial_meander_rutor\":{},\"fluvial_korvsjo_rutor\":{},\"fluvial_splay_rutor\":{},\"fluvial_notis\":{}",
        b.fluvial_andrade_rutor,
        b.fluvial_meander_rutor,
        b.fluvial_korvsjo_rutor,
        b.fluvial_splay_rutor,
        json_str(&b.fluvial_notis),
    );
    ut.push('}');
    ut
}
