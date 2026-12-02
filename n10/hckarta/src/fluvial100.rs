//! Källbelagd 100–1 000-års geologisk och fluvial dynamik i Hell Creek (Håkans Alt 2328 och
//! byggbeslut Alt 2330; utredning `n10/docs/2026-11-26-utredning-fluvial-dynamik-1000ar.md`).
//!
//! Kopplas enbart in ovanpå bas-kartan inuti `arsvy::arsbild_for_ar` (och som frivilligt anrop
//! `tillampa_fluvial100`). Lämnar `karta_full`, `karta_for_ar`, `karta_for_ar_lutning`,
//! `karta.json`, `k.mark`, läge 1 och BRAIN:s pågående `hcsim`-körningar helt orörda.
//!
//! Fyra samverkande processer (0 externa lådor, `< 1 ms`, 100 % frö-deterministiska för varje `ar`):
//! 1. **Lateral flodmeandring:** ~1 % av fårbredden/år (Geyman 2025, Finotello 2024) → 1–3,2 km på
//!    1 000 år; utvalda meanderbågar skiftar sidledes `±1` ruta (`±2 km`) när ackumulerad flytt
//!    passerar halv ruta (`eget val`: period 900–2 400 år per aktiv båge).
//! 2. **Korvsjöar och träsks livscykel:** meanderavsnörningar längs de 6–8 aktiva fårorna (Geyman
//!    2025, Marren 2014) ger korvsjö (`vatten = 3`, `0–280` år, Lo 2022) → igenväxande träsk
//!    (`vatten = 2`, `280–950` år, Butler 1980, Toonen 2012, `FYLLNADSTID_AR = 1 000` år) → land.
//! 3. **Lokala vallgenombrott (`crevasse splays`):** sand-/våtmarkslober ut i grannrutan (Fowler
//!    2020, Yamamura 2024, Burns 2017 `0,3–1,5 km` & `0,6–2,6 m`, Valenza 2020, Nienhuis 2018) som
//!    ger tillfällig störning, lägre krontäcke och pionjärpotential för Växtlighets `vaxtdynamik.rs`.
//! 4. **Lokal flodvallspålagring (`levéer`) och korvsjösänkor i `hojd_m`:** lokal relief
//!    `-1,5 m` till `+2,5 m` på 100–1 000 år (Butler 1980 `1–3 m`, Yamamura 2024 `10²–10³` år,
//!    van Asselen 2017 `~1,0 m`), samtidigt som kartans **regionala medelhöjd** bevaras inom
//!    `±0,20 m` (Roberts 2026: `25,8 cm/kyr` balanserad av bassängsänkning — ingen påhittad
//!    tektonisk bergsbildning).

use crate::{FlodAndelar, VAXT_N};

/// Klartextnotis för 100–1 000-års fluvial dynamik i `HcArsBild` (Alt 2330).
pub const FLUVIAL100_NOTIS: &str =
    "100–1 000-års fluvial dynamik (Alt 2330): aktiv flodmeandring (~1 % bredd/år, Geyman 2025/Finotello 2024), korvsjöar som växer igen till träsk och skog (Lo 2022/Butler 1980), lokala vallgenombrott (Burns 2017/Fowler 2020/Yamamura 2024) och lokal levé-relief (-1,5 till +2,5 m) vid bevarad regional medelhöjd (+-0,20 m, ingen påhittad bergsbildning; 2 km-skalval märkta som eget val i fluvial_dynamik.tsv).";

/// Maximal tillåten avvikelse i regional medelhöjd (m) mot bas-DEM (hård spärr mot påhittad landhöjning).
pub const FLUVIAL_MAX_REGIONAL_MEDEL_AVVIKELSE_M: f32 = 0.20;

/// Maximal lokal levé-pålagring (m) utan splay (`eget val` inom Butler 1980 `1–3 m`, medel `2 m`).
pub const FLUVIAL_LEVE_TAK_M: f32 = 2.2;

/// Maximal lokal sammanlagd pålagring (m) inkl. vallgenombrott (`eget val` inom Burns 2017 `0,6–2,6 m`).
pub const FLUVIAL_MAX_LOKAL_HOJNING_M: f32 = 2.5;

/// Maximal lokal korvsjösänka (m) (negativt värde; `eget val`).
pub const FLUVIAL_MAX_LOKAL_SANKA_M: f32 = -1.6;

/// En rad ur den låsta källtabellen `fluvial_dynamik.tsv` (13 kolumner).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FluvialKallaRad {
    pub process: String,
    pub del: String,
    pub matt: String,
    pub varde: String,
    pub enhet: String,
    pub kalla: String,
    pub doi: String,
    pub citat: String,
    pub last: String,
    pub plats_tid: String,
    pub ursprung: String,
    pub markning: String,
    pub forbehall: String,
}

const RUBRIK: &str =
    "process\tdel\tmatt\tvarde\tenhet\tkalla\tdoi\tcitat\tlast\tplats_tid\tursprung\tmarkning\tforbehall";

/// Läser och kontrollerar den låsta källtabellen `fluvial_dynamik.tsv` med hårda spärrar (Alt 2330).
pub fn las_fluvial_dynamik_tsv(text: &str) -> Result<Vec<FluvialKallaRad>, String> {
    let mut rader = Vec::new();
    let mut sett_rubrik = false;

    for (rad_nr, ra) in text.lines().enumerate() {
        let rad = ra.trim_end_matches('\r');
        if rad.trim().is_empty() || rad.starts_with('#') {
            continue;
        }
        if !sett_rubrik {
            if rad != RUBRIK {
                return Err(format!(
                    "fluvial_dynamik.tsv rad {}: oväntad rubrik {:?}",
                    rad_nr + 1,
                    rad
                ));
            }
            sett_rubrik = true;
            continue;
        }

        let f: Vec<&str> = rad.split('\t').collect();
        if f.len() != 13 {
            return Err(format!(
                "fluvial_dynamik.tsv rad {}: väntade 13 kolumner, fick {}",
                rad_nr + 1,
                f.len()
            ));
        }

        let (
            process,
            del,
            matt,
            varde,
            enhet,
            kalla,
            doi,
            citat,
            last,
            plats_tid,
            ursprung,
            markning,
            forbehall,
        ) = (
            f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], f[12],
        );

        if !matches!(last, "fulltext" | "sammandrag" | "modellval" | "ej_last") {
            return Err(format!(
                "fluvial_dynamik.tsv rad {}: ogiltigt värde för last: {last:?}",
                rad_nr + 1
            ));
        }
        if !matches!(
            ursprung,
            "hell_creek" | "grannformation" | "aldre" | "globalt" | "nutid"
        ) {
            return Err(format!(
                "fluvial_dynamik.tsv rad {}: ogiltigt ursprung: {ursprung:?}",
                rad_nr + 1
            ));
        }
        if !matches!(markning, "Hell Creek" | "lanat" | "eget val" | "ingen_kalla") {
            return Err(format!(
                "fluvial_dynamik.tsv rad {}: ogiltig märkning: {markning:?}",
                rad_nr + 1
            ));
        }
        if (last == "ej_last" || markning == "ingen_kalla") && varde != "-" {
            return Err(format!(
                "fluvial_dynamik.tsv rad {}: oläst eller källös rad får inte ha numeriskt värde ({varde:?})",
                rad_nr + 1
            ));
        }
        if last == "modellval" && markning != "eget val" {
            return Err(format!(
                "fluvial_dynamik.tsv rad {}: modellval måste märkas 'eget val', fick {markning:?}",
                rad_nr + 1
            ));
        }
        if matches!(ursprung, "globalt" | "nutid" | "grannformation" | "aldre")
            && markning == "Hell Creek"
        {
            return Err(format!(
                "fluvial_dynamik.tsv rad {}: icke-Hell Creek-källa ({ursprung}) får inte märkas 'Hell Creek'",
                rad_nr + 1
            ));
        }
        if matches!(last, "fulltext" | "sammandrag") && citat.trim().len() < 15 {
            return Err(format!(
                "fluvial_dynamik.tsv rad {}: läst källa saknar ordagrant citat",
                rad_nr + 1
            ));
        }

        rader.push(FluvialKallaRad {
            process: process.to_string(),
            del: del.to_string(),
            matt: matt.to_string(),
            varde: varde.to_string(),
            enhet: enhet.to_string(),
            kalla: kalla.to_string(),
            doi: doi.to_string(),
            citat: citat.to_string(),
            last: last.to_string(),
            plats_tid: plats_tid.to_string(),
            ursprung: ursprung.to_string(),
            markning: markning.to_string(),
            forbehall: forbehall.to_string(),
        });
    }

    if !sett_rubrik {
        return Err("fluvial_dynamik.tsv saknar rubrikrad".to_string());
    }
    if rader.is_empty() {
        return Err("fluvial_dynamik.tsv saknar datarader".to_string());
    }
    Ok(rader)
}

/// Sammanfattning av 100–1 000-års fluviala förändringar i en årsbild jämfört med bas-kartan.
#[derive(Clone, Debug, PartialEq)]
pub struct FluvialUtfall {
    /// Antal rutor vars vattenklass (land/flod/träsk/sjö) ändrats mot bas-kartan vid detta år.
    pub andrade_rutor: usize,
    /// Antal rutor som fått ny sidoförskjuten flodfåra (lateral meandring).
    pub meander_rutor: usize,
    /// Antal aktiva korvsjörutor (öppen korvsjö eller igenväxande korvsjöträsk).
    pub korvsjo_rutor: usize,
    /// Antal aktiva lokala vallgenombrott (`crevasse splays`).
    pub splay_rutor: usize,
    /// Lokal höjdändring i meter mot bas-DEM per ruta (3 072 tal; medelvärde inom `±0,20 m`).
    pub lokal_relief_delta_m: Vec<f32>,
}

/// Deterministisk 64-bitars splitmix-hash för frö + koordinat + epok.
#[inline]
fn hash64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministiskt enhetstal i `[0.0, 1.0)`.
#[inline]
fn rand_u01(fro: u64, epok: u64, id: u64, salt: u64) -> f64 {
    let h = hash64(
        fro.wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ epok.wrapping_mul(0x2545_F491_4F6C_DD1D)
            ^ id.wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ salt,
    );
    ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Hittar en tvärgående grannruta (N/S/Ö/V) intill flodruta `(i, j)` som är Land eller Träsk (aldrig sjö/hav/flod).
fn valj_sidoruta(
    i: usize,
    j: usize,
    b: usize,
    h: usize,
    bas_vatten: &[u8],
    bas_hojd: &[f32],
    fro: u64,
    epok: u64,
    salt: u64,
) -> Option<usize> {
    let mut kand = [0usize; 4];
    let mut n = 0usize;
    let steg: [(isize, isize); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];
    for (di, dj) in steg {
        let ni = i as isize + di;
        let nj = j as isize + dj;
        if ni >= 0 && ni < b as isize && nj >= 0 && nj < h as isize {
            let nc = nj as usize * b + ni as usize;
            if (bas_vatten[nc] == 0 || bas_vatten[nc] == 2) && bas_hojd[nc] >= 0.0 {
                kand[n] = nc;
                n += 1;
            }
        }
    }
    if n == 0 {
        return None;
    }
    let idx = (rand_u01(fro, epok, (j * b + i) as u64, salt) * n as f64) as usize;
    Some(kand[idx.min(n - 1)])
}

/// Beräknar och applicerar källbelagd 100–1 000-års fluvial dynamik på fälten i en `HcArsBild`.
///
/// Vid `ar <= 0.0` (utgångsläget) returneras exakt `0` ändrade rutor och nollställt
/// `lokal_relief_delta_m` så år 0 alltid är ren referensbas.
///
/// Parametrar:
/// - `b`, `h`: rutnätets dimensioner (`64 × 48`)
/// - `ar`: simuleringsår i `[0.0, 979_000.0]`
/// - `epok_start_ar`: året för senaste stora lopp-/periodbytet (`<= ar`; `0.0` före första bytet)
/// - `fro`: kartans slumpfrö (t.ex. `261`)
/// - `and`: bas-kartans `FlodAndelar` (`Some` i standard 2, `None` i flodversion 1 / live-bälte med
///   källbelagda reservvärden `fara_andel = 0,15`, `vall_hojd_m = 2,0 m` enligt Butler 1980)
/// - muterbara skivor ur `HcArsBild`: `vatten`, `landandel`, `kron_tathet`, `vaxt_grupp`,
///   `vaxt_potential_grupper`, `vmax_rel`, `vmax`, `v`, `hojd_m`.
#[allow(clippy::too_many_arguments)]
pub fn tillampa_fluvial100(
    b: usize,
    h: usize,
    ar: f64,
    epok_start_ar: f64,
    fro: u64,
    and: Option<&FlodAndelar>,
    vatten: &mut [u8],
    landandel: &mut [f32],
    kron_tathet: &mut [f32],
    vaxt_grupp: &mut [u8],
    vaxt_potential_grupper: &mut [[f32; VAXT_N]],
    vmax_rel: &mut [f32],
    vmax: &mut [f32],
    v: &mut [f32],
    hojd_m: &mut [f32],
    vmax_skala: f32,
) -> FluvialUtfall {
    let n = b * h;
    let mut delta_m = vec![0.0f32; n];
    if ar <= 0.0 || n == 0 {
        return FluvialUtfall {
            andrade_rutor: 0,
            meander_rutor: 0,
            korvsjo_rutor: 0,
            splay_rutor: 0,
            lokal_relief_delta_m: delta_m,
        };
    }

    let bas_vatten = vatten.to_vec();
    let bas_hojd = hojd_m.to_vec();
    let epok = epok_start_ar.round().max(0.0) as u64;
    let dt_epok = (ar - epok_start_ar).max(0.0);
    // Tiden som driver mjuka 100–1 000-årscykler inom epoken; om ar precis passerat ett stort
    // loppbyte (dt_epok == 0) används ändå `ar` för mjuk levé/meanderfas utan nollhopp.
    let dt_aktiv = if dt_epok > 0.0 { dt_epok } else { ar };

    let mut meander_rutor = 0usize;
    let mut korvsjo_rutor = 0usize;
    let mut splay_rutor = 0usize;

    // 1. Samla alla aktiva flodfårerutor ur bas-kartan.
    let mut flodrutor = Vec::new();
    for c in 0..n {
        if bas_vatten[c] == 1 {
            flodrutor.push(c);
        }
    }

    // Spåra vilka rutor som redan fått en fluvial händelse så vi undviker konflikter.
    let mut tagna = vec![false; n];

    // 2. Lokal levé-pålagring längs alla aktiva flodfåror (Butler 1980 1–3 m, Yamamura 2024 10^2–10^3 år).
    // Mjuk mättnadskurva: vid 100 år ca +0,30 m, vid 500 år ca +1,18 m, vid 1 000 år ca +1,73 m, tak +2,20 m.
    let leve_tid_f = (1.0 - (-dt_aktiv / 650.0).exp()) as f32;
    for &c in &flodrutor {
        let lokal_faktor = 0.72 + 0.28 * rand_u01(fro, epok, c as u64, 0x1101) as f32;
        let vall_h = and.map(|a| a.vall_hojd_m.varden[c]).unwrap_or(2.0);
        let vall_styrka = if vall_h > 0.0 {
            (vall_h / 2.0).clamp(0.7, 1.15)
        } else {
            0.85
        };
        let dh = (FLUVIAL_LEVE_TAK_M * leve_tid_f * lokal_faktor * vall_styrka)
            .clamp(0.0, FLUVIAL_LEVE_TAK_M);
        delta_m[c] += dh;

        // Mjuk levé-sluttning (35 %) in på omedelbar land-/träskgranne (Butler: vall upp till 600 m bred).
        let i = c % b;
        let j = c / b;
        for (di, dj) in [(0isize, -1isize), (0, 1), (-1, 0), (1, 0)] {
            let ni = i as isize + di;
            let nj = j as isize + dj;
            if ni >= 0 && ni < b as isize && nj >= 0 && nj < h as isize {
                let nc = nj as usize * b + ni as usize;
                if (bas_vatten[nc] == 0 || bas_vatten[nc] == 2) && bas_hojd[nc] >= 0.0 {
                    delta_m[nc] = delta_m[nc].max(dh * 0.35);
                }
            }
        }
    }

    // 3. Lateral flodmeandring och avsnörda korvsjöar/träsklivscykel (Geyman 2025, Finotello 2024,
    //    Marren 2014, Lo 2022, Butler 1980, Toonen 2012).
    // Var 5:e aktiv flodruta representerar en framträdande meanderbåge (båglängd ~1–3 km).
    for (ord, &c) in flodrutor.iter().enumerate() {
        let r_val = rand_u01(fro, epok, c as u64, 0x2202);
        if r_val > 0.22 {
            continue;
        }
        let i = c % b;
        let j = c / b;
        let Some(nb) = valj_sidoruta(i, j, b, h, &bas_vatten, &bas_hojd, fro, epok, 0x2203) else {
            continue;
        };
        if tagna[nb] || tagna[c] {
            continue;
        }

        // Bågens meanderperiod i [900, 2 400] år (eget skalval inom 1 %/år -> 1,0–3,2 m/år).
        let t_meander = 900.0 + 1500.0 * rand_u01(fro, epok, c as u64, 0x2204);
        // Avsnörningsperiod i [1 400, 3 600] år per båge (inom Geyman 2025 tau_cut = 3,2 ± 1,8 kyr).
        let t_cut = 1400.0 + 2200.0 * rand_u01(fro, epok, c as u64, 0x2205);
        // Jämnt spridd initial fas så enskilda bågar befinner sig i olika stadier redan vid 100–1 000 år,
        // samtidigt som allt är 0 vid ar == 0.
        let fas0 = rand_u01(fro, epok, (c as u64).wrapping_add(ord as u64), 0x2206);

        // (a) Kolla om bågen nyligen snörts av -> korvsjö (0–280 år) eller igenväxande träsk (280–950 år).
        let cut_tid = dt_aktiv + fas0 * t_cut;
        let cut_cykel = (cut_tid / t_cut).floor();
        let sed_cut = cut_tid - cut_cykel * t_cut;
        // Kräv att minst en avsnörning hunnit inträffa EFTER ar = 0 (dvs. dt_aktiv >= sed_cut).
        if cut_cykel >= 1.0 && sed_cut <= dt_aktiv && sed_cut < 950.0 {
            tagna[nb] = true;
            if sed_cut < 280.0 {
                // Öppen korvsjö (Lo 2022: "as little as a few centuries").
                vatten[nb] = 3;
                landandel[nb] = 0.0;
                kron_tathet[nb] = 0.0;
                vaxt_grupp[nb] = 5; // vattenväxt
                vaxt_potential_grupper[nb] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.18];
                vmax_rel[nb] = 0.0;
                vmax[nb] = 0.0;
                v[nb] = 0.0;
                // Färsk korvsjösänka -1,5 m som gradvis slammar igen till -0,9 m.
                let sanka = -1.5 + 0.6 * (sed_cut / 280.0) as f32;
                delta_m[nb] = sanka.max(FLUVIAL_MAX_LOKAL_SANKA_M);
                korvsjo_rutor += 1;
            } else {
                // Igenväxande korvsjöträsk (280–950 år; Butler 1980: sand -> silt -> lera -> torv).
                let f = ((sed_cut - 280.0) / 670.0).clamp(0.0, 1.0) as f32;
                vatten[nb] = 2;
                landandel[nb] = 0.22 + 0.35 * f;
                kron_tathet[nb] = 0.18 + 0.22 * f;
                let pot = [
                    0.10 + 0.14 * f, // lövträd
                    0.08 + 0.08 * f, // barrträd (Taxodium-träsk)
                    0.07,            // ört
                    0.12,            // ormbunke
                    0.02,            // kottepalm/ginkgo
                    0.16 * (1.0 - 0.6 * f),
                ];
                vaxt_potential_grupper[nb] = pot;
                let (bg, rel) = summera_vaxt(&pot, false);
                vaxt_grupp[nb] = bg;
                vmax_rel[nb] = rel;
                let vm = (rel / 0.65).clamp(0.0, 1.0) * vmax_skala;
                vmax[nb] = vm;
                v[nb] = vm;
                delta_m[nb] = -0.9 * (1.0 - f);
                korvsjo_rutor += 1;
            }
            continue;
        }

        // (b) Annars kolla lateral flodmeandring: bågen har vandrat över i grannrutan `nb`.
        let fas_m = (dt_aktiv / t_meander + fas0 * 0.65).fract();
        // Aktiv sidoförskjutning när bågen når yttre halvan av meanderbältet och dt_aktiv räcker för flytt.
        let min_tid_for_skift = 80.0 + 420.0 * rand_u01(fro, epok, c as u64, 0x2207);
        if dt_aktiv >= min_tid_for_skift && (0.35..0.78).contains(&fas_m) {
            tagna[nb] = true;
            tagna[c] = true;
            // Fåran flyttar in i `nb`: `nb` blir aktiv flodfåra med delrute-landandel och färsk punktbank.
            let fa = and
                .map(|a| a.fara_andel.varden[c])
                .unwrap_or(0.15)
                .clamp(0.06, 0.35);
            vatten[nb] = 1;
            landandel[nb] = (1.0 - fa).clamp(0.55, 0.94);
            kron_tathet[nb] = (kron_tathet[nb] * 0.72).clamp(0.08, 0.65);
            let pot_nb = [
                0.22, // lövträd
                0.06, // barrträd
                0.16, // ört (öppen flodbank)
                0.11, // ormbunke
                0.03, // kottepalm/ginkgo
                0.04, // vattenväxt
            ];
            vaxt_potential_grupper[nb] = pot_nb;
            let (bg, rel) = summera_vaxt(&pot_nb, false);
            vaxt_grupp[nb] = bg;
            vmax_rel[nb] = rel;
            let vm = (rel / 0.65).clamp(0.0, 1.0) * vmax_skala;
            vmax[nb] = vm;
            v[nb] = vm;
            // Ny aktiv fåra har något lägre levé än gammal fåra tills ny vall byggts upp.
            delta_m[nb] = (0.45 * FLUVIAL_LEVE_TAK_M * leve_tid_f).clamp(0.0, FLUVIAL_LEVE_TAK_M);

            // Lämnade rutan `c` blir ung punktbank / fuktig övergiven fåra (träsk vid låg ålder, annars land).
            let i_fas = (fas_m - 0.35) / 0.43;
            if i_fas < 0.45 {
                vatten[c] = 2; // nyligen lämnad fuktig sänka
                landandel[c] = 0.45;
                delta_m[c] = (delta_m[c] - 0.65).max(-0.8);
            } else {
                vatten[c] = 0; // torr punktbank på väg mot återbeskogning
                landandel[c] = 1.0;
            }
            meander_rutor += 1;
        }
    }

    // 4. Lokala vallgenombrott (`crevasse splays`; Fowler 2020, Yamamura 2024, Burns 2017, Valenza 2020, Nienhuis 2018).
    for &c in &flodrutor {
        if tagna[c] || vatten[c] != 1 {
            continue;
        }
        let r_sp = rand_u01(fro, epok, c as u64, 0x3301);
        if r_sp > 0.16 {
            continue;
        }
        let i = c % b;
        let j = c / b;
        let Some(nb) = valj_sidoruta(i, j, b, h, &bas_vatten, &bas_hojd, fro, epok, 0x3302) else {
            continue;
        };
        if tagna[nb] || vatten[nb] == 1 || vatten[nb] == 3 {
            continue;
        }

        // Återkomsttid 400–1 200 år per sträcka; synlig splay-fas 120 år (0–40 aktivt våt, 40–120 läkande sandlob).
        let t_splay = 400.0 + 800.0 * rand_u01(fro, epok, c as u64, 0x3303);
        let fas_s0 = rand_u01(fro, epok, c as u64, 0x3304);
        let sp_tid = dt_aktiv + fas_s0 * t_splay;
        let sp_cykel = (sp_tid / t_splay).floor();
        let sed_sp = sp_tid - sp_cykel * t_splay;
        if sp_cykel >= 1.0 && sed_sp <= dt_aktiv && sed_sp < 120.0 {
            tagna[nb] = true;
            // Burns 2017: tjocklek 0,6–2,6 m (medel 1,7 m). På 2 km-rutan ger en 0,5–1,5 km lob ett mätbart lokalt lyft.
            let splay_m = 0.8 + 1.1 * rand_u01(fro, epok, c as u64, 0x3305) as f32;
            delta_m[nb] = (delta_m[nb] + splay_m).min(FLUVIAL_MAX_LOKAL_HOJNING_M);

            if sed_sp < 40.0 {
                // Aktivt vått vallgenombrott: våt sandlob + nedtryckt krontäcke + pionjärpotential (ört/ormbunke).
                vatten[nb] = 2;
                landandel[nb] = 0.58;
                kron_tathet[nb] = (kron_tathet[nb] * 0.45).clamp(0.05, 0.30);
                let pot_sp = [0.12, 0.04, 0.24, 0.16, 0.02, 0.06];
                vaxt_potential_grupper[nb] = pot_sp;
                let (bg, rel) = summera_vaxt(&pot_sp, false);
                vaxt_grupp[nb] = bg;
                vmax_rel[nb] = rel;
                let vm = (rel / 0.65).clamp(0.0, 1.0) * vmax_skala;
                vmax[nb] = vm;
                v[nb] = vm;
            } else {
                // Läkande sandig splay-lob (40–120 år): dränerad mark med ökande krontäcke och pionjär-/lövpotential.
                let f = ((sed_sp - 40.0) / 80.0).clamp(0.0, 1.0) as f32;
                vatten[nb] = 0;
                landandel[nb] = 1.0;
                kron_tathet[nb] = (0.28 + 0.22 * f).clamp(0.0, 1.0);
                let pot_sp = [0.20 + 0.15 * f, 0.05, 0.18 * (1.0 - 0.4 * f), 0.12, 0.03, 0.0];
                vaxt_potential_grupper[nb] = pot_sp;
                let (bg, rel) = summera_vaxt(&pot_sp, false);
                vaxt_grupp[nb] = bg;
                vmax_rel[nb] = rel;
                let vm = (rel / 0.65).clamp(0.0, 1.0) * vmax_skala;
                vmax[nb] = vm;
                v[nb] = vm;
            }
            splay_rutor += 1;
        }
    }

    // 5. Regional medelhöjdsbalans (Roberts 2026: 25,8 cm/kyr balanserad mot bäckensänkning).
    // Fördela ut eventuell nettolyft som en liten jämnt fördelad bäckensänkning över distal landslätt
    // så kartans regionala medelhöjd förblir oförändrad inom ±0,20 m (ingen påhittad bergsbildning).
    let summa_delta: f64 = delta_m.iter().map(|&d| d as f64).sum();
    let distala: Vec<usize> = (0..n)
        .filter(|&c| {
            bas_vatten[c] == 0 && vatten[c] == 0 && delta_m[c].abs() < 1e-4 && bas_hojd[c] > 2.0
        })
        .collect();
    if !distala.is_empty() && summa_delta.abs() > 1e-6 {
        let komp = (-summa_delta / distala.len() as f64) as f32;
        let komp_klamp = komp.clamp(-0.6, 0.6);
        for c in distala {
            delta_m[c] += komp_klamp;
        }
    }

    // Applicera lokala höjdändringen på `hojd_m` med säkerhetsklämning mot < 0 m.
    for c in 0..n {
        if bas_hojd[c] >= 0.0 {
            let ny_h = (bas_hojd[c] + delta_m[c]).max(0.0);
            delta_m[c] = ny_h - bas_hojd[c];
            hojd_m[c] = ny_h;
        } else {
            delta_m[c] = 0.0;
        }
    }

    let andrade_rutor = (0..n).filter(|&c| vatten[c] != bas_vatten[c]).count();

    FluvialUtfall {
        andrade_rutor,
        meander_rutor,
        korvsjo_rutor,
        splay_rutor,
        lokal_relief_delta_m: delta_m,
    }
}

fn summera_vaxt(pot: &[f32; VAXT_N], ar_sjo: bool) -> (u8, f32) {
    let mut bast_g = 0u8;
    let mut bast_v = -1.0f32;
    let mut tot = 0.0f32;
    for (g, &val_raw) in pot.iter().enumerate() {
        let val = val_raw.max(0.0);
        tot += val;
        if val > bast_v {
            bast_v = val;
            bast_g = g as u8;
        }
    }
    let rel = if ar_sjo { 0.0 } else { tot.clamp(0.0, 1.0) };
    (bast_g, rel)
}
