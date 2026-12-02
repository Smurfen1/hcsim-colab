//! Kartbilden (Alt 1595, Håkan 2026-11-22: "Det måste gå att se vars på kartan djuren trängs"): simuleringen skriver
//! medan den kör en ögonblicksbild av kartan (växter, tak, vatten) och djurens rutor till en fil, som `kartvy` ritar.
//! Läser bara: världen, djuren och slumpföljderna ändras inte (prov: samma djur_summa med och utan bilder).

use std::path::Path;

use hckarta::{Kalla, Tidtabell, Vatten};

use crate::formaga::utforsk_armar;
use crate::sim::Sim;
use crate::skedeb2::SimB2;
#[cfg(test)]
use crate::skedeb2_djup::kor_ar0_v1_med_cb;
use crate::skedeb2_djup::{
    kor_ar0_v1_med_param_och_handelser_cb, las_ar0_bank, standard_ar0_bank_vag, Ar0BildDjur, Ar0ProvUtfall2644,
    Dodsfall2670, JaktHandelse2670, TILLSTAND_NAMN_2670,
};
use crate::tal::{DYGN, MARKT_EFTER_AR, MARKT_INKOR_AR, STEG_PER_AR};

/// Verkliga sekunder per simuleringssteg vid exakt dygnstempo (1 dygn i världen = 1 dygn i verkligheten):
/// `365,25 * 86 400 / 150 = 210 384,0` s (`2,435` dygn = `58 h 26 min 24 s`).
pub const REALTID_DYGN_STEG_SEK: f64 = DYGN * 86_400.0 / STEG_PER_AR as f64;

/// Validerar valfri realtidstakt (`sek` per simuleringssteg).
pub fn validera_steg_sek(steg_sek: Option<f64>) -> Result<Option<f64>, String> {
    match steg_sek {
        None => Ok(None),
        Some(s) if s.is_finite() && s >= 0.0 => Ok(Some(s)),
        Some(s) => Err(format!("ogiltig --steg-sek {s}: måste vara ändligt tal >= 0")),
    }
}

/// Väntar driftfritt till `start + steg * steg_sek` i skivor om högst 1 sekund.
fn vanta_till_mal(start: std::time::Instant, mal_steg: i64, steg_sek: f64) {
    if steg_sek <= 0.0 || mal_steg <= 0 {
        return;
    }
    let mal = std::time::Duration::from_secs_f64((mal_steg as f64) * steg_sek);
    loop {
        let gatt = start.elapsed();
        if gatt >= mal {
            break;
        }
        let kvar = mal - gatt;
        std::thread::sleep(kvar.min(std::time::Duration::from_secs(1)));
    }
}
use crate::sim::KantLage;
use crate::utforsk::{bygg_sim_balte, B_FULL, H_FULL};

/// Bältets bredd runt fönstret i visningskörningen (Håkans Alt 1725; agenternas Alt 1718, 1719; strykprovet: 8 rutor med sammanfogade
/// sidor gav jämn fördelning i fönstret och i bältet). Eget val.
pub const BALTE_K: usize = 8;

/// Rättningarna mot utdöendet i visningskörningen (Håkans Alt 1825, 2026-11-23; agenternas omröstning Alt 1797, 1799, 1800, 1802, alla fyra
/// röstare eniga; protokollet `n10/docs/2026-11-23-omrostning-utdod.md`). Mätt på fröna 261–280 i 100 år: 0 av 20 världar dör ut, mot 20 av 20
/// år 21 utan rättningarna (`work/hcsim/utdod/e120-20fron.tsv`, `torus-k8-20fron.tsv`).
/// Könsmognad vid 3 år = 450 steg för båda könen: lånat från *Maiasaura* (Woodward m.fl. 2015, Paleobiology 41:503–527).
pub const UTDOD_MOGEN_STEG: i64 = 450;
/// Energitalen gånger 150/960, så att taket är 150 steg för båda könen: lånat från däggdjur (Lindstedt och Boyce 1985); `E_DELA` och
/// `E_START` behåller låsets kvoter (37,5 och 18,75).
pub const UTDOD_E_SKALA: f64 = 150.0 / 960.0;
/// Honan föder bara vid minst 80 % av taket (120 av 150). Eget val; ingen källa ger talet.
pub const UTDOD_FODSEL_TROSKEL: f64 = 120.0;

/// Slår på rättningarna i en nybyggd värld (år 0) och skalar startdjurens energi med samma tal. Växlarna sparas inte i ett sparat läge,
/// så funktionen anropas vid varje start. Intaget följer rutans fyllnad (högst 3,2 per steg som i låset v3.0); en födsel per hona och år
/// (steg 45, eget val).
pub fn satt_rattningar_utdod(sim: &mut Sim) {
    sim.intag_per_fyllnad = true;
    sim.hona_vuxen = true;
    sim.fodsel_arlig = true;
    sim.mogen_steg = Some(UTDOD_MOGEN_STEG);
    sim.e_skala = UTDOD_E_SKALA;
    sim.fodsel_troskel = Some(UTDOD_FODSEL_TROSKEL);
    for d in sim.djur.iter_mut() {
        d.e *= UTDOD_E_SKALA;
    }
}

/// Fönstret som visas: (k, b, h). Utan bälte hela kartan.
fn fonster(sim: &Sim) -> (usize, usize, usize) {
    let k = sim.fonster_k;
    (k, sim.b - 2 * k, sim.h - 2 * k)
}

/// Rutornas index i fönstret, rad för rad.
fn fonster_celler(sim: &Sim) -> Vec<usize> {
    let (k, b, h) = fonster(sim);
    let mut ut = Vec::with_capacity(b * h);
    for j in 0..h {
        for i in 0..b {
            ut.push((j + k) * sim.b + (i + k));
        }
    }
    ut
}

/// Årstid ur årets fas (0,0 = vintersolståndet, 0,5 = sommarsolståndet).
pub fn arstid_av_fas(fas: f64) -> &'static str {
    let f = fas.rem_euclid(1.0);
    if !(0.125..0.875).contains(&f) {
        "vinter"
    } else if f < 0.375 {
        "var"
    } else if f < 0.625 {
        "sommar"
    } else {
        "host"
    }
}

/// Dag på året (1..=365) ur årets fas.
pub fn dag_pa_aret_av_fas(fas: f64) -> i32 {
    let f = fas.rem_euclid(1.0);
    ((f * 365.0).floor() as i32 + 1).clamp(1, 365)
}

/// Levande djur i fönstret med fönstrets koordinater och bakåtkompatibla visningsfält.
struct FonsterDjur {
    i: usize,
    j: usize,
    markt: bool,
    art_id: usize,
    alder_ar: f64,
    hona: bool,
    energi: f64,
}

fn fonster_djur_full(sim: &Sim) -> Vec<FonsterDjur> {
    let (k, b, h) = fonster(sim);
    let steg_ar = STEG_PER_AR as f64;
    sim.djur
        .iter()
        .filter(|d| d.lev && d.i >= k && d.j >= k && d.i < k + b && d.j < k + h)
        .map(|d| FonsterDjur {
            i: d.i - k,
            j: d.j - k,
            markt: d.markt,
            art_id: 0, // Nuvarande hcsim simulerar enbart Edmontosaurus.
            alder_ar: d.age as f64 / steg_ar,
            hona: d.hona,
            energi: d.e,
        })
        .collect()
}

/// Levande djur i fönstret med fönstrets koordinater.
fn fonster_djur(sim: &Sim) -> Vec<(usize, usize, bool)> {
    fonster_djur_full(sim)
        .into_iter()
        .map(|d| (d.i, d.j, d.markt))
        .collect()
}

/// Ögonblicksbilden som JSON (en rad).
/// Bakåtkompatibel: `djur` behåller `[kolumn, rad, märkt (0/1)]`, medan extra fält
/// (`artnamn`, `djur_art`, `djur_alder_ar`, `djur_hona`, `djur_energi`, `arstid`, `ar_fas`,
/// `dag_pa_aret`, `temp_c`, `vat_sasong`, `landandel`) ligger parallellt på toppnivån.
pub fn bild_json(sim: &Sim, rubrik: &str) -> String {
    let celler = fonster_celler(sim);
    let (_, fb, fh) = fonster(sim);
    let v: Vec<String> = celler.iter().map(|&c| format!("{:.3}", sim.v[c])).collect();
    let tak: Vec<String> = celler.iter().map(|&c| format!("{:.3}", sim.vmax[c])).collect();
    let landandel: Vec<String> = celler.iter().map(|&c| format!("{:.3}", sim.landandel[c])).collect();
    let vatten: Vec<String> = celler.iter().map(|&c| (sim.vatten[c] as u8).to_string()).collect();
    let djur_lista = fonster_djur_full(sim);
    let djur: Vec<String> = djur_lista
        .iter()
        .map(|d| format!("[{},{},{}]", d.i, d.j, if d.markt { 1 } else { 0 }))
        .collect();
    let djur_art: Vec<String> = djur_lista.iter().map(|d| d.art_id.to_string()).collect();
    let djur_alder_ar: Vec<String> = djur_lista.iter().map(|d| format!("{:.2}", d.alder_ar)).collect();
    let djur_hona: Vec<String> = djur_lista.iter().map(|d| if d.hona { "1" } else { "0" }.to_string()).collect();
    let djur_energi: Vec<String> = djur_lista.iter().map(|d| format!("{:.1}", d.energi)).collect();
    let ar_fas = sim.klimat.fas(sim.t).rem_euclid(1.0);
    let arstid = arstid_av_fas(ar_fas);
    let dag_pa_aret = dag_pa_aret_av_fas(ar_fas);
    let temp_c = sim.klimat.temp(ar_fas);
    let vat_sasong = sim.klimat.vat(ar_fas);
    let extra_vaxt = if sim.kron_tathet.len() == sim.v.len() && sim.vaxt_grupper.len() == sim.v.len() {
        let kt: Vec<String> = celler.iter().map(|&c| format!("{:.3}", sim.kron_tathet[c])).collect();
        let vg: Vec<String> = celler
            .iter()
            .map(|&c| {
                let g = sim.vaxt_grupper[c];
                format!(
                    "[{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}]",
                    g[0], g[1], g[2], g[3], g[4], g[5]
                )
            })
            .collect();
        format!(
            ",\"kron_tathet\":[{}],\"vaxt_grupper_namn\":[\"lovtrad\",\"barrtrad\",\"ort\",\"ormbunke\",\"kottepalm_ginkgo\",\"vattenvaxt\"],\"vaxt_grupper\":[{}]",
            kt.join(","),
            vg.join(",")
        )
    } else {
        String::new()
    };
    format!(
        "{{\"rubrik\":{},\"t\":{},\"ar\":{:.2},\"arstid\":\"{}\",\"ar_fas\":{:.4},\"dag_pa_aret\":{},\"temp_c\":{:.1},\"vat_sasong\":{},\"markerad\":{},\"b\":{},\"h\":{},\"artnamn\":[\"Edmontosaurus\"],\"v\":[{}],\"vmax\":[{}],\"landandel\":[{}],\"vatten\":[{}],\"djur\":[{}],\"djur_art\":[{}],\"djur_alder_ar\":[{}],\"djur_hona\":[{}],\"djur_energi\":[{}]{}}}",
        serde_json::to_string(rubrik).unwrap_or_else(|_| "\"\"".into()),
        sim.t,
        sim.t as f64 / STEG_PER_AR as f64,
        arstid,
        ar_fas,
        dag_pa_aret,
        temp_c,
        vat_sasong,
        sim.markering_skedd,
        fb,
        fh,
        v.join(","),
        tak.join(","),
        landandel.join(","),
        vatten.join(","),
        djur.join(","),
        djur_art.join(","),
        djur_alder_ar.join(","),
        djur_hona.join(","),
        djur_energi.join(","),
        extra_vaxt
    )
}

/// Skriver bilden så att läsaren aldrig ser en halv fil (först till .tmp, sedan byte av namn).
pub fn skriv_bild(sim: &Sim, rubrik: &str, ut: &Path) -> Result<(), String> {
    let tmp = ut.with_extension("tmp");
    std::fs::write(&tmp, bild_json(sim, rubrik)).map_err(|e| format!("skriv {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, ut).map_err(|e| format!("byt namn till {}: {e}", ut.display()))
}

/// Tidsskiftets fil bredvid kartbilden: `FIL.historik.jsonl`, en bild per rad med fältet `klocka` (sekunder sedan 1970).
pub fn historik_vag(ut: &Path) -> std::path::PathBuf {
    let mut s = ut.as_os_str().to_owned();
    s.push(".historik.jsonl");
    std::path::PathBuf::from(s)
}

/// En rad till tidsskiftet: bilden med klockslaget först.
pub fn historik_rad(sim: &Sim, rubrik: &str, klocka: u64) -> String {
    let j = bild_json(sim, rubrik);
    format!("{{\"klocka\":{klocka},{}\n", &j[1..])
}

/// Världens fasta värden till tidsskiftets databas.
pub fn fast_ur_sim(sim: &Sim, rubrik: &str) -> crate::tidsskift::Fast {
    crate::tidsskift::Fast {
        rubrik: rubrik.to_string(),
        b: fonster(sim).1,
        h: fonster(sim).2,
        steg_per_ar: STEG_PER_AR,
        vmax: fonster_celler(sim).iter().map(|&c| sim.vmax[c] as f32).collect(),
        vatten: fonster_celler(sim).iter().map(|&c| sim.vatten[c] as u8).collect(),
    }
}

/// Världens läge just nu till tidsskiftets databas: bara värdena som ändras.
pub fn lage_ur_sim(sim: &Sim, klocka: u64) -> crate::tidsskift::Lage {
    crate::tidsskift::Lage {
        klocka,
        t: sim.t,
        markerad: sim.markering_skedd,
        v: fonster_celler(sim).iter().map(|&c| sim.v[c] as f32).collect(),
        djur: fonster_djur(sim).iter().map(|&(i, j, m)| (i as u8, j as u8, m)).collect(),
    }
}

fn klocka_nu() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[allow(dead_code)]
fn lagg_till_historik(sim: &Sim, rubrik: &str, vag: &Path) -> Result<(), String> {
    use std::io::Write;
    let klocka = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(vag).map_err(|e| format!("öppna {}: {e}", vag.display()))?;
    f.write_all(historik_rad(sim, rubrik, klocka).as_bytes()).map_err(|e| format!("skriv {}: {e}", vag.display()))
}

/// Alt 2670: det som skrivs utöver djur och karta, ur samma steg som bilden.
#[derive(Clone, Debug, Default)]
pub struct BildExtra2670<'a> {
    /// Verkliga sekunder kvar tills nästa bild skrivs (0 utan takt och i sista bilden).
    pub sek_till_nasta: f64,
    /// Takten: verkliga sekunder per simuleringssteg (0 = så fort som möjligt).
    pub steg_sek: f64,
    /// Simuleringssteg mellan två bilder (`--var-steg`).
    pub var_steg: i64,
    pub jakt: &'a [JaktHandelse2670],
    pub dod: &'a [Dodsfall2670],
    /// Alt 2764: true i `ar0_v3` så `artnamn` innehåller `["Edmontosaurus","Tyrannosaurus","Triceratops"]` (false = 100 % byte-identiskt ar0_v1/ar0_v2).
    pub har_triceratops: bool,
    /// Alt 2764: valfri Steg K1-klimatinfo `(ar_regn, lov_kvar, temp_c)` i `ar0_v3` (`None` = 100 % byte-identiskt ar0_v1/ar0_v2).
    pub klimat_k1_info: Option<(f64, f64, f64)>,
    /// Alt 2821: true i `ar0_v3` så `djur_mor_uid`, `djur_far_uid` och `mor_uid`/`far_uid` i `dodsfall` skrivs (false = 100 % byte-identiskt ar0_v1/ar0_v2).
    pub har_foraldrar: bool,
    /// Alt 2865: true i `ar0_v5` så `fri_hjarnstorlek: true` och `djur_neuroner` skrivs (false = 100 % byte-identiskt ar0_v1–ar0_v4).
    pub har_fri_hjarnstorlek: bool,
}

/// Ögonblicksbild som bakåtkompatibel `HcKartData`-JSON för År 0-hjärna v1 (`Edmontosaurus` + `Tyrannosaurus`).
pub fn bild_json_b2(sim: &SimB2, djur_lista: &[Ar0BildDjur], rubrik: &str) -> String {
    bild_json_b2_full(sim, djur_lista, rubrik, &BildExtra2670 { var_steg: 1, ..Default::default() })
}

/// Alt 2670 (Regel 16): som `bild_json_b2`, plus de verkliga fälten `sek_till_nasta`, `steg_sek`, `var_steg`, `tillstand_namn`,
/// `djur_tillstand`, `djur_mal_uid`, `djur_drag`, `djur_vila_steg`, `jakthandelser` och `dodsfall` (schemat i `LASMIG.md`).
pub fn bild_json_b2_full(sim: &SimB2, djur_lista: &[Ar0BildDjur], rubrik: &str, extra: &BildExtra2670) -> String {
    let n = sim.b * sim.h;
    let v: Vec<String> = (0..n).map(|c| format!("{:.3}", sim.v[c])).collect();
    let tak: Vec<String> = (0..n).map(|c| format!("{:.3}", sim.vmax[c])).collect();
    let landandel: Vec<String> = (0..n).map(|c| format!("{:.3}", sim.landandel[c])).collect();
    let vatten: Vec<String> = (0..n).map(|c| (sim.vatten[c] as u8).to_string()).collect();
    let kt: Vec<String> = (0..n).map(|c| format!("{:.3}", sim.kron[c])).collect();
    let djur: Vec<String> = djur_lista
        .iter()
        .map(|d| format!("[{},{},{}]", d.i, d.j, if d.markt { 1 } else { 0 }))
        .collect();
    let djur_uid: Vec<String> = djur_lista.iter().map(|d| d.uid.to_string()).collect();
    let djur_art: Vec<String> = djur_lista.iter().map(|d| d.art_id.to_string()).collect();
    let djur_alder_ar: Vec<String> = djur_lista.iter().map(|d| format!("{:.2}", d.alder_ar)).collect();
    let djur_hona: Vec<String> = djur_lista.iter().map(|d| if d.hona { "1" } else { "0" }.to_string()).collect();
    let djur_energi: Vec<String> = djur_lista.iter().map(|d| format!("{:.1}", d.energi)).collect();
    let djur_tillstand: Vec<String> = djur_lista.iter().map(|d| d.tillstand.to_string()).collect();
    let djur_mal_uid: Vec<String> = djur_lista.iter().map(|d| d.mal_uid.to_string()).collect();
    let djur_drag: Vec<String> = djur_lista.iter().map(|d| format!("[{},{}]", d.drag.0, d.drag.1)).collect();
    let djur_vila: Vec<String> = djur_lista.iter().map(|d| d.vila_steg.to_string()).collect();
    // Alt 2821: föräldrarna i samma ordning som `djur_uid` (0 = grundare eller okänd), bara när flaggan är satt
    let foraldrar_json = if extra.har_foraldrar {
        let mor: Vec<String> = djur_lista.iter().map(|d| d.mor_uid.to_string()).collect();
        let far: Vec<String> = djur_lista.iter().map(|d| d.far_uid.to_string()).collect();
        format!(",\"djur_mor_uid\":[{}],\"djur_far_uid\":[{}]", mor.join(","), far.join(","))
    } else {
        String::new()
    };
    let tillstand_namn: Vec<String> = TILLSTAND_NAMN_2670.iter().map(|x| format!("\"{x}\"")).collect();
    let jakt: Vec<String> = extra
        .jakt
        .iter()
        .map(|e| {
            format!(
                "{{\"steg\":{},\"typ\":\"{}\",\"trex_uid\":{},\"byte_uid\":{},\"i\":{},\"j\":{}}}",
                e.steg, e.typ, e.trex_uid, e.byte_uid, e.i, e.j
            )
        })
        .collect();
    let dod: Vec<String> = extra
        .dod
        .iter()
        .map(|e| {
            let foraldrar = if extra.har_foraldrar {
                format!(",\"mor_uid\":{},\"far_uid\":{}", e.mor_uid, e.far_uid)
            } else {
                String::new()
            };
            format!(
                "{{\"steg\":{},\"uid\":{},\"art\":{},\"orsak\":\"{}\",\"av_uid\":{},\"i\":{},\"j\":{}{}}}",
                e.steg, e.uid, e.art_id, e.orsak, e.av_uid, e.i, e.j, foraldrar
            )
        })
        .collect();
    let ar_fas = sim.klimat.fas(sim.steg).rem_euclid(1.0);
    let arstid = arstid_av_fas(ar_fas);
    let dag_pa_aret = dag_pa_aret_av_fas(ar_fas);
    let (temp_c, vat_sasong, extra_klimat) = match extra.klimat_k1_info {
        Some((ar_regn, lov_kvar, temp_k1)) => (
            temp_k1,
            ar_regn >= 0.85,
            format!(
                ",\"klimat_k1\":true,\"ar_regn\":{:.3},\"lov_kvar\":{:.3},\"torka_aktiv\":{}",
                ar_regn,
                lov_kvar,
                ar_regn < 0.85
            ),
        ),
        None => (sim.klimat.temp(ar_fas), sim.klimat.vat(ar_fas), String::new()),
    };
    let artnamn_json = if extra.har_triceratops {
        "[\"Edmontosaurus\",\"Tyrannosaurus\",\"Triceratops\"]"
    } else {
        "[\"Edmontosaurus\",\"Tyrannosaurus\"]"
    };
    let extra_fri_hj = if extra.har_fri_hjarnstorlek {
        let neuroner: Vec<String> = djur_lista.iter().map(|d| d.neuroner.to_string()).collect();
        format!(",\"fri_hjarnstorlek\":true,\"djur_neuroner\":[{}]", neuroner.join(","))
    } else {
        String::new()
    };
    format!(
        "{{\"rubrik\":{},\"t\":{},\"ar\":{:.2},\"arstid\":\"{}\",\"ar_fas\":{:.4},\"dag_pa_aret\":{},\"temp_c\":{:.1},\"vat_sasong\":{},\"markerad\":true,\"b\":{},\"h\":{},\"artnamn\":{},\"v\":[{}],\"vmax\":[{}],\"landandel\":[{}],\"vatten\":[{}],\"djur\":[{}],\"djur_uid\":[{}],\"djur_art\":[{}],\"djur_alder_ar\":[{}],\"djur_hona\":[{}],\"djur_energi\":[{}],\"kron_tathet\":[{}],\"sek_till_nasta\":{:.3},\"steg_sek\":{:.3},\"var_steg\":{},\"tillstand_namn\":[{}],\"djur_tillstand\":[{}],\"djur_mal_uid\":[{}],\"djur_drag\":[{}],\"djur_vila_steg\":[{}],\"jakthandelser\":[{}],\"dodsfall\":[{}]{}{}{}}}",
        serde_json::to_string(rubrik).unwrap_or_else(|_| "\"\"".into()),
        sim.steg,
        sim.steg as f64 / STEG_PER_AR as f64,
        arstid,
        ar_fas,
        dag_pa_aret,
        temp_c,
        vat_sasong,
        sim.b,
        sim.h,
        artnamn_json,
        v.join(","),
        tak.join(","),
        landandel.join(","),
        vatten.join(","),
        djur.join(","),
        djur_uid.join(","),
        djur_art.join(","),
        djur_alder_ar.join(","),
        djur_hona.join(","),
        djur_energi.join(","),
        kt.join(","),
        extra.sek_till_nasta.max(0.0),
        extra.steg_sek.max(0.0),
        extra.var_steg.max(1),
        tillstand_namn.join(","),
        djur_tillstand.join(","),
        djur_mal_uid.join(","),
        djur_drag.join(","),
        djur_vila.join(","),
        jakt.join(","),
        dod.join(","),
        foraldrar_json,
        extra_klimat,
        extra_fri_hj
    )
}

/// Alt 2670: verkliga sekunder kvar tills bilden efter `steg` skrivs, mätt mot körningens start (samma mål som `vanta_till_mal`).
/// 0 utan takt och för sista steget.
pub fn sek_till_nasta_2670(gatt_s: f64, steg: i64, var_steg: i64, steg_sek: Option<f64>, total_steg: i64) -> f64 {
    match steg_sek {
        Some(s) if s > 0.0 && steg < total_steg => {
            let mal = ((steg + var_steg.max(1)).min(total_steg)) as f64 * s;
            (mal - gatt_s).max(0.0)
        }
        _ => 0.0,
    }
}

fn skriv_bild_b2(sim: &SimB2, djur: &[Ar0BildDjur], rubrik: &str, ut: &Path, extra: &BildExtra2670) -> Result<(), String> {
    let tmp = ut.with_extension("tmp");
    std::fs::write(&tmp, bild_json_b2_full(sim, djur, rubrik, extra)).map_err(|e| format!("skriv {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, ut).map_err(|e| format!("byt namn till {}: {e}", ut.display()))
}

/// Kör godkänd År 0-hjärna v1 (`Alt 2644`/`Alt 2658`) som live-kartbild med både *Edmontosaurus* och *T. rex* samt tidsskift.
pub fn kor_kartbild_ar0_v1(
    rot: &Path,
    fro: u64,
    var_steg: i64,
    historik_s: u64,
    ut: &Path,
    slut_ar: Option<i64>,
    bank_fil: Option<&Path>,
) -> Result<Ar0ProvUtfall2644, String> {
    kor_kartbild_ar0_v1_med_takt(rot, fro, var_steg, historik_s, ut, slut_ar, bank_fil, None)
}

/// Som `kor_kartbild_ar0_v1`, men med valfri driftfri realtidstakt (`steg_sek` verkliga sekunder per simuleringssteg;
/// sätt `Some(REALTID_DYGN_STEG_SEK)` för exakt `1` dygn i världen = `1` dygn i verkligheten, `Alt 2663`).
#[allow(clippy::too_many_arguments)]
pub fn kor_kartbild_ar0_v1_med_takt(
    rot: &Path,
    fro: u64,
    var_steg: i64,
    historik_s: u64,
    ut: &Path,
    slut_ar: Option<i64>,
    bank_fil: Option<&Path>,
    steg_sek: Option<f64>,
) -> Result<Ar0ProvUtfall2644, String> {
    kor_kartbild_ar0_med_param_och_takt(
        rot, fro, var_steg, historik_s, ut, slut_ar, bank_fil, steg_sek,
        crate::skedeb2::B2Param::v2_skarp(), "Ar0_v1", "År 0-hjärna v1 (Alt 2663: Edmontosaurus + T. rex",
    )
}

/// Alt 2724 (blindvaliderad 5/5 på 271–275 i Alt 2719): live-kartbild med frodig ~46 %-beteskurva +
/// naturliga flockfördelar (delad vaksamhet, lokal grannvarning och kontaktläten över 1 km) och exakt
/// samma JSON-schema (`StegLogg2670`) som `ar0_v1`.
#[allow(clippy::too_many_arguments)]
pub fn kor_kartbild_ar0_v2_med_takt(
    rot: &Path,
    fro: u64,
    var_steg: i64,
    historik_s: u64,
    ut: &Path,
    slut_ar: Option<i64>,
    bank_fil: Option<&Path>,
    steg_sek: Option<f64>,
) -> Result<Ar0ProvUtfall2644, String> {
    kor_kartbild_ar0_med_param_och_takt(
        rot, fro, var_steg, historik_s, ut, slut_ar, bank_fil, steg_sek,
        crate::skedeb2::B2Param::v3_flock_n10(), "Ar0_v2",
        "År 0-hjärna v2 (Alt 2724: frodigt bete + flockfördelar + kontaktläten, Edmontosaurus + T. rex",
    )
}

#[allow(clippy::too_many_arguments)]
fn kor_kartbild_ar0_med_param_och_takt(
    rot: &Path,
    fro: u64,
    var_steg: i64,
    historik_s: u64,
    ut: &Path,
    slut_ar: Option<i64>,
    bank_fil: Option<&Path>,
    steg_sek: Option<f64>,
    param: crate::skedeb2::B2Param,
    arm_namn: &str,
    rubrik_prefix: &str,
) -> Result<Ar0ProvUtfall2644, String> {
    let steg_sek = validera_steg_sek(steg_sek)?;
    let bank_vag = bank_fil
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| standard_ar0_bank_vag(rot));
    let bank = las_ar0_bank(&bank_vag)?;
    let ar = slut_ar.unwrap_or(100);
    let takt_text = match steg_sek {
        Some(s) if (s - REALTID_DYGN_STEG_SEK).abs() < 1.0 => ", realtid 1 dygn = 1 dygn".to_string(),
        Some(s) if s > 0.0 => format!(", takt {s:.1} s/steg"),
        _ => String::new(),
    };
    let rubrik = format!(
        "{}, frö {}{}, startbank {})",
        rubrik_prefix,
        fro,
        takt_text,
        bank_vag.file_name().and_then(|s| s.to_str()).unwrap_or("ar0-grundare-v1.json")
    );
    let _ = std::fs::remove_file(historik_vag(ut));
    let mut db: Option<crate::tidsskift::Skrivare> = None;
    let mut hist_s = historik_s.max(1);
    let mut senast_hist = std::time::Instant::now();
    // Alt 2670: takten räknas från första bilden (steg 0), inte från programstarten; annars äter bankläsning och världsbygge
    // upp de första stegens väntan och stegen kommer utan paus tills körningen hunnit ikapp.
    let mut start_t: Option<std::time::Instant> = None;
    let total_steg = (ar.max(1)) * STEG_PER_AR;
    let effekt_var_steg = if steg_sek.map_or(false, |s| s > 0.0) {
        var_steg.max(1)
    } else {
        var_steg.max(1)
    };

    let mut cb = |sim: &SimB2, djur: &[Ar0BildDjur], jakt: &[JaktHandelse2670], dod: &[Dodsfall2670]| -> Result<(), String> {
        let start = *start_t.get_or_insert_with(std::time::Instant::now);
        let extra = BildExtra2670 {
            sek_till_nasta: sek_till_nasta_2670(
                start.elapsed().as_secs_f64(),
                sim.steg,
                effekt_var_steg,
                steg_sek,
                total_steg,
            ),
            steg_sek: steg_sek.unwrap_or(0.0),
            var_steg: effekt_var_steg,
            jakt,
            dod,
            har_triceratops: false,
            klimat_k1_info: None,
            har_foraldrar: false,
            har_fri_hjarnstorlek: false,
        };
        skriv_bild_b2(sim, djur, &rubrik, ut, &extra)?;
        // Alt 2670: varje verklig jakthändelse i journalen när en takt är satt (så att den första riktiga syns i journalctl).
        if steg_sek.map_or(false, |s| s > 0.0) {
            for e in jakt {
                eprintln!(
                    "ar0_v1 jakt: steg {} {} T. rex {} -> Edmontosaurus {} i ruta ({}, {})",
                    e.steg, e.typ, e.trex_uid, e.byte_uid, e.i, e.j
                );
            }
        }
        let lage = crate::tidsskift::Lage {
            klocka: klocka_nu(),
            t: sim.steg,
            markerad: true,
            v: sim.v.iter().map(|&x| x as f32).collect(),
            djur: djur.iter().map(|d| (d.i as u8, d.j as u8, d.art_id == 1)).collect(),
        };
        if db.is_none() {
            let fast = crate::tidsskift::Fast {
                rubrik: rubrik.clone(),
                b: sim.b,
                h: sim.h,
                steg_per_ar: STEG_PER_AR,
                vmax: sim.vmax.iter().map(|&x| x as f32).collect(),
                vatten: sim.vatten.iter().map(|&x| x as u8).collect(),
            };
            let mut skr = crate::tidsskift::Skrivare::ny(&crate::tidsskift::db_vag(ut), &fast)?;
            skr.lagg_till(&lage)?;
            db = Some(skr);
            senast_hist = std::time::Instant::now();
        } else if sim.steg == total_steg || steg_sek.map_or(false, |s| s >= 60.0) || senast_hist.elapsed().as_secs() >= hist_s {
            if let Some(ref mut skr) = db {
                if skr.lagg_till(&lage)? {
                    hist_s *= 2;
                }
            }
            senast_hist = std::time::Instant::now();
        }
        if let Some(s) = steg_sek {
            if s > 0.0 && sim.steg < total_steg {
                if sim.steg == 0 || s >= 60.0 {
                    let n_b = djur.iter().filter(|d| d.art_id == 0).count();
                    let n_t = djur.iter().filter(|d| d.art_id == 1).count();
                    eprintln!(
                        "ar0_v1 realtid: steg {} (år {:.3}, dag {}), Edmontosaurus={}, T. rex={} — väntar {:.1} s till nästa steg",
                        sim.steg,
                        sim.steg as f64 / STEG_PER_AR as f64,
                        dag_pa_aret_av_fas(sim.klimat.fas(sim.steg)),
                        n_b,
                        n_t,
                        s * (effekt_var_steg as f64)
                    );
                }
                vanta_till_mal(start, sim.steg + effekt_var_steg, s);
            }
        }
        Ok(())
    };

    let utfall = kor_ar0_v1_med_param_och_handelser_cb(fro, &bank, param, arm_namn, ar, effekt_var_steg, Some(&mut cb))?;
    eprintln!(
        "kartbild {} klar: {} (år {}, byten {}, T. rex {})",
        arm_namn,
        ut.display(),
        ar,
        utfall.n_byte_slut,
        utfall.n_trex_slut
    );
    Ok(utfall)
}

/// Alt 2764 (blindvaliderad 5/5 på helt orörda kartor 361–365 i Alt 2760): live-kartbild med
/// 3 arter (`Edmontosaurus`, `Tyrannosaurus`, `Triceratops`, gemensam `HjDjup` + `b_act`, 0 art- eller vandringsregler)
/// och realistiskt årstids- och torkklimat (Steg K1). Bakåtkompatibel med `HcKartData` och `StegLogg2670`.
#[allow(clippy::too_many_arguments)]
pub fn kor_kartbild_ar0_v3_med_takt(
    rot: &Path,
    fro: u64,
    var_steg: i64,
    historik_s: u64,
    ut: &Path,
    slut_ar: Option<i64>,
    bank_fil: Option<&Path>,
    steg_sek: Option<f64>,
) -> Result<crate::skedeb2_djup::TreArtUtfall2738, String> {
    let bank_vag = bank_fil
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| standard_ar0_bank_vag(rot));
    let bank = las_ar0_bank(&bank_vag)?;
    let ar = slut_ar.unwrap_or(100);
    let takt_text = match steg_sek {
        Some(s) if (s - REALTID_DYGN_STEG_SEK).abs() < 1.0 => ", realtid 1 dygn = 1 dygn".to_string(),
        Some(s) if s > 0.0 => format!(", takt {s:.1} s/steg"),
        _ => String::new(),
    };
    let rubrik = format!(
        "År 0-hjärna v3 (Alt 2764: Edmontosaurus + Triceratops + T. rex, klimat K1, frö {}{}, startbank {})",
        fro,
        takt_text,
        bank_vag.file_name().and_then(|s| s.to_str()).unwrap_or("ar0-grundare-v1.json")
    );
    let _ = std::fs::remove_file(historik_vag(ut));
    let mut db: Option<crate::tidsskift::Skrivare> = None;
    let mut hist_s = historik_s.max(1);
    let mut senast_hist = std::time::Instant::now();
    let mut start_t: Option<std::time::Instant> = None;
    let total_steg = (ar.max(1)) * STEG_PER_AR;
    let effekt_var_steg = var_steg.max(1);

    let mut cb = |sim: &SimB2,
                  djur: &[Ar0BildDjur],
                  jakt: &[JaktHandelse2670],
                  dod: &[Dodsfall2670],
                  klimat_info: (f64, f64, f64)|
     -> Result<(), String> {
        let start = *start_t.get_or_insert_with(std::time::Instant::now);
        let extra = BildExtra2670 {
            sek_till_nasta: sek_till_nasta_2670(
                start.elapsed().as_secs_f64(),
                sim.steg,
                effekt_var_steg,
                steg_sek,
                total_steg,
            ),
            steg_sek: steg_sek.unwrap_or(0.0),
            var_steg: effekt_var_steg,
            jakt,
            dod,
            har_triceratops: true,
            klimat_k1_info: Some(klimat_info),
            har_foraldrar: true,
            har_fri_hjarnstorlek: false,
        };
        skriv_bild_b2(sim, djur, &rubrik, ut, &extra)?;
        if steg_sek.map_or(false, |s| s > 0.0) {
            for e in jakt {
                eprintln!(
                    "ar0_v3 jakt: steg {} {} T. rex {} -> byte {} i ruta ({}, {})",
                    e.steg, e.typ, e.trex_uid, e.byte_uid, e.i, e.j
                );
            }
        }
        let lage = crate::tidsskift::Lage {
            klocka: klocka_nu(),
            t: sim.steg,
            markerad: true,
            v: sim.v.iter().map(|&x| x as f32).collect(),
            djur: djur.iter().map(|d| (d.i as u8, d.j as u8, d.art_id == 1)).collect(),
        };
        if db.is_none() {
            let fast = crate::tidsskift::Fast {
                rubrik: rubrik.clone(),
                b: sim.b,
                h: sim.h,
                steg_per_ar: STEG_PER_AR,
                vmax: sim.vmax.iter().map(|&x| x as f32).collect(),
                vatten: sim.vatten.iter().map(|&x| x as u8).collect(),
            };
            let mut skr = crate::tidsskift::Skrivare::ny(&crate::tidsskift::db_vag(ut), &fast)?;
            skr.lagg_till(&lage)?;
            db = Some(skr);
            senast_hist = std::time::Instant::now();
        } else if sim.steg == total_steg
            || steg_sek.map_or(false, |s| s >= 60.0)
            || senast_hist.elapsed().as_secs() >= hist_s
        {
            if let Some(ref mut skr) = db {
                if skr.lagg_till(&lage)? {
                    hist_s *= 2;
                }
            }
            senast_hist = std::time::Instant::now();
        }
        if let Some(s) = steg_sek {
            if s > 0.0 && sim.steg < total_steg {
                if sim.steg == 0 || s >= 60.0 {
                    let n_e = djur.iter().filter(|d| d.art_id == 0).count();
                    let n_t = djur.iter().filter(|d| d.art_id == 1).count();
                    let n_b = djur.iter().filter(|d| d.art_id == 2).count();
                    eprintln!(
                        "ar0_v3 realtid: steg {} (år {:.3}, regn {:.2}, löv {:.0}%), Edmo={}, Tric={}, T. rex={} — väntar {:.1} s",
                        sim.steg,
                        sim.steg as f64 / STEG_PER_AR as f64,
                        klimat_info.0,
                        klimat_info.1 * 100.0,
                        n_e,
                        n_b,
                        n_t,
                        s * (effekt_var_steg as f64)
                    );
                }
                vanta_till_mal(start, sim.steg + effekt_var_steg, s);
            }
        }
        Ok(())
    };

    let utfall = crate::skedeb2_djup::kor_ar0_v3_med_handelser_cb(fro, &bank, ar, effekt_var_steg, Some(&mut cb))?;
    eprintln!(
        "kartbild Ar0_v3 klar: {} (år {}, Edmo {}, Tric {}, T. rex {})",
        ut.display(),
        ar,
        utfall.n_edmo_slut,
        utfall.n_art_b_slut,
        utfall.n_trex_slut
    );
    Ok(utfall)
}

/// Alt 2836: Live-kartbild för den dubbelt blindvaliderade (Alt 2784 + Alt 2833), helt autentiska
/// Hell Creek-världen (`ar0_v4`): 3 arter, Steg K1 klimat, fläckiga ormbunks- och örtgläntor
/// (exakt bevarad total växtproduktion) samt helt taklös och golvlös självreglerande *T. rex* med
/// revirkonkurrens, inklusive `mor_uid`/`far_uid` och full `StegLogg2670`.
#[allow(clippy::too_many_arguments)]
pub fn kor_kartbild_ar0_v4_med_takt(
    rot: &Path,
    fro: u64,
    var_steg: i64,
    historik_s: u64,
    ut: &Path,
    slut_ar: Option<i64>,
    bank_fil: Option<&Path>,
    steg_sek: Option<f64>,
) -> Result<crate::skedeb2_djup::TreArtUtfall2738, String> {
    let bank_vag = bank_fil
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| standard_ar0_bank_vag(rot));
    let bank = las_ar0_bank(&bank_vag)?;
    let ar = slut_ar.unwrap_or(100);
    let takt_text = match steg_sek {
        Some(s) if (s - REALTID_DYGN_STEG_SEK).abs() < 1.0 => ", realtid 1 dygn = 1 dygn".to_string(),
        Some(s) if s > 0.0 => format!(", takt {s:.1} s/steg"),
        _ => String::new(),
    };
    let rubrik = format!(
        "År 0-hjärna v4 (Alt 2836: 3 arter, klimat K1, fläckiga gläntor, fri revir-T. rex, frö {}{}, startbank {})",
        fro,
        takt_text,
        bank_vag.file_name().and_then(|s| s.to_str()).unwrap_or("ar0-grundare-v1.json")
    );
    let _ = std::fs::remove_file(historik_vag(ut));
    let mut db: Option<crate::tidsskift::Skrivare> = None;
    let mut hist_s = historik_s.max(1);
    let mut senast_hist = std::time::Instant::now();
    let mut start_t: Option<std::time::Instant> = None;
    let total_steg = (ar.max(1)) * STEG_PER_AR;
    let effekt_var_steg = var_steg.max(1);

    let mut cb = |sim: &SimB2,
                  djur: &[Ar0BildDjur],
                  jakt: &[JaktHandelse2670],
                  dod: &[Dodsfall2670],
                  klimat_info: (f64, f64, f64)|
     -> Result<(), String> {
        let start = *start_t.get_or_insert_with(std::time::Instant::now);
        let extra = BildExtra2670 {
            sek_till_nasta: sek_till_nasta_2670(
                start.elapsed().as_secs_f64(),
                sim.steg,
                effekt_var_steg,
                steg_sek,
                total_steg,
            ),
            steg_sek: steg_sek.unwrap_or(0.0),
            var_steg: effekt_var_steg,
            jakt,
            dod,
            har_triceratops: true,
            klimat_k1_info: Some(klimat_info),
            har_foraldrar: true,
            har_fri_hjarnstorlek: false,
        };
        skriv_bild_b2(sim, djur, &rubrik, ut, &extra)?;
        if steg_sek.map_or(false, |s| s > 0.0) {
            for e in jakt {
                eprintln!(
                    "ar0_v4 jakt: steg {} {} T. rex {} -> byte {} i ruta ({}, {})",
                    e.steg, e.typ, e.trex_uid, e.byte_uid, e.i, e.j
                );
            }
        }
        let lage = crate::tidsskift::Lage {
            klocka: klocka_nu(),
            t: sim.steg,
            markerad: true,
            v: sim.v.iter().map(|&x| x as f32).collect(),
            djur: djur.iter().map(|d| (d.i as u8, d.j as u8, d.art_id == 1)).collect(),
        };
        if db.is_none() {
            let fast = crate::tidsskift::Fast {
                rubrik: rubrik.clone(),
                b: sim.b,
                h: sim.h,
                steg_per_ar: STEG_PER_AR,
                vmax: sim.vmax.iter().map(|&x| x as f32).collect(),
                vatten: sim.vatten.iter().map(|&x| x as u8).collect(),
            };
            let mut skr = crate::tidsskift::Skrivare::ny(&crate::tidsskift::db_vag(ut), &fast)?;
            skr.lagg_till(&lage)?;
            db = Some(skr);
            senast_hist = std::time::Instant::now();
        } else if sim.steg == total_steg
            || steg_sek.map_or(false, |s| s >= 60.0)
            || senast_hist.elapsed().as_secs() >= hist_s
        {
            if let Some(ref mut skr) = db {
                if skr.lagg_till(&lage)? {
                    hist_s *= 2;
                }
            }
            senast_hist = std::time::Instant::now();
        }
        if let Some(s) = steg_sek {
            if s > 0.0 && sim.steg < total_steg {
                if sim.steg == 0 || s >= 60.0 {
                    let n_e = djur.iter().filter(|d| d.art_id == 0).count();
                    let n_t = djur.iter().filter(|d| d.art_id == 1).count();
                    let n_b = djur.iter().filter(|d| d.art_id == 2).count();
                    eprintln!(
                        "ar0_v4 realtid: steg {} (år {:.3}, regn {:.2}, löv {:.0}%), Edmo={}, Tric={}, T. rex={} — väntar {:.1} s",
                        sim.steg,
                        sim.steg as f64 / STEG_PER_AR as f64,
                        klimat_info.0,
                        klimat_info.1 * 100.0,
                        n_e,
                        n_b,
                        n_t,
                        s * (effekt_var_steg as f64)
                    );
                }
                vanta_till_mal(start, sim.steg + effekt_var_steg, s);
            }
        }
        Ok(())
    };

    let utfall = crate::skedeb2_djup::kor_ar0_v4_med_handelser_cb(fro, &bank, ar, effekt_var_steg, Some(&mut cb))?;
    eprintln!(
        "kartbild Ar0_v4 klar: {} (år {}, Edmo {}, Tric {}, T. rex {})",
        ut.display(),
        ar,
        utfall.n_edmo_slut,
        utfall.n_art_b_slut,
        utfall.n_trex_slut
    );
    Ok(utfall)
}

/// Alt 2865: Live-kartbild för den blindvaliderade (Alt 2851 + Alt 2857), helt autentiska
/// Hell Creek-världen med fri evolutionär hjärnstorlek (`ar0_v5`): 3 arter, Steg K1 klimat,
/// fläckiga ormbunks- och örtgläntor, taklös självreglerande *T. rex* samt fri hjärnstorlek
/// från symmetrisk 5-klass-start (`[26, 52, 80, 108, 134]`, medel `80,0`, standardpris `κ = 0,0004`).
#[allow(clippy::too_many_arguments)]
pub fn kor_kartbild_ar0_v5_med_takt(
    rot: &Path,
    fro: u64,
    var_steg: i64,
    historik_s: u64,
    ut: &Path,
    slut_ar: Option<i64>,
    bank_fil: Option<&Path>,
    steg_sek: Option<f64>,
) -> Result<crate::skedeb2_djup::TreArtUtfall2738, String> {
    let bank_vag = bank_fil
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| standard_ar0_bank_vag(rot));
    let bank = las_ar0_bank(&bank_vag)?;
    let ar = slut_ar.unwrap_or(100);
    let takt_text = match steg_sek {
        Some(s) if (s - REALTID_DYGN_STEG_SEK).abs() < 1.0 => ", realtid 1 dygn = 1 dygn".to_string(),
        Some(s) if s > 0.0 => format!(", takt {s:.1} s/steg"),
        _ => String::new(),
    };
    let rubrik = format!(
        "År 0-hjärna v5 (Alt 2865: 3 arter, klimat K1, fläckiga gläntor, fri revir-T. rex, fri hjärnstorlek, frö {}{}, startbank {})",
        fro,
        takt_text,
        bank_vag.file_name().and_then(|s| s.to_str()).unwrap_or("ar0-grundare-v1.json")
    );
    let _ = std::fs::remove_file(historik_vag(ut));
    let mut db: Option<crate::tidsskift::Skrivare> = None;
    let mut hist_s = historik_s.max(1);
    let mut senast_hist = std::time::Instant::now();
    let mut start_t: Option<std::time::Instant> = None;
    let total_steg = (ar.max(1)) * STEG_PER_AR;
    let effekt_var_steg = var_steg.max(1);

    let mut cb = |sim: &SimB2,
                  djur: &[Ar0BildDjur],
                  jakt: &[JaktHandelse2670],
                  dod: &[Dodsfall2670],
                  klimat_info: (f64, f64, f64)|
     -> Result<(), String> {
        let start = *start_t.get_or_insert_with(std::time::Instant::now);
        let extra = BildExtra2670 {
            sek_till_nasta: sek_till_nasta_2670(
                start.elapsed().as_secs_f64(),
                sim.steg,
                effekt_var_steg,
                steg_sek,
                total_steg,
            ),
            steg_sek: steg_sek.unwrap_or(0.0),
            var_steg: effekt_var_steg,
            jakt,
            dod,
            har_triceratops: true,
            klimat_k1_info: Some(klimat_info),
            har_foraldrar: true,
            har_fri_hjarnstorlek: true,
        };
        skriv_bild_b2(sim, djur, &rubrik, ut, &extra)?;
        if steg_sek.map_or(false, |s| s > 0.0) {
            for e in jakt {
                eprintln!(
                    "ar0_v5 jakt: steg {} {} T. rex {} -> byte {} i ruta ({}, {})",
                    e.steg, e.typ, e.trex_uid, e.byte_uid, e.i, e.j
                );
            }
        }
        let lage = crate::tidsskift::Lage {
            klocka: klocka_nu(),
            t: sim.steg,
            markerad: true,
            v: sim.v.iter().map(|&x| x as f32).collect(),
            djur: djur.iter().map(|d| (d.i as u8, d.j as u8, d.art_id == 1)).collect(),
        };
        if db.is_none() {
            let fast = crate::tidsskift::Fast {
                rubrik: rubrik.clone(),
                b: sim.b,
                h: sim.h,
                steg_per_ar: STEG_PER_AR,
                vmax: sim.vmax.iter().map(|&x| x as f32).collect(),
                vatten: sim.vatten.iter().map(|&x| x as u8).collect(),
            };
            let mut skr = crate::tidsskift::Skrivare::ny(&crate::tidsskift::db_vag(ut), &fast)?;
            skr.lagg_till(&lage)?;
            db = Some(skr);
            senast_hist = std::time::Instant::now();
        } else if sim.steg == total_steg
            || steg_sek.map_or(false, |s| s >= 60.0)
            || senast_hist.elapsed().as_secs() >= hist_s
        {
            if let Some(ref mut skr) = db {
                if skr.lagg_till(&lage)? {
                    hist_s *= 2;
                }
            }
            senast_hist = std::time::Instant::now();
        }
        if let Some(s) = steg_sek {
            if s > 0.0 && sim.steg < total_steg {
                if sim.steg == 0 || s >= 60.0 {
                    let med_n = |aid: usize| -> (usize, f64) {
                        let (mut c, mut sum) = (0usize, 0usize);
                        for d in djur {
                            if d.art_id == aid {
                                c += 1;
                                sum += d.neuroner as usize;
                            }
                        }
                        (c, if c > 0 { sum as f64 / c as f64 } else { 0.0 })
                    };
                    let (n_e, hj_e) = med_n(0);
                    let (n_t, hj_t) = med_n(1);
                    let (n_b, hj_b) = med_n(2);
                    eprintln!(
                        "ar0_v5 realtid: steg {} (år {:.3}, regn {:.2}, löv {:.0}%), Edmo={}({:.1}n), Tric={}({:.1}n), T. rex={}({:.1}n) — väntar {:.1} s",
                        sim.steg,
                        sim.steg as f64 / STEG_PER_AR as f64,
                        klimat_info.0,
                        klimat_info.1 * 100.0,
                        n_e, hj_e,
                        n_b, hj_b,
                        n_t, hj_t,
                        s * (effekt_var_steg as f64)
                    );
                }
                vanta_till_mal(start, sim.steg + effekt_var_steg, s);
            }
        }
        Ok(())
    };

    let utfall = crate::skedeb2_djup::kor_ar0_v5_med_handelser_cb(fro, &bank, ar, effekt_var_steg, Some(&mut cb))?;
    eprintln!(
        "kartbild Ar0_v5 klar: {} (år {}, Edmo {} [{:.1}n], Tric {} [{:.1}n], T. rex {} [{:.1}n])",
        ut.display(),
        ar,
        utfall.n_edmo_slut,
        utfall.edmo_neuroner_snitt,
        utfall.n_art_b_slut,
        utfall.art_b_neuroner_snitt,
        utfall.n_trex_slut,
        utfall.trex_neuroner_snitt
    );
    Ok(utfall)
}

/// `hcsim kartbild --arm e_lar|ar0_v1|ar0_v2|ar0_v3|ar0_v4|ar0_v5 [--spegel] --fro 261 [--var-steg 30] [--historik-s 60] --ut FIL`: kör en värld ur Alt 1463:s
/// armar eller godkänd År 0-hjärna (`ar0_v1` Alt 2658 / `ar0_v2` Alt 2724 / `ar0_v3` Alt 2764 / `ar0_v4` Alt 2836 / `ar0_v5` Alt 2865 fri hjärnstorlek), skriver kartbilden var `var_steg` steg och sparar en bild i
/// tidsskiftet var `historik_s` sekund (standard 10, så att uppspelningen varje minut får bilder nog; Håkan 2026-11-22), och vid
/// start och slut. `slut_ar` (valet `--ar N`) byter slutåret; utan det gäller försökets längd.
pub fn kor_kartbild(rot: &Path, arm_namn: &str, spegel: bool, fro: u64, var_steg: i64, historik_s: u64, ut: &Path, slut_ar: Option<i64>) -> Result<(), String> {
    if arm_namn == "ar0_v1" {
        kor_kartbild_ar0_v1(rot, fro, var_steg, historik_s, ut, slut_ar, None)?;
        return Ok(());
    }
    if arm_namn == "ar0_v2" {
        kor_kartbild_ar0_v2_med_takt(rot, fro, var_steg, historik_s, ut, slut_ar, None, None)?;
        return Ok(());
    }
    if arm_namn == "ar0_v3" {
        kor_kartbild_ar0_v3_med_takt(rot, fro, var_steg, historik_s, ut, slut_ar, None, None)?;
        return Ok(());
    }
    if arm_namn == "ar0_v4" {
        kor_kartbild_ar0_v4_med_takt(rot, fro, var_steg, historik_s, ut, slut_ar, None, None)?;
        return Ok(());
    }
    if arm_namn == "ar0_v5" {
        kor_kartbild_ar0_v5_med_takt(rot, fro, var_steg, historik_s, ut, slut_ar, None, None)?;
        return Ok(());
    }
    let arm = utforsk_armar()
        .into_iter()
        .find(|a| a.namn == arm_namn && a.spegel == spegel)
        .ok_or(format!("armen {arm_namn} (spegel {spegel}) finns inte bland Alt 1463:s armar"))?;
    let kalla = Kalla::las(&rot.join("../paleokarta/data")).map_err(|e| format!("karta: {e}"))?;
    let tt_text = std::fs::read_to_string(rot.join("../hckarta/tidtabell.tsv")).map_err(|e| format!("tidtabell: {e}"))?;
    let tt = Tidtabell::las(&tt_text).map_err(|e| format!("tidtabell: {e}"))?;
    // Visningskörningen: bälte på BALTE_K rutor runt fönstret 64 · 48 och sammanfogade sidor (Håkans Alt 1725), så att djuren inte
    // samlas mot en kant. Kartbilden och tidsskiftet visar bara fönstret.
    let mut sim = bygg_sim_balte(&kalla, &tt, B_FULL, H_FULL, BALTE_K, fro, &arm)?;
    sim.kant = KantLage::Torus;
    sim.fonster_k = BALTE_K;
    satt_rattningar_utdod(&mut sim);
    let rubrik = format!(
        "armen {} (märkta {}, omärkta {}), frö {}, bälte {} rutor, sammanfogade sidor",
        arm.namn,
        arm.markta.som_str(),
        arm.omarkta.som_str(),
        fro,
        BALTE_K
    );
    let inkor = MARKT_INKOR_AR * STEG_PER_AR;
    // `--ar N` (Håkans Alt 1703, 2026-11-22: kartvyn live): kör till år N i stället för försökets 180 år.
    let slut = slut_ar.unwrap_or(MARKT_INKOR_AR + MARKT_EFTER_AR) * STEG_PER_AR;
    skriv_bild(&sim, &rubrik, ut)?;
    // Tidsskiftet sparas som värden i en databas (Håkan 2026-11-22), inte som en textrad per bild. När databasen når
    // sitt tak glesas den ut, och tiden mellan lägena dubblas.
    let _ = std::fs::remove_file(historik_vag(ut));
    let mut db = crate::tidsskift::Skrivare::ny(&crate::tidsskift::db_vag(ut), &fast_ur_sim(&sim, &rubrik))?;
    db.lagg_till(&lage_ur_sim(&sim, klocka_nu()))?;
    let mut historik_s = historik_s.max(1);
    let mut senast_hist = std::time::Instant::now();
    while sim.t < slut {
        if sim.t == inkor && !sim.markering_skedd {
            sim.markera_halften(fro);
        }
        sim.steg();
        if sim.t % var_steg.max(1) == 0 {
            skriv_bild(&sim, &rubrik, ut)?;
        }
        // Håkan 2026-11-22: "Det är ingen idé att köra 10 000 år om djuren har dött ut för länge sedan." Körningen slutar när
        // det sista djuret är dött; sista bilden och sista läget skrivs efter slingan.
        if sim.antal() == 0 {
            eprintln!("alla djur är döda vid år {:.2}; körningen avslutas", sim.t as f64 / STEG_PER_AR as f64);
            break;
        }
        if senast_hist.elapsed().as_secs() >= historik_s {
            if db.lagg_till(&lage_ur_sim(&sim, klocka_nu()))? {
                historik_s *= 2;
            }
            senast_hist = std::time::Instant::now();
        }
    }
    skriv_bild(&sim, &rubrik, ut)?;
    db.lagg_till(&lage_ur_sim(&sim, klocka_nu()))?;
    eprintln!("kartbilden klar: {} (år {})", ut.display(), sim.t / STEG_PER_AR);
    Ok(())
}

/// Vatten som djuren inte kan stå i ritas som vatten i kartvyn (land = 0).
pub fn ar_vatten(kod: u8) -> bool {
    kod != Vatten::Land as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use serde::Deserialize;

    /// Speglar äldre `HcKartData` i `n10/dinobiom/src/sim/hckartdata.rs` för att
    /// garantera 100 % bakåtkompatibilitet med live-3D-vyn.
    #[derive(Deserialize)]
    struct GammalKartData {
        #[serde(default)]
        rubrik: String,
        t: i64,
        ar: f64,
        #[serde(default)]
        markerad: bool,
        b: usize,
        h: usize,
        v: Vec<f32>,
        vmax: Vec<f32>,
        vatten: Vec<u8>,
        djur: Vec<[i32; 3]>,
    }

    #[test]
    fn arstid_och_dag_fran_fas() {
        assert_eq!(arstid_av_fas(0.0), "vinter");
        assert_eq!(arstid_av_fas(0.124), "vinter");
        assert_eq!(arstid_av_fas(0.125), "var");
        assert_eq!(arstid_av_fas(0.374), "var");
        assert_eq!(arstid_av_fas(0.375), "sommar");
        assert_eq!(arstid_av_fas(0.624), "sommar");
        assert_eq!(arstid_av_fas(0.625), "host");
        assert_eq!(arstid_av_fas(0.874), "host");
        assert_eq!(arstid_av_fas(0.875), "vinter");
        assert_eq!(dag_pa_aret_av_fas(0.0), 1);
        assert_eq!(dag_pa_aret_av_fas(0.5), 183);
        assert_eq!(dag_pa_aret_av_fas(0.9999), 365);
    }

    #[test]
    fn bild_json_bakatkompatibel_och_nya_artfalt() {
        let rot = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let k = Kalla::las(&rot.join("../paleokarta/data")).unwrap();
        let tt = Tidtabell::las(&std::fs::read_to_string(rot.join("../hckarta/tidtabell.tsv")).unwrap()).unwrap();
        let arm = utforsk_armar().into_iter().find(|x| x.namn == "e_lar" && !x.spegel).unwrap();
        let mut sim = bygg_sim_balte(&k, &tt, 64, 48, 8, 261, &arm).unwrap();
        sim.fonster_k = 8;
        sim.t = 75; // halvvägs genom året -> sommar

        let text = bild_json(&sim, "prov-artfalt");

        // 1. Gammal 3D-läsare (med Vec<[i32; 3]>) måste kunna läsa filen oförändrad.
        let gammal: GammalKartData = serde_json::from_str(&text).expect("bakåtkompatibilitet bruten");
        assert_eq!(gammal.rubrik, "prov-artfalt");
        assert_eq!(gammal.t, 75);
        assert!((gammal.ar - 0.5).abs() < 1e-6);
        assert!(!gammal.markerad);
        assert_eq!((gammal.b, gammal.h), (64, 48));
        assert_eq!(gammal.v.len(), 64 * 48);
        assert_eq!(gammal.vmax.len(), 64 * 48);
        assert_eq!(gammal.vatten.len(), 64 * 48);
        assert!(!gammal.djur.is_empty());

        // 2. Nya parallella art-, ålders-, köns-, energi-, landandel- och årstidsfält.
        let j: serde_json::Value = serde_json::from_str(&text).unwrap();
        let n_djur = gammal.djur.len();
        assert_eq!(j["artnamn"].as_array().unwrap(), &vec![serde_json::json!("Edmontosaurus")]);
        assert_eq!(j["djur_art"].as_array().unwrap().len(), n_djur);
        assert_eq!(j["djur_alder_ar"].as_array().unwrap().len(), n_djur);
        assert_eq!(j["djur_hona"].as_array().unwrap().len(), n_djur);
        assert_eq!(j["djur_energi"].as_array().unwrap().len(), n_djur);
        assert_eq!(j["landandel"].as_array().unwrap().len(), 64 * 48);
        assert_eq!(j["arstid"].as_str(), Some("sommar"));
        assert_eq!(j["dag_pa_aret"].as_i64(), Some(183));
        assert!(j["temp_c"].as_f64().unwrap().is_finite());
        assert!(j["vat_sasong"].is_boolean());
        // Alla art-ID ska peka inom artnamn.
        for v in j["djur_art"].as_array().unwrap() {
            assert_eq!(v.as_u64(), Some(0));
        }
    }

    #[test]
    fn bild_json_b2_bakatkompatibel_med_bada_arter() {
        let rot = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let bank = las_ar0_bank(&standard_ar0_bank_vag(&rot)).expect("ladda ar0-grundare-v1.json");
        let mut text = String::new();
        let mut cb = |sim: &SimB2, djur: &[Ar0BildDjur]| -> Result<(), String> {
            if sim.steg == 0 {
                text = bild_json_b2(sim, djur, "prov-ar0-v1");
            }
            Ok(())
        };
        let u = kor_ar0_v1_med_cb(261, &bank, 1, 150, Some(&mut cb)).expect("ar0_v1 1 år");
        assert!(u.n_byte_slut > 0 && u.n_trex_slut > 0);
        let gammal: GammalKartData = serde_json::from_str(&text).expect("GammalKartData-kompatibilitet bruten");
        assert_eq!(gammal.rubrik, "prov-ar0-v1");
        assert_eq!((gammal.b, gammal.h), (64, 64));
        assert_eq!(gammal.v.len(), 64 * 64);
        assert!(!gammal.djur.is_empty());
        let j: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            j["artnamn"].as_array().unwrap(),
            &vec![serde_json::json!("Edmontosaurus"), serde_json::json!("Tyrannosaurus")]
        );
        let arter: Vec<u64> = j["djur_art"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
        assert_eq!(arter.len(), gammal.djur.len());
        assert_eq!(j["djur_uid"].as_array().unwrap().len(), gammal.djur.len());
        assert!(arter.contains(&0), "saknar Edmontosaurus i djur_art");
        assert!(arter.contains(&1), "saknar Tyrannosaurus i djur_art");
    }

    /// Alt 2670 (Regel 16): kartbildens nya fält ska spegla det som verkligen hände i simuleringen. Varje bild jämförs med förra
    /// bilden: förra läget + `djur_drag` = nytt läge, varje dödande tar bort just det byte som stod i dödarens ruta, varje mål
    /// fanns inom 1 ruta vid stegets början, och körningen ger riktiga jakt-, flykt- och betestillstånd.
    #[test]
    fn alt2670_verkliga_tillstand_och_jakthandelser() {
        use crate::skedeb2_djup::{kor_ar0_v1_med_handelser_cb, torus_cheb_2670};
        use std::collections::HashMap;
        let rot = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let bank = las_ar0_bank(&standard_ar0_bank_vag(&rot)).expect("ladda ar0-grundare-v1.json");
        // uid -> (i, j, art)
        let mut forra: Option<HashMap<u64, (usize, usize, u64)>> = None;
        let mut antal = [0usize; 11];
        let (mut n_dodar, mut n_skada, mut n_dod_svalt_alder) = (0usize, 0usize, 0usize);
        let mut bilder = 0usize;
        let mut cb = |sim: &SimB2, djur: &[Ar0BildDjur], jakt: &[JaktHandelse2670], dod: &[Dodsfall2670]| -> Result<(), String> {
            let extra = BildExtra2670 { sek_till_nasta: 0.0, steg_sek: 0.0, var_steg: 1, jakt, dod, ..Default::default() };
            let text = bild_json_b2_full(sim, djur, "prov-2670", &extra);
            let gammal: GammalKartData = serde_json::from_str(&text).map_err(|e| format!("bakåtkompatibilitet: {e}"))?;
            let j: serde_json::Value = serde_json::from_str(&text).unwrap();
            let n = gammal.djur.len();
            for falt in ["djur_uid", "djur_art", "djur_tillstand", "djur_mal_uid", "djur_drag", "djur_vila_steg"] {
                assert_eq!(j[falt].as_array().unwrap().len(), n, "{falt} ska vara parallellt med djur");
            }
            let namn: Vec<&str> = j["tillstand_namn"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
            assert_eq!(namn, TILLSTAND_NAMN_2670.to_vec());
            let (b, h) = (gammal.b, gammal.h);
            let uid: Vec<u64> = j["djur_uid"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
            let art: Vec<u64> = j["djur_art"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
            let till: Vec<usize> = j["djur_tillstand"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            let mal: Vec<i64> = j["djur_mal_uid"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
            let drag: Vec<(i64, i64)> = j["djur_drag"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| (x[0].as_i64().unwrap(), x[1].as_i64().unwrap()))
                .collect();
            let vila: Vec<u64> = j["djur_vila_steg"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
            let nu: HashMap<u64, (usize, usize, u64)> = (0..n)
                .map(|k| (uid[k], (gammal.djur[k][0] as usize, gammal.djur[k][1] as usize, art[k])))
                .collect();
            let idx: HashMap<u64, usize> = (0..n).map(|k| (uid[k], k)).collect();
            if let Some(ref f) = forra {
                for k in 0..n {
                    antal[till[k]] += 1;
                    let (ni, nj, a) = nu[&uid[k]];
                    // Tillståndets art: 3–4 bara Edmontosaurus, 5–9 bara T. rex.
                    if a == 0 { assert!(!(5..=9).contains(&till[k]), "Edmontosaurus med T. rex-tillstånd {}", till[k]); }
                    if a == 1 { assert!(!(2..=4).contains(&till[k]), "T. rex med bytestillstånd {}", till[k]); }
                    assert!(drag[k].0.abs() <= 1 && drag[k].1.abs() <= 1, "drag utanför en ruta");
                    match f.get(&uid[k]) {
                        Some(&(fi, fj, _)) => {
                            let ei = (fi as i64 + drag[k].0).rem_euclid(b as i64) as usize;
                            let ej = (fj as i64 + drag[k].1).rem_euclid(h as i64) as usize;
                            assert_eq!((ei, ej), (ni, nj), "förra läget + drag ska ge nya läget (uid {})", uid[k]);
                            assert_ne!(till[k], 10, "ett djur ur förra bilden kan inte vara nytt");
                        }
                        None => {
                            assert_eq!(till[k], 10, "nytt djur (uid {}) ska ha tillståndet ny", uid[k]);
                            assert_eq!(drag[k], (0, 0));
                        }
                    }
                    match till[k] {
                        6 => {
                            // Förföljer: målet fanns inom 1 ruta från T. rex förra läge, och avståndet minskade (eller 0 -> 0).
                            let &(bi, bj, ba) = f.get(&(mal[k] as u64)).expect("förföljt byte ska finnas i förra bilden");
                            assert_eq!(ba, 0);
                            let (fi, fj, _) = f[&uid[k]];
                            let d0 = torus_cheb_2670(b, h, (fi, fj), (bi, bj));
                            let d1 = torus_cheb_2670(b, h, (ni, nj), (bi, bj));
                            assert!(d0 <= 1 && (d1 < d0 || (d0 == 0 && d1 == 0)), "förföljer utan att närma sig: {d0} -> {d1}");
                        }
                        3 => {
                            let &(ti, tj, ta) = f.get(&(mal[k] as u64)).expect("T. rex som bytet flydde från ska finnas i förra bilden");
                            assert_eq!(ta, 1);
                            let (fi, fj, _) = f[&uid[k]];
                            let d0 = torus_cheb_2670(b, h, (fi, fj), (ti, tj));
                            let d1 = torus_cheb_2670(b, h, (ni, nj), (ti, tj));
                            assert!(d0 <= 1 && d1 > d0, "flyr utan att öka avståndet: {d0} -> {d1}");
                        }
                        0 | 1 | 2 | 5 | 7 | 10 => assert_eq!(mal[k], -1, "tillstånd {} ska sakna mål", till[k]),
                        _ => assert!(mal[k] >= 0),
                    }
                }
                for e in jakt {
                    assert_eq!(e.steg, sim.steg, "händelsen ska höra till bildens steg");
                    // En T. rex kan svälta eller dö av ålder i samma steg som mötet; då finns dödsfallet och inget mer prövas.
                    let Some(&tk) = idx.get(&e.trex_uid) else {
                        assert!(dod.iter().any(|d| d.uid == e.trex_uid && d.art_id == 1), "anfallaren försvann utan dödsfall");
                        if e.typ == "dodar" { n_dodar += 1; }
                        continue;
                    };
                    assert_eq!((nu[&e.trex_uid].0, nu[&e.trex_uid].1), (e.i, e.j), "händelsens ruta = T. rex ruta");
                    match e.typ {
                        "dodar" => {
                            n_dodar += 1;
                            let bu = e.byte_uid as u64;
                            assert_eq!(f.get(&bu).map(|x| x.2), Some(0), "dödat byte ska ha levt i förra bilden");
                            assert!(!nu.contains_key(&bu), "dödat byte ska vara borta ur bilden");
                            assert_eq!((till[tk], mal[tk]), (9, e.byte_uid), "dödaren ska ha tillståndet dodar med bytet som mål");
                            assert_eq!(vila[tk], sim.param.trex_vila_steg as u64, "dödaren ska vila trex_vila_steg steg");
                            assert!(dod.iter().any(|d| d.uid == bu && d.orsak == "dodad" && d.av_uid == e.trex_uid as i64));
                            let (fbi, fbj, _) = f[&bu];
                            assert!(torus_cheb_2670(b, h, (fbi, fbj), (e.i, e.j)) <= 1, "bytet kan bara ha flyttat en ruta");
                        }
                        "skada" => {
                            n_skada += 1;
                            assert_eq!((till[tk], mal[tk]), (8, e.byte_uid));
                            if let Some(&bk) = idx.get(&(e.byte_uid as u64)) {
                                assert_eq!(till[bk], 4, "skadat byte ska ha tillståndet skadad");
                                assert_eq!((nu[&uid[bk]].0, nu[&uid[bk]].1), (e.i, e.j), "skadat byte står i T. rex ruta");
                            }
                        }
                        // Simuleringen har inga missade angrepp (p_angrepp_bas = sannolikhet för angrepp); bara skada och dodar.
                        x => panic!("okänd händelsetyp {x}"),
                    }
                }
                for d in dod {
                    assert!(f.contains_key(&d.uid), "dött djur ska ha funnits i förra bilden");
                    assert!(!nu.contains_key(&d.uid), "dött djur ska vara borta");
                    if d.orsak != "dodad" { n_dod_svalt_alder += 1; }
                }
                // Varje djur som försvann har ett dödsfall (inga djur försvinner utan orsak).
                for (&u, _) in f.iter() {
                    if !nu.contains_key(&u) {
                        assert!(dod.iter().any(|d| d.uid == u), "uid {u} försvann utan dödsfall");
                    }
                }
            }
            forra = Some(nu);
            bilder += 1;
            Ok(())
        };
        kor_ar0_v1_med_handelser_cb(261, &bank, 2, 1, Some(&mut cb)).expect("ar0_v1 2 år");
        eprintln!(
            "Alt 2670-prov: {bilder} bilder, tillstånd {:?}, dodar {n_dodar}, skada {n_skada}, svält/ålder {n_dod_svalt_alder}",
            TILLSTAND_NAMN_2670.iter().zip(antal.iter()).collect::<Vec<_>>()
        );
        assert_eq!(bilder, 301, "2 år med var_steg 1 ger 300 steg + startbilden");
        assert!(n_dodar >= 1, "inget dödande på 2 år");
        assert!(n_skada >= 1, "inga bett som bytet överlevde på 2 år");
        assert!(antal[7] >= 1, "tillståndet delar_ruta förekom aldrig");
        for (k, namn) in [(2, "betar"), (3, "flyr"), (6, "forfoljer"), (9, "dodar"), (1, "vandrar")] {
            assert!(antal[k] >= 1, "tillståndet {namn} förekom aldrig");
        }
    }

    /// Alt 2670: samma simulering med och utan händelse-callbacken (loggen drar inga slumptal).
    #[test]
    fn alt2670_logg_andrar_inte_simuleringen() {
        use crate::skedeb2_djup::kor_ar0_v1_med_handelser_cb;
        let rot = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let bank = las_ar0_bank(&standard_ar0_bank_vag(&rot)).expect("ladda ar0-grundare-v1.json");
        let u_utan = kor_ar0_v1_med_cb(261, &bank, 1, 1, None).expect("utan cb");
        let mut n_jakt = 0usize;
        let mut cb = |_s: &SimB2, _d: &[Ar0BildDjur], j: &[JaktHandelse2670], _x: &[Dodsfall2670]| -> Result<(), String> {
            n_jakt += j.len();
            Ok(())
        };
        let u_med = kor_ar0_v1_med_handelser_cb(261, &bank, 1, 1, Some(&mut cb)).expect("med cb");
        assert!(n_jakt > 0);
        assert_eq!(u_utan.n_byte_slut, u_med.n_byte_slut);
        assert_eq!(u_utan.n_trex_slut, u_med.n_trex_slut);
        assert_eq!(u_utan.traff_per_1k_anf.to_bits(), u_med.traff_per_1k_anf.to_bits());
        assert_eq!(u_utan.dodliga_per_1k_anf.to_bits(), u_med.dodliga_per_1k_anf.to_bits());
        assert_eq!(u_utan.oklampad_netto_e_per_steg.to_bits(), u_med.oklampad_netto_e_per_steg.to_bits());
        assert_eq!(u_utan.vmat_auc.to_bits(), u_med.vmat_auc.to_bits());
    }

    #[test]
    fn alt2670_sek_till_nasta() {
        // Steg 3 klart efter 30,5 s vid 10 s/steg: nästa bild (steg 4) skrivs vid 40 s, alltså om 9,5 s.
        assert!((sek_till_nasta_2670(30.5, 3, 1, Some(10.0), 100) - 9.5).abs() < 1e-9);
        // var_steg 5: nästa bild vid steg 8 = 80 s.
        assert!((sek_till_nasta_2670(30.0, 3, 5, Some(10.0), 100) - 50.0).abs() < 1e-9);
        // Utan takt, med takt 0 och i sista bilden: 0.
        assert_eq!(sek_till_nasta_2670(1.0, 3, 1, None, 100), 0.0);
        assert_eq!(sek_till_nasta_2670(1.0, 3, 1, Some(0.0), 100), 0.0);
        assert_eq!(sek_till_nasta_2670(1.0, 100, 1, Some(10.0), 100), 0.0);
        // Efter målet (sen bild): aldrig negativt.
        assert_eq!(sek_till_nasta_2670(99.0, 3, 1, Some(10.0), 100), 0.0);
    }

    #[test]
    fn realtid_dygn_konstant_och_taktning() {
        // 150 steg per år * 210 384 s/steg = exakt 365,25 verkliga dygn (31 557 600 s).
        assert!((REALTID_DYGN_STEG_SEK - 210_384.0).abs() < 1e-6);
        assert!((REALTID_DYGN_STEG_SEK * (STEG_PER_AR as f64) / 86_400.0 - 365.25).abs() < 1e-9);
        // Röd-till-grön: negativt eller icke-ändligt steg_sek måste ge fel.
        assert!(validera_steg_sek(Some(-1.0)).is_err());
        assert!(validera_steg_sek(Some(f64::NAN)).is_err());
        assert!(validera_steg_sek(Some(f64::INFINITY)).is_err());
        assert_eq!(validera_steg_sek(Some(0.0)).unwrap(), Some(0.0));
        assert_eq!(validera_steg_sek(None).unwrap(), None);
        // Driftfri väntan på 2 steg á 0,03 s måste ta minst 0,055 s.
        let t0 = std::time::Instant::now();
        vanta_till_mal(t0, 1, 0.03);
        vanta_till_mal(t0, 2, 0.03);
        let dt = t0.elapsed().as_secs_f64();
        assert!(dt >= 0.055 && dt < 1.0, "väntade ~0,06 s, fick {dt:.4} s");
    }
}
