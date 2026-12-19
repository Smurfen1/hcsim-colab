#!/usr/bin/env python3
"""Alt 4855 (Rorelser / Astras P0-grind, Regel 7): Automatisk 11-punkts maskingrind mot vinglig,
haltande och asymmetrisk gång — gäller Tyrannosaurus rex och samtliga Hell Creek-arter.

Inga filmer eller policy-leveranser till Hektar godkänns om ett enda av kraven nedan blir RÖTT.
Samtliga gränser är tagna direkt ur Astras oberoende fysikgranskning (Alt 4853, SVAR.md avsnitt 6).
"""
from __future__ import annotations

import json
import math
import sys
import numpy as np


# Astras 11 föreslagna acceptansgränser för rak, distinkt gång (Alt 4853)
GRANS_FOT_X_ASYM_M = 0.10        # |mean(x_V - x_H)| i bäckenram <= 0,10 m per cykel
GRANS_YAW_RMS_GRAD = 3.0         # RMS kursfel mot målkurs <= 3,0°
GRANS_YAW_P95_GRAD = 5.0         # 95-percentil |kursfel| <= 5,0°
GRANS_ROLL_SPANN_GRAD = 6.0      # Roll (max - min) <= 6,0°
GRANS_VY_RMS_M_S = 0.20          # RMS lateral CoM/bäckenhastighet <= 0,20 m/s
GRANS_STOD_DIFF = 0.05           # |stöd_V - stöd_H| <= 0,05 (mätt via F_z > 0,01 mg eller kontakt)
GRANS_STEGLANGD_REL_DIFF = 0.10  # 2|a-b|/(|a|+|b|) <= 0,10
GRANS_IMPULS_REL_DIFF = 0.10     # 2|a-b|/(|a|+|b|) <= 0,10 (vertikal kontaktimpuls V/H)
GRANS_SPEGEL_LED_RMS_GRAD = 3.0  # Speglad benvinkel-RMS (V vs halvcykelskiftad H) <= 3,0°
GRANS_KLIPP_ANDEL = 0.01         # Klippta positionsmål per led <= 1 %


def _rel_diff(a: float, b: float) -> float:
    denom = abs(a) + abs(b)
    return 0.0 if denom < 1e-9 else (2.0 * abs(a - b) / denom)


def granska_rak_gang(
    rader: list[dict],
    klipp_andel_max: float = 0.0,
    stod_v: float | None = None,
    stod_h: float | None = None,
    impuls_v: float | None = None,
    impuls_h: float | None = None,
    fall_eller_nan: int = 0,
    warmup: int = 25,
    strikt: bool = True,
    extra_diag: dict | None = None,
) -> dict:
    """Alt 4902 (Astras P0-F): Skärpt, NaN-säker 11-punkts maskingrind med fasinterpolation och obligatoriska mått."""
    sek = rader[warmup:] if len(rader) > warmup + 10 else rader
    fel = []

    if len(sek) < 10:
        return {
            "godkand": False,
            "antal_fel": 1,
            "fel": [f"for_fa_steg_fore_fall (n={len(sek)}, fall={fall_eller_nan})"],
            "matt": {"fall_eller_nan": max(1, fall_eller_nan)},
        }
    if fall_eller_nan > 0:
        fel.append(f"fall_eller_nan={fall_eller_nan} (krav 0)")

    fx_v = np.array([float(r["fot_V_lok"][0]) for r in sek], dtype=np.float64)
    fx_h = np.array([float(r["fot_H_lok"][0]) for r in sek], dtype=np.float64)
    yaws = np.array([float(r["yaw_deg"]) for r in sek], dtype=np.float64)
    rolls = np.array([float(r["roll_deg"]) for r in sek], dtype=np.float64)
    vys = np.array([float(r["vy"]) for r in sek], dtype=np.float64)

    # P0-F: Hård NaN/Inf-spärr på ALLA indata (får aldrig släppa igenom NaN som godkand=True!)
    for namn_arr, arr in (("fx_v", fx_v), ("fx_h", fx_h), ("yaw_deg", yaws), ("roll_deg", rolls), ("vy", vys)):
        if not bool(np.all(np.isfinite(arr))):
            fel.append(f"icke_andligt_varde:{namn_arr}")
    for namn_sc, val_sc in (("klipp_andel_max", klipp_andel_max), ("stod_v", stod_v), ("stod_h", stod_h), ("impuls_v", impuls_v), ("impuls_h", impuls_h)):
        if val_sc is not None and not math.isfinite(float(val_sc)):
            fel.append(f"icke_andligt_varde:{namn_sc}")
    if fel and any(f.startswith("icke_andligt_varde:") for f in fel):
        return {
            "godkand": False,
            "antal_fel": len(fel),
            "fel": fel,
            "matt": {"fall_eller_nan": max(1, fall_eller_nan)},
        }

    fot_x_asym = float(abs(np.mean(fx_v - fx_h)))
    if fot_x_asym > GRANS_FOT_X_ASYM_M:
        fel.append(f"fot_x_asym={fot_x_asym:.4f} m (>{GRANS_FOT_X_ASYM_M:.2f} m)")

    yaw_rms = float(np.sqrt(np.mean(yaws ** 2)))
    yaw_p95 = float(np.percentile(np.abs(yaws), 95))
    if yaw_rms > GRANS_YAW_RMS_GRAD:
        fel.append(f"yaw_rms={yaw_rms:.2f}° (>{GRANS_YAW_RMS_GRAD:.1f}°)")
    if yaw_p95 > GRANS_YAW_P95_GRAD:
        fel.append(f"yaw_p95={yaw_p95:.2f}° (>{GRANS_YAW_P95_GRAD:.1f}°)")

    roll_spann = float(np.max(rolls) - np.min(rolls))
    if roll_spann > GRANS_ROLL_SPANN_GRAD:
        fel.append(f"roll_spann={roll_spann:.2f}° (>{GRANS_ROLL_SPANN_GRAD:.1f}°)")

    vy_rms = float(np.sqrt(np.mean(vys ** 2)))
    if vy_rms > GRANS_VY_RMS_M_S:
        fel.append(f"vy_rms={vy_rms:.3f} m/s (>{GRANS_VY_RMS_M_S:.2f} m/s)")

    # Steglängd: faktiska fotisättningar (värld-X vid kontaktstart) om tillgängligt, annars lokalt X-spann
    if "fot_V_x_varld" in sek[0] and "fot_H_x_varld" in sek[0] and "stod_V" in sek[0] and "stod_H" in sek[0]:
        def _stegl_fran_isattning(x_k: str, s_k: str) -> float | None:
            xs = [float(r[x_k]) for r in sek]
            st = [bool(r[s_k]) for r in sek]
            isatt = [xs[i] for i in range(1, len(sek)) if st[i] and not st[i - 1]]
            if len(isatt) >= 2:
                diffs = [isatt[i] - isatt[i - 1] for i in range(1, len(isatt)) if (isatt[i] - isatt[i - 1]) > 0.1]
                if diffs:
                    return float(np.mean(diffs))
            return None
        sv_is = _stegl_fran_isattning("fot_V_x_varld", "stod_V")
        sh_is = _stegl_fran_isattning("fot_H_x_varld", "stod_H")
        steg_v = sv_is if sv_is is not None else float(np.ptp(fx_v))
        steg_h = sh_is if sh_is is not None else float(np.ptp(fx_h))
    else:
        steg_v = float(np.ptp(fx_v))
        steg_h = float(np.ptp(fx_h))
    steg_rel = _rel_diff(steg_v, steg_h)
    if steg_rel > GRANS_STEGLANGD_REL_DIFF:
        fel.append(f"steglangd_rel_diff={steg_rel:.3f} (>{GRANS_STEGLANGD_REL_DIFF:.2f})")

    stod_diff = None
    if stod_v is not None and stod_h is not None:
        stod_diff = abs(float(stod_v) - float(stod_h))
        if stod_diff > GRANS_STOD_DIFF:
            fel.append(f"stod_diff={stod_diff:.3f} (>{GRANS_STOD_DIFF:.2f})")
    elif strikt:
        fel.append("saknar_obligatoriskt_matt:stod_v_h")

    impuls_rel = None
    if impuls_v is not None and impuls_h is not None:
        impuls_rel = _rel_diff(float(impuls_v), float(impuls_h))
        if impuls_rel > GRANS_IMPULS_REL_DIFF:
            fel.append(f"impuls_rel_diff={impuls_rel:.3f} (>{GRANS_IMPULS_REL_DIFF:.2f})")
    elif strikt:
        fel.append("saknar_obligatoriskt_matt:impuls_v_h")

    # P0-F: Speglad benvinkel-RMS med fraktionell fasinterpolation (0,25 steg upplösning)
    spegel_rms = None
    if "V_lar_pry" in sek[0] and "H_lar_pry" in sek[0]:
        v_mat = np.array([r["V_lar_pry"] + r.get("V_skank_fot", [0, 0, 0]) for r in sek], dtype=np.float64)
        h_mat = np.array([r["H_lar_pry"] + r.get("H_skank_fot", [0, 0, 0]) for r in sek], dtype=np.float64)
        if not (bool(np.all(np.isfinite(v_mat))) and bool(np.all(np.isfinite(h_mat)))):
            fel.append("icke_andligt_varde:ben_vinklar")
        else:
            tecken = np.array([+1.0, -1.0, -1.0, +1.0, +1.0, -1.0], dtype=np.float64)
            n_s = len(sek)
            basta_rms = 999.0
            basta_int = 28
            for shift in range(15, min(65, n_s // 2)):
                diff = v_mat[shift:] - h_mat[:-shift] * tecken
                rms = float(np.sqrt(np.mean(diff ** 2)))
                if rms < basta_rms:
                    basta_rms = rms
                    basta_int = shift
            # Fraktionell förfining kring bästa heltalsskift (±1,0 steg i 0,1-steg)
            t_idx = np.arange(n_s, dtype=np.float64)
            for ds in np.linspace(-1.0, 1.0, 21):
                sh = float(basta_int) + float(ds)
                if sh < 10.0 or sh >= n_s - 5.0:
                    continue
                i_lo = int(math.ceil(sh))
                t_q = t_idx[i_lo:] - sh
                h_interp = np.column_stack([np.interp(t_q, t_idx, h_mat[:, c]) for c in range(h_mat.shape[1])])
                rms = float(np.sqrt(np.mean((v_mat[i_lo:] - h_interp * tecken) ** 2)))
                if rms < basta_rms:
                    basta_rms = rms
            spegel_rms = basta_rms
            if spegel_rms > GRANS_SPEGEL_LED_RMS_GRAD:
                fel.append(f"spegel_led_rms={spegel_rms:.2f}° (>{GRANS_SPEGEL_LED_RMS_GRAD:.1f}°)")
    elif strikt:
        fel.append("saknar_obligatoriskt_matt:ben_vinklar")

    if klipp_andel_max > GRANS_KLIPP_ANDEL:
        fel.append(f"klipp_andel={klipp_andel_max*100:.2f}% (>{GRANS_KLIPP_ANDEL*100:.1f}%)")

    matt = {
        "fot_x_asym_m": round(fot_x_asym, 4),
        "yaw_rms_grad": round(yaw_rms, 2),
        "yaw_p95_grad": round(yaw_p95, 2),
        "roll_spann_grad": round(roll_spann, 2),
        "vy_rms_m_s": round(vy_rms, 3),
        "steg_v_m": round(steg_v, 3),
        "steg_h_m": round(steg_h, 3),
        "steglangd_rel_diff": round(steg_rel, 4),
        "stod_diff": round(stod_diff, 4) if stod_diff is not None else None,
        "impuls_rel_diff": round(impuls_rel, 4) if impuls_rel is not None else None,
        "spegel_led_rms_grad": round(spegel_rms, 2) if spegel_rms is not None else None,
        "klipp_andel_max": round(float(klipp_andel_max), 4),
        "fall_eller_nan": fall_eller_nan,
    }
    if extra_diag:
        matt.update(extra_diag)

    return {
        "godkand": len(fel) == 0,
        "antal_fel": len(fel),
        "fel": fel,
        "matt": matt,
    }


def _sjalvprov():
    """Röd-till-grön-självprov (Regel 7 + Astras P0-F):
    1. RÖD på verklig underkänd Alt 4730 telemetri.
    2. RÖD på NaN i yaw_deg (stänger Astras påvisade NaN-lucka).
    3. RÖD på saknade obligatoriska mått i strikt läge.
    4. GRÖN på perfekt spegelsymmetrisk referensgång."""
    tel_path = "/home/hakan/varelser-arb/alt4853_astra_trex_gang/underlag/telemetri_trex_alt4845_rak_gang.json"
    rader_rod = json.load(open(tel_path, encoding="utf-8"))["rader"]
    res_rod = granska_rak_gang(rader_rod, strikt=False)
    assert not res_rod["godkand"], f"RÖDPROV 1 MISSLYCKADES — släppte igenom vingliga Alt 4730! {res_rod}"
    print("[GRIND RÖDPROV 1 OK] Alt 4730 UNDERKÄND på", res_rod["antal_fel"], "mått:", res_rod["fel"])

    rader_gron = []
    for s in range(180):
        u_v = 2.0 * math.pi * (s / 60.0)
        u_h = u_v + math.pi
        rader_gron.append({
            "yaw_deg": 0.6 * math.sin(u_v),
            "roll_deg": 1.4 * math.sin(u_v),
            "vy": 0.08 * math.cos(u_v),
            "fot_V_lok": [0.50 * math.sin(u_v), +0.32, 0.0],
            "fot_H_lok": [0.50 * math.sin(u_h), -0.32, 0.0],
            "V_lar_pry": [-25.0 + 12.0 * math.sin(u_v), -4.5, 0.0],
            "H_lar_pry": [-25.0 + 12.0 * math.sin(u_h), +4.5, 0.0],
            "V_skank_fot": [18.0 + 10.0 * math.cos(u_v), 7.0 - 8.0 * math.sin(u_v), +4.5],
            "H_skank_fot": [18.0 + 10.0 * math.cos(u_h), 7.0 - 8.0 * math.sin(u_h), -4.5],
        })
    rader_nan = [dict(r) for r in rader_gron]
    rader_nan[90]["yaw_deg"] = float("nan")
    res_nan = granska_rak_gang(rader_nan, stod_v=0.62, stod_h=0.61, impuls_v=100.0, impuls_h=99.0, warmup=60)
    assert not res_nan["godkand"], f"RÖDPROV 2 MISSLYCKADES — släppte igenom NaN! {res_nan}"
    print("[GRIND RÖDPROV 2 OK] NaN i yaw_deg UNDERKÄND:", res_nan["fel"])

    res_saknas = granska_rak_gang(rader_gron, warmup=60, strikt=True)
    assert not res_saknas["godkand"], f"RÖDPROV 3 MISSLYCKADES — släppte igenom saknat stöd/impuls! {res_saknas}"
    print("[GRIND RÖDPROV 3 OK] Saknat stöd/impuls UNDERKÄND:", res_saknas["fel"])

    res_gron = granska_rak_gang(rader_gron, stod_v=0.62, stod_h=0.61, impuls_v=100.0, impuls_h=99.0, warmup=60)
    assert res_gron["godkand"], f"GRÖNPROV MISSLYCKADES: {res_gron}"
    print("[GRIND GRÖNPROV OK] Ren spegelsymmetrisk gång GODKÄND:", res_gron["matt"])


if __name__ == "__main__":
    _sjalvprov()
