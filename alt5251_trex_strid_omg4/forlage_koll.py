#!/usr/bin/env python3
"""Alt 4220 / Alt 4233 (Rorelser): Hård förlagekontroll (GRÖN/RÖD) på CPU FÖRE varje träning.

Synkad 1-till-1 mot husets gränser i rorelsemall.md och Cursors forlagekoll.py (Alt 4233):
1. Fotglid per fot <= 0,12 m/s i 90:e percentilen (2,0 mm/ruta vid 60 fps, inget snitt över fötterna).
2. Kontaktgräns = 0,3 % av höfthöjden per fot; sjunkgräns >= -0,3 % av höfthöjden (ingen fot under marken).
3. Stödandel >= 40 % av cykeln per fot (varje fot för sig).
4. Jämnhet: ingen led snabbare än 10,0 rad/s mellan grannrutor (inkl. skarven sista -> första).
5. Åtta provlägen: v_min, v_mid, v_ref, v_max — vart och ett både på rutorna och halvruteförskjutet (fas + 0,5/N).
6. Spelar med exakt skala 1,0 (orig_pose + (q_interp - q_mean)) + valfritt fält root_z_rel.
7. Extra striktare kontroller (kan bara göra spärren strängare, aldrig snällare):
   - Inga NaN/Inf någonstans.
   - Verklig framåtfart v_ref >= 0,50 m/s.
   - Huvudhöjd 80–120 % av stående referens.
   - Bållutning |pitch| <= 12°.
   - Ledvinklar inom MuJoCo jnt_range (<= 5° övertramp).
   - Rimlig led-effekt <= 35 kW/ton.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import mujoco

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)

# Husets låsta gränser (exakt samma som rorelsemall.md och Cursors forlagekoll.py, Alt 4233)
FPS_GRANS = 60.0
GLID_MM_PER_RUTA = 2.0
GLID_MAX_M_S = GLID_MM_PER_RUTA / 1000.0 * FPS_GRANS  # 0,12 m/s (p90 per fot)
KONTAKT_ANDEL = 0.003                                  # 0,3 % av höfthöjden
STOD_MIN_ANDEL = 0.40                                  # >= 40 % av cykeln per fot
JAMNHET_MAX_RAD_S = 10.0                               # <= 10,0 rad/s mellan grannrutor (inkl. skarv)
DT = 0.02                                              # 50 Hz kontrollsteg (samma som galleriet)

# Extra striktare kontroller (får bara göra spärren strängare, aldrig snällare)
# Alt 4250/4255 (förskriven gräns satt 2026-12-10 FÖRE mätning av lagad förlaga, eget val):
# En lugnt gående stor dinosaurie kastar inte rygg/hals/huvud snabbare än 2,0 rad/s (~115°/s).
# Bengränsen JAMNHET_MAX_RAD_S = 10,0 rad/s (husets gräns) ändras inte.
JAMNHET_OVRE_MAX_RAD_S = 2.0
OVRE_KROPP_NYCKLAR = ("rygg_", "hals_", "huvud")
MIN_FORLAGE_FART_M_S = 0.50
MAX_FORLAGE_PITCH_GRAD = 12.0
MIN_HUVUD_PCT = 80.0
MAX_HUVUD_PCT = 120.0
MAX_FORLAGE_LED_OVERTRAMP_GRAD = 5.0
MAX_FORLAGE_EFFEKT_KW_PER_TON = 35.0

ART_FARTER: Dict[str, Tuple[float, float]] = {
    "Tyrannosaurus": (0.8, 1.9),
    "Triceratops_horridus": (0.6, 1.4),
    "Edmontosaurus": (0.7, 1.6),
    "Ankylosaurus_magniventris": (0.5, 1.3),
    "Thescelosaurus_neglectus": (0.6, 1.8),
    "Acheroraptor_temertyorum": (0.8, 2.5),
}


def _ar_andligt(v: Any) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _interpolera_skala1(
    fas_01: float,
    q_ref_tab: np.ndarray,
    q_ref_mean: np.ndarray,
    orig_pose: np.ndarray,
    root_z_rel: Optional[np.ndarray],
) -> Tuple[np.ndarray, float]:
    """Alt 4241: absolut uppspelning q = q_ref(fas) (ingen flytt med orig_pose - q_ref_mean) + root_z_rel."""
    n = q_ref_tab.shape[0]
    f = (fas_01 % 1.0) * n
    i0 = int(math.floor(f)) % n
    i1 = (i0 + 1) % n
    w = float(f - math.floor(f))
    q = (1.0 - w) * q_ref_tab[i0] + w * q_ref_tab[i1]
    if root_z_rel is None:
        return q, 0.0
    z_rel = (1.0 - w) * float(root_z_rel[i0]) + w * float(root_z_rel[i1])
    return q, z_rel


def mata_jamnhet(q_tab: np.ndarray, cykel_s: float) -> Dict[str, Any]:
    """Ingen led snabbare än 10,0 rad/s mellan grannrutor (inkl. skarven sista -> första)."""
    n = int(q_tab.shape[0])
    ruttid = float(cykel_s) / max(1, n)
    if ruttid <= 0.0 or not _ar_andligt(ruttid):
        return {"ok": False, "ruttid_s": ruttid, "max_rad_s": float("inf"), "grans_rad_s": JAMNHET_MAX_RAD_S, "ruta": None, "led": None, "dq_rad": None}
    q_next = np.roll(q_tab, -1, axis=0)
    dq_all = np.abs(q_next - q_tab)
    rad_s_all = dq_all / ruttid
    flat_idx = int(np.argmax(rad_s_all))
    max_ruta, max_led = divmod(flat_idx, q_tab.shape[1])
    max_rad_s = float(rad_s_all[max_ruta, max_led])
    max_dq = float(dq_all[max_ruta, max_led])
    return {
        "ok": bool(_ar_andligt(max_rad_s) and max_rad_s <= JAMNHET_MAX_RAD_S + 1e-12),
        "ruttid_s": round(ruttid, 6),
        "max_rad_s": round(max_rad_s, 5),
        "grans_rad_s": JAMNHET_MAX_RAD_S,
        "ruta": int(max_ruta),
        "led": int(max_led),
        "dq_rad": round(max_dq, 5),
    }


def mata_jamnhet_ovre(q_tab: np.ndarray, cykel_s: float, act_namn: List[str]) -> Dict[str, Any]:
    """Förskriven strängare ryckgräns för rygg, hals och huvud: <= JAMNHET_OVRE_MAX_RAD_S (2,0 rad/s)."""
    n = int(q_tab.shape[0])
    ruttid = float(cykel_s) / max(1, n)
    ovre_idx = [i for i, nm in enumerate(act_namn) if any(k in nm for k in OVRE_KROPP_NYCKLAR)]
    if not ovre_idx:
        return {
            "ok": True,
            "antal_leder": 0,
            "max_rad_s": 0.0,
            "grans_rad_s": JAMNHET_OVRE_MAX_RAD_S,
            "ruta": None,
            "led": None,
            "led_namn": "",
            "dq_rad": 0.0,
        }
    if ruttid <= 0.0 or not _ar_andligt(ruttid):
        return {
            "ok": False,
            "antal_leder": len(ovre_idx),
            "max_rad_s": float("inf"),
            "grans_rad_s": JAMNHET_OVRE_MAX_RAD_S,
            "ruta": None,
            "led": None,
            "led_namn": "",
            "dq_rad": None,
        }
    q_sub = q_tab[:, ovre_idx]
    q_next = np.roll(q_sub, -1, axis=0)
    dq_all = np.abs(q_next - q_sub)
    rad_s_all = dq_all / ruttid
    flat_idx = int(np.argmax(rad_s_all))
    max_ruta, lokal_led = divmod(flat_idx, len(ovre_idx))
    max_led = ovre_idx[lokal_led]
    max_rad_s = float(rad_s_all[max_ruta, lokal_led])
    max_dq = float(dq_all[max_ruta, lokal_led])
    return {
        "ok": bool(_ar_andligt(max_rad_s) and max_rad_s <= JAMNHET_OVRE_MAX_RAD_S + 1e-12),
        "antal_leder": len(ovre_idx),
        "max_rad_s": round(max_rad_s, 5),
        "grans_rad_s": JAMNHET_OVRE_MAX_RAD_S,
        "ruta": int(max_ruta),
        "led": int(max_led),
        "led_namn": act_namn[max_led],
        "dq_rad": round(max_dq, 5),
    }


def _bygg_fotgrupper(m: mujoco.MjModel, map_doc: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Bygger (spets_ids, hal_ids) i exakt samma ordning som DinoPlaygroundEnv och Cursors forlagekoll."""
    fot_sites = map_doc["fot_sites"]
    ar_fyrbent = map_doc.get("kroppstyp", "") == "fyrbent" or any("fram_" in s for s in fot_sites)
    if ar_fyrbent:
        grupper = [
            [s for s in fot_sites if "fram_" in s and "_H_" in s],
            [s for s in fot_sites if "fram_" in s and "_V_" in s],
            [s for s in fot_sites if "bak_" in s and "_H_" in s],
            [s for s in fot_sites if "bak_" in s and "_V_" in s],
        ]
    else:
        grupper = [
            [s for s in fot_sites if "_V_" in s],
            [s for s in fot_sites if "_H_" in s],
        ]
    grupper = [g for g in grupper if g]
    spets_ids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, g[0]) for g in grupper], dtype=np.int32)
    hal_ids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, g[-1]) for g in grupper], dtype=np.int32)
    return spets_ids, hal_ids


def _mata_hastighet(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    spets_ids: np.ndarray,
    hal_ids: np.ndarray,
    backen_id: int,
    huvud_id: int,
    hoft_m: float,
    huv_z_ref: float,
    q0: np.ndarray,
    orig_pose: np.ndarray,
    q_tab: np.ndarray,
    q_mean: np.ndarray,
    v_ref: float,
    cykel_s: float,
    v_mal: float,
    root_z_rel: Optional[np.ndarray],
    fas_offset: float = 0.0,
    n_cykler: float = 2.0,
) -> Dict[str, Any]:
    """Kör ett enskilt provläge (identiskt med Cursors forlagekoll._mata_hastighet + extra kontroller)."""
    n_fot = int(spets_ids.shape[0])
    kontakt_m = KONTAKT_ANDEL * hoft_m
    sjunk_grans = -kontakt_m
    init_z = float(q0[2])
    massa_ton = float(np.sum(m.body_mass)) / 1000.0
    max_kw_grans = MAX_FORLAGE_EFFEKT_KW_PER_TON * massa_ton

    jnt_lo = m.jnt_range[1 : 1 + m.nu, 0]
    jnt_hi = m.jnt_range[1 : 1 + m.nu, 1]
    jnt_lim = m.jnt_limited[1 : 1 + m.nu].astype(bool)

    v_for_fas = v_mal if v_mal > 1e-6 else 0.0
    dfas = DT * (v_for_fas / max(0.3, v_ref)) / max(0.3, cykel_s) if (v_ref > 1e-6 and v_for_fas > 1e-6) else 0.0
    # Alt 4241: mätfönster i hela cykler i aktuell fart (n_steg = n_cykler * cykel_s * v_ref / v_mal / DT)
    k_cykel = (v_ref / v_for_fas) if (v_for_fas > 1e-6 and v_ref > 1e-6) else 1.0
    n_steg = max(32, int(round((n_cykler * k_cykel) * max(cykel_s, 0.5) / DT)))
    dfas_still = (1.0 / max(1, max(n_steg, int(q_tab.shape[0])))) if dfas == 0.0 else None
    if dfas == 0.0:
        n_steg = max(n_steg, int(q_tab.shape[0]))
    warmup = 15 if n_steg > 40 else 0

    d.qpos[:] = q0
    mujoco.mj_forward(m, d)
    prev_xy = 0.5 * (d.site_xpos[spets_ids, :2] + d.site_xpos[hal_ids, :2])
    prev_q = None

    glid_per_fot: List[List[float]] = [[] for _ in range(n_fot)]
    stod_rutor = np.zeros(n_fot, dtype=np.int64)
    z_min_global = float("inf")
    z_min_per_fot = np.full(n_fot, float("inf"))

    pitchs: List[float] = []
    huvs: List[float] = []
    effekter_kw: List[float] = []
    max_overtramp_rad = 0.0
    alla_andliga = True

    for s in range(n_steg):
        fas = (s * (dfas_still if dfas_still is not None else dfas) + fas_offset) % 1.0
        q_led, z_rel = _interpolera_skala1(fas, q_tab, q_mean, orig_pose, root_z_rel)

        if np.any(jnt_lim):
            over_lo = np.maximum(0.0, jnt_lo[jnt_lim] - q_led[jnt_lim])
            over_hi = np.maximum(0.0, q_led[jnt_lim] - jnt_hi[jnt_lim])
            max_overtramp_rad = max(max_overtramp_rad, float(np.max(np.maximum(over_lo, over_hi))))

        d.qpos[:] = q0
        d.qpos[0] = q0[0] + v_mal * (s * DT)
        d.qpos[2] = init_z + z_rel
        d.qpos[7:] = q_led
        if prev_q is not None:
            qd = (q_led - prev_q) / DT
        else:
            qd = np.zeros_like(q_led)
        prev_q = q_led.copy()
        mujoco.mj_forward(m, d)

        fxy = 0.5 * (d.site_xpos[spets_ids, :2] + d.site_xpos[hal_ids, :2])
        fz = np.minimum(d.site_xpos[spets_ids, 2], d.site_xpos[hal_ids, 2])
        fv = np.linalg.norm(fxy - prev_xy, axis=-1) / DT
        prev_xy = fxy.copy()
        if not (np.all(np.isfinite(fxy)) and np.all(np.isfinite(fz)) and np.all(np.isfinite(fv))):
            alla_andliga = False

        z_min_global = min(z_min_global, float(fz.min()))
        for f in range(n_fot):
            z_min_per_fot[f] = min(z_min_per_fot[f], float(fz[f]))
            if s < warmup:
                continue
            if bool(fz[f] <= kontakt_m):
                stod_rutor[f] += 1
                glid_per_fot[f].append(float(fv[f]))

        mat = d.xmat[backen_id].reshape(3, 3)
        pitchs.append(math.degrees(math.asin(max(-1.0, min(1.0, float(-mat[2, 0]))))))
        huvs.append(float(d.site_xpos[huvud_id, 2]) / max(0.2, huv_z_ref) if huvud_id >= 0 else 1.0)
        effekter_kw.append(float(np.sum(np.abs(m.actuator_forcerange[:, 1] * 0.08 * qd))) / 1000.0)

    n_matt = max(1, n_steg - warmup)
    fot_ut = []
    gron_glid = True
    gron_sjunk = True
    gron_stod = True
    for f in range(n_fot):
        g = np.array(glid_per_fot[f], dtype=np.float64)
        p90 = float(np.percentile(g, 90)) if g.size else 0.0
        med = float(np.median(g)) if g.size else 0.0
        stod_andel = float(stod_rutor[f] / n_matt)
        zmin = float(z_min_per_fot[f])
        ok_glid = bool(_ar_andligt(p90) and p90 <= GLID_MAX_M_S + 1e-12)
        ok_sjunk = bool(_ar_andligt(zmin) and zmin >= sjunk_grans - 1e-12)
        ok_stod = bool(_ar_andligt(stod_andel) and stod_andel >= STOD_MIN_ANDEL - 1e-12)
        gron_glid = gron_glid and ok_glid
        gron_sjunk = gron_sjunk and ok_sjunk
        gron_stod = gron_stod and ok_stod
        fot_ut.append({
            "fot": f,
            "glid_p90_m_s": round(p90, 5),
            "glid_median_m_s": round(med, 5),
            "glid_grans_m_s": GLID_MAX_M_S,
            "glid_ok": ok_glid,
            "stod_andel": round(stod_andel, 5),
            "stod_grans": STOD_MIN_ANDEL,
            "stod_ok": ok_stod,
            "z_min_m": round(zmin, 5),
            "sjunk_grans_m": round(sjunk_grans, 5),
            "sjunk_ok": ok_sjunk,
            "antal_stodrutor": int(stod_rutor[f]),
        })

    max_pitch = float(np.max(np.abs(pitchs))) if pitchs else 99.0
    med_huv_pct = 100.0 * float(np.mean(huvs)) if huvs else 0.0
    med_kw = float(np.mean(effekter_kw[1:])) if len(effekter_kw) > 1 else 0.0
    max_overtramp_grad = math.degrees(max_overtramp_rad)

    extra_fel: List[str] = []
    if not alla_andliga or not all(_ar_andligt(x) for x in (max_pitch, med_huv_pct, med_kw, max_overtramp_grad)):
        extra_fel.append("icke-ändligt mätvärde (NaN/Inf)")
    if not (max_pitch <= MAX_FORLAGE_PITCH_GRAD):
        extra_fel.append(f"bållutning {max_pitch:.1f}° (>{MAX_FORLAGE_PITCH_GRAD}°)")
    if not (MIN_HUVUD_PCT <= med_huv_pct <= MAX_HUVUD_PCT):
        extra_fel.append(f"huvudhöjd {med_huv_pct:.0f}% (utanför {MIN_HUVUD_PCT:.0f}-{MAX_HUVUD_PCT:.0f}%)")
    if not (max_overtramp_grad <= MAX_FORLAGE_LED_OVERTRAMP_GRAD):
        extra_fel.append(f"led över vinkelgräns med {max_overtramp_grad:.1f}° (>{MAX_FORLAGE_LED_OVERTRAMP_GRAD}°)")
    if not (med_kw <= max_kw_grans):
        extra_fel.append(f"orimlig effekt {med_kw:.1f} kW (>{max_kw_grans:.0f} kW)")

    gron_hus = bool(gron_glid and gron_sjunk and gron_stod)
    gron_extra = len(extra_fel) == 0
    return {
        "v_mal": v_mal,
        "fas_offset": round(float(fas_offset), 6),
        "skala_interpolera": 1.0,
        "har_root_z_rel": root_z_rel is not None,
        "kontakt_m": round(kontakt_m, 6),
        "z_min_global_m": round(float(z_min_global), 5),
        "gron_hus": gron_hus,
        "gron_extra": gron_extra,
        "gron": bool(gron_hus and gron_extra),
        "gron_glid": bool(gron_glid),
        "gron_sjunk": bool(gron_sjunk),
        "gron_stod": bool(gron_stod),
        "fot": fot_ut,
        "max_pitch_grad": round(max_pitch, 2),
        "huvud_pct": round(med_huv_pct, 1),
        "max_led_overtramp_grad": round(max_overtramp_grad, 2),
        "effekt_kw": round(med_kw, 1),
        "max_effekt_kw": round(max_kw_grans, 1),
        "extra_fel": extra_fel,
    }


def kontrollera_forlaga(
    art: str,
    mappning_json: str,
    xml_path: str,
    ref_npz: str,
    v_min: Optional[float] = None,
    v_max: Optional[float] = None,
    med_halvruta: bool = True,
) -> Dict[str, Any]:
    """Prövar förlagan i alla 8 provlägen (v_min/v_mid/v_ref/v_max × hel/halvruta) + jämnhet + extra kontroller."""
    if not ref_npz or not os.path.isfile(ref_npz):
        return {
            "art": art, "ref_npz": ref_npz or "", "godkand": False, "gron_alla": False, "gron_hus_alla": False,
            "v_ref_m_s": 0.0, "cykel_s": 0.0, "fel": [f"Förlagefil saknas: {ref_npz!r}"], "hastigheter": {},
        }

    map_doc = json.load(open(mappning_json, encoding="utf-8"))
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    rz = np.load(ref_npz, allow_pickle=False)

    saknade = [k for k in ("q_ref", "v_ref", "cykel_s") if k not in rz]
    if saknade:
        return {"art": art, "ref_npz": ref_npz, "godkand": False, "gron_alla": False, "gron_hus_alla": False,
                "fel": [f"Saknar nycklar {saknade} i {ref_npz}"], "hastigheter": {}}

    q_tab = rz["q_ref"].astype(np.float64)
    v_ref = float(rz["v_ref"])
    cykel_s = float(rz["cykel_s"])
    root_z_rel = rz["root_z_rel"].astype(np.float64) if "root_z_rel" in rz.files else None

    if (
        q_tab.ndim != 2
        or q_tab.shape[0] < 4
        or q_tab.shape[1] != m.nu
        or not np.all(np.isfinite(q_tab))
        or not _ar_andligt(v_ref)
        or not _ar_andligt(cykel_s)
        or cykel_s <= 0.1
        or (root_z_rel is not None and (root_z_rel.ndim != 1 or root_z_rel.shape[0] != q_tab.shape[0] or not np.all(np.isfinite(root_z_rel))))
    ):
        return {
            "art": art, "ref_npz": ref_npz, "godkand": False, "gron_alla": False, "gron_hus_alla": False,
            "v_ref_m_s": v_ref if _ar_andligt(v_ref) else 0.0,
            "cykel_s": cykel_s if _ar_andligt(cykel_s) else 0.0,
            "fel": [f"Ogiltiga eller icke-ändliga data (NaN/Inf/fel form {q_tab.shape} vs nu={m.nu})"],
            "hastigheter": {},
        }

    hoft_m = float(map_doc["hoft_m"])
    backen_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "backen")
    huvud_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "huvud_site")
    spets_ids, hal_ids = _bygg_fotgrupper(m, map_doc)
    all_fids = np.concatenate([spets_ids, hal_ids])

    # Neutral startpose kalibrerad till z_fot = 0 (exakt identisk med DinoPlaygroundEnv._init_q)
    if m.nkey > 0:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    act_namn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(m.nu)]
    for i, nm in enumerate(act_namn):
        if not nm.startswith(("act_bak_", "act_fram_")):
            d.qpos[7 + i] = 0.0
    mujoco.mj_forward(m, d)
    fot_sites = map_doc["fot_sites"]
    all_fot_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]
    if str(map_doc.get("art", art)) == "Edmontosaurus":
        fram_ids = [fid for s, fid in zip(fot_sites, all_fot_ids) if s.startswith("fram_") and s.endswith("_spets")]
        bak_ids = [fid for s, fid in zip(fot_sites, all_fot_ids) if s.startswith("bak_") and s.endswith("_spets")]
        if fram_ids and bak_ids:
            xf = float(np.mean([d.site_xpos[i, 0] for i in fram_ids]))
            zf = float(np.mean([d.site_xpos[i, 2] for i in fram_ids]))
            xb = float(np.mean([d.site_xpos[i, 0] for i in bak_ids]))
            zb = float(np.mean([d.site_xpos[i, 2] for i in bak_ids]))
            dx_fb = xf - xb
            if abs(dx_fb) > 0.2:
                pitch0 = math.atan2(zf - zb, dx_fb)
                d.qpos[3:7] = [math.cos(0.5 * pitch0), 0.0, math.sin(0.5 * pitch0), 0.0]
                mujoco.mj_forward(m, d)
    z0 = min(float(d.site_xpos[i, 2]) for i in all_fot_ids)
    d.qpos[2] -= z0
    mujoco.mj_forward(m, d)
    q0 = d.qpos.astype(np.float32).astype(np.float64)
    q0[3:7] = [1.0, 0.0, 0.0, 0.0]
    orig_pose = d.qpos[7:].copy()
    huv_z_ref = float(d.site_xpos[huvud_id, 2]) if huvud_id >= 0 else float(d.xpos[backen_id, 2])

    q_mean = q_tab.mean(axis=0)
    jamnhet = mata_jamnhet(q_tab, cykel_s)
    jamnhet_ovre = mata_jamnhet_ovre(q_tab, cykel_s, act_namn)

    if v_min is None or v_max is None:
        if art in ART_FARTER:
            v_min_def, v_max_def = ART_FARTER[art]
        else:
            v_min_def = max(0.5, round(0.5 * v_ref, 2))
            v_max_def = max(v_ref, round(1.15 * v_ref, 2))
        v_min = v_min_def if v_min is None else float(v_min)
        v_max = v_max_def if v_max is None else float(v_max)
    v_mid = 0.5 * (v_min + v_max)

    v_map = [("v_min", v_min), ("v_mid", v_mid), ("v_ref", v_ref), ("v_max", v_max)]
    halv_ruta = 0.5 / max(1, int(q_tab.shape[0]))
    offsets = [0.0, halv_ruta] if med_halvruta else [0.0]

    hastigheter: Dict[str, Dict[str, Any]] = {}
    for nam, vm in v_map:
        for off in offsets:
            key = nam if off == 0.0 else f"{nam}_halv"
            hastigheter[key] = _mata_hastighet(
                m, d, spets_ids, hal_ids, backen_id, huvud_id,
                hoft_m, huv_z_ref, q0, orig_pose, q_tab, q_mean,
                v_ref, cykel_s, vm, root_z_rel, fas_offset=off,
            )

    fel: List[str] = []
    if not jamnhet["ok"]:
        fel.append(f"ledhopp {jamnhet['max_rad_s']:.1f} rad/s > {JAMNHET_MAX_RAD_S} rad/s (ruta {jamnhet['ruta']}, led {jamnhet['led']})")
    if not jamnhet_ovre["ok"]:
        fel.append(
            f"överkroppsryck {jamnhet_ovre['max_rad_s']:.2f} rad/s > {JAMNHET_OVRE_MAX_RAD_S} rad/s "
            f"(ruta {jamnhet_ovre['ruta']}, {jamnhet_ovre['led_namn']})"
        )
    if not (v_ref >= MIN_FORLAGE_FART_M_S):
        fel.append(f"fart v_ref={v_ref:.2f} m/s (<{MIN_FORLAGE_FART_M_S})")

    for key, r in hastigheter.items():
        if not r["gron_glid"]:
            max_p90 = max(f["glid_p90_m_s"] for f in r["fot"])
            fel.append(f"{key}: fotglid p90={max_p90:.3f} m/s (>{GLID_MAX_M_S})")
        if not r["gron_sjunk"]:
            fel.append(f"{key}: fot under marken z_min={100*r['z_min_global_m']:+.2f} cm (<{-100*r['kontakt_m']:+.2f} cm)")
        if not r["gron_stod"]:
            min_stod = min(f["stod_andel"] for f in r["fot"])
            fel.append(f"{key}: stödandel={100*min_stod:.1f}% (<{100*STOD_MIN_ANDEL:.0f}%)")
        for ef in r["extra_fel"]:
            fel.append(f"{key} [extra]: {ef}")

    gron_hus_alla = bool(jamnhet["ok"] and all(r["gron_hus"] for r in hastigheter.values()))
    gron_alla = bool(
        gron_hus_alla
        and jamnhet_ovre["ok"]
        and (v_ref >= MIN_FORLAGE_FART_M_S)
        and all(r["gron_extra"] for r in hastigheter.values())
    )

    vref_res = hastigheter["v_ref"]
    max_p90_alla = max(f["glid_p90_m_s"] for r in hastigheter.values() for f in r["fot"])
    min_z_alla = min(r["z_min_global_m"] for r in hastigheter.values())
    min_stod_alla = min(f["stod_andel"] for r in hastigheter.values() for f in r["fot"])

    return {
        "art": art,
        "ref_npz": os.path.abspath(ref_npz),
        "godkand": gron_alla,
        "gron_alla": gron_alla,
        "gron_hus_alla": gron_hus_alla,
        "v_ref_m_s": round(v_ref, 4),
        "cykel_s": round(cykel_s, 3),
        "hoft_m": round(hoft_m, 4),
        "v_min": v_min,
        "v_mid": v_mid,
        "v_max": v_max,
        "har_root_z_rel": root_z_rel is not None,
        "granser": {
            "glid_max_m_s": GLID_MAX_M_S,
            "glid_mm_per_ruta_vid_60fps": GLID_MM_PER_RUTA,
            "kontakt_andel_av_hoft": KONTAKT_ANDEL,
            "stod_min_andel": STOD_MIN_ANDEL,
            "jamnhet_max_rad_s": JAMNHET_MAX_RAD_S,
            "jamnhet_ovre_max_rad_s": JAMNHET_OVRE_MAX_RAD_S,
            "skala_interpolera": 1.0,
        },
        "jamnhet": jamnhet,
        "jamnhet_ovre": jamnhet_ovre,
        "fotglid_p90_max_m_s": round(max_p90_alla, 5),
        "fotglid_m_s": round(max_p90_alla, 5),
        "min_fot_z_m": round(min_z_alla, 5),
        "min_stod_andel": round(min_stod_alla, 5),
        "max_pitch_grad": vref_res["max_pitch_grad"],
        "huvud_pct": vref_res["huvud_pct"],
        "max_led_overtramp_grad": max(r["max_led_overtramp_grad"] for r in hastigheter.values()),
        "max_ledhast_rad_s": jamnhet["max_rad_s"],
        "effekt_kw": vref_res["effekt_kw"],
        "max_effekt_kw": vref_res["max_effekt_kw"],
        "hastigheter": hastigheter,
        "fel": fel,
    }


def krava_gron_forlaga(art: str, mappning_json: str, xml_path: str, ref_npz: str) -> Dict[str, Any]:
    """Hård spärr FÖRE träning: returnerar resultatet om GRÖN i alla 8 provlägen + extra, annars PermissionError."""
    res = kontrollera_forlaga(art, mappning_json, xml_path, ref_npz)
    if not res["godkand"]:
        raise PermissionError(
            f"STOPP_FORLAGESPARR (Alt 4233): Förlagan för {art} ({ref_npz}) är RÖD — träning VÄGRAS: "
            + "; ".join(res.get("fel", ["okänt fel"])[:6])
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", required=True)
    ap.add_argument("--mappning", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--v-min", type=float, default=None)
    ap.add_argument("--v-max", type=float, default=None)
    ap.add_argument("--json-ut", default="")
    args = ap.parse_args()
    res = kontrollera_forlaga(args.art, args.mappning, args.xml, args.ref, v_min=args.v_min, v_max=args.v_max)
    if args.json_ut:
        json.dump(res, open(args.json_ut, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    dom = "GRÖN (GODKÄND)" if res["godkand"] else "RÖD (UNDERKÄND)"
    print(
        f"FORLAGE_KOLL [{res['art']}]: {dom} | hus={res['gron_hus_alla']} | "
        f"v_ref={res.get('v_ref_m_s', 0):.2f} m/s | p90_max={res.get('fotglid_p90_max_m_s', 99):.3f} m/s | "
        f"min_z={100*res.get('min_fot_z_m', -99):+.2f} cm | min_stod={100*res.get('min_stod_andel', 0):.1f}% | "
        f"jamnhet={res.get('max_ledhast_rad_s', 99):.2f} rad/s"
        + ("" if res["godkand"] else " | FEL: " + "; ".join(res["fel"][:4])),
        flush=True,
    )
    sys.exit(0 if res["godkand"] else 2)


if __name__ == "__main__":
    main()
