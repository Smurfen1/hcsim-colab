#!/usr/bin/env python3
"""Alt 6965 (Rorelser): Universell kärnmodul för 100 % realistisk Colab-gångträning
på alla Hell Creek-varelser och alla hastigheter (efter Astra 6.3:s ritning 2026-12-28).

Innehåller:
  - De 6 kroppsklasserna & deklarativ laddning av `gang_profil.toml`
  - De 5 universella skalningslagarna (Froude-tal, Alexander-cykeltid, separat
    fram-/baklyft, mass-skalad markkontakt solref, levande motfas-svansvåg)
  - Grind 0: 5-sekunders automatisk startkontroll före Google Colab
  - Grind 1: Inbyggd 5-farts mini-fartstege vid 25 / 50 / 75 % med trafikljus & auto-stopp
  - Grind 2: Multifarts slutval över snapshots + exportparitet (inkl. UV-normalsvetsning)
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import tomllib
from typing import Any

import mujoco
import numpy as np

G_ACC = 9.81

# ============================================================================
# 1. DE 6 KROPPSKLASSERNA (Astra 6.3 Alt 6965)
# ============================================================================
KROPPSKLASSER: dict[str, dict[str, Any]] = {
    "tung_fyrbent_elefantgang": {
        "ar_fyrbent": True,
        "elefant_fas": True,
        "tillat_flygfas_fr": None,  # Aldrig (0,00 % på alla farter)
        "fottyp": "halv_digitigrad_kudde",
        "skritt_duty_min": 0.68,
        "skritt_duty_max": 0.84,
        "rask_duty_min": 0.54,
        "rask_duty_max": 0.74,
        "min_4f_skritt_pct": 8.0,
        "min_3f_skritt_pct": 80.0,
        "max_1f_skritt_pct": 0.0,
        "max_0f_pct": 0.0,
        "max_tot_bw_skritt": 1.75,
        "max_fot_bw_skritt": 0.85,
        "max_tot_bw_rask": 2.15,
        "max_fot_bw_rask": 1.10,
    },
    "medeltung_fyrbent": {
        "ar_fyrbent": True,
        "elefant_fas": True,
        "tillat_flygfas_fr": 0.65,
        "fottyp": "digitigrad",
        "skritt_duty_min": 0.64,
        "skritt_duty_max": 0.82,
        "rask_duty_min": 0.48,
        "rask_duty_max": 0.68,
        "min_4f_skritt_pct": 4.0,
        "min_3f_skritt_pct": 65.0,
        "max_1f_skritt_pct": 2.0,
        "max_0f_pct": 0.0,
        "max_tot_bw_skritt": 1.85,
        "max_fot_bw_skritt": 0.95,
        "max_tot_bw_rask": 2.35,
        "max_fot_bw_rask": 1.25,
    },
    "tvabent_rovdjur": {
        "ar_fyrbent": False,
        "elefant_fas": False,
        "tillat_flygfas_fr": 0.55,  # Ej T. rex > 6 ton (overridas av massa_kg >= 6000 -> None)
        "fottyp": "digitigrad_3ta",
        "skritt_duty_min": 0.56,
        "skritt_duty_max": 0.74,
        "rask_duty_min": 0.48,
        "rask_duty_max": 0.64,
        "min_4f_skritt_pct": 0.0,
        "min_3f_skritt_pct": 0.0,
        "max_1f_skritt_pct": 100.0,
        "max_0f_pct": 0.0,
        "max_tot_bw_skritt": 1.90,
        "max_fot_bw_skritt": 1.65,
        "max_tot_bw_rask": 2.40,
        "max_fot_bw_rask": 2.10,
    },
    "tvabent_vaxtatare": {
        "ar_fyrbent": False,
        "elefant_fas": False,
        "tillat_flygfas_fr": 0.50,
        "fottyp": "digitigrad",
        "skritt_duty_min": 0.54,
        "skritt_duty_max": 0.72,
        "rask_duty_min": 0.42,
        "rask_duty_max": 0.62,
        "min_4f_skritt_pct": 0.0,
        "min_3f_skritt_pct": 0.0,
        "max_1f_skritt_pct": 100.0,
        "max_0f_pct": 0.0,
        "max_tot_bw_skritt": 1.95,
        "max_fot_bw_skritt": 1.70,
        "max_tot_bw_rask": 2.60,
        "max_fot_bw_rask": 2.20,
    },
    "lag_reptil_krokodil": {
        "ar_fyrbent": True,
        "elefant_fas": True,
        "tillat_flygfas_fr": None,
        "fottyp": "plantigrad",
        "skritt_duty_min": 0.70,
        "skritt_duty_max": 0.88,
        "rask_duty_min": 0.58,
        "rask_duty_max": 0.78,
        "min_4f_skritt_pct": 12.0,
        "min_3f_skritt_pct": 85.0,
        "max_1f_skritt_pct": 0.0,
        "max_0f_pct": 0.0,
        "max_tot_bw_skritt": 1.50,
        "max_fot_bw_skritt": 0.75,
        "max_tot_bw_rask": 1.90,
        "max_fot_bw_rask": 0.95,
    },
    "ungdjur": {
        "ar_fyrbent": None,  # Ärv från `ungdjur_basklass` i profilen
        "elefant_fas": None,
        "tillat_flygfas_fr": 0.55,
        "fottyp": "skalad",
        "skritt_duty_min": 0.58,
        "skritt_duty_max": 0.82,
        "rask_duty_min": 0.45,
        "rask_duty_max": 0.68,
        "min_4f_skritt_pct": 4.0,
        "min_3f_skritt_pct": 65.0,
        "max_1f_skritt_pct": 2.0,
        "max_0f_pct": 0.0,
        "max_tot_bw_skritt": 1.90,
        "max_fot_bw_skritt": 1.00,
        "max_tot_bw_rask": 2.40,
        "max_fot_bw_rask": 1.40,
    },
}


# ============================================================================
# 2. DE 5 UNIVERSELLA SKALNINGSLAGARNA
# ============================================================================
def froude_till_fart(fr: float, hoft_hojd_m: float) -> float:
    return math.sqrt(max(0.0, float(fr)) * G_ACC * max(0.05, float(hoft_hojd_m)))


def fart_till_froude(v_ms: float, hoft_hojd_m: float) -> float:
    return (float(v_ms) ** 2) / (G_ACC * max(0.05, float(hoft_hojd_m)))


def alexander_cykeltid(fr: float, hoft_hojd_m: float) -> float:
    """T_cykel(Fr, h) = 1.70 * sqrt(h / g) * max(Fr, 0.03)^(-0.20) -> ~1,75 s Edmo, ~1,39 s Tric, ~0,75 s Orodro."""
    return 1.70 * math.sqrt(max(0.05, float(hoft_hojd_m)) / G_ACC) * (max(float(fr), 0.03) ** -0.20)


def berakna_svinglyft_fram_bak(benlangd_fram_m: float, benlangd_bak_m: float) -> tuple[float, float]:
    """z_lyft,fram = clamp(0.085*L_f, 0.04, 0.20), z_lyft,bak = clamp(0.085*L_b, 0.04, 0.24)."""
    zf = max(0.04, min(0.20, 0.085 * float(benlangd_fram_m))) if benlangd_fram_m > 0.0 else 0.0
    zb = max(0.04, min(0.24, 0.085 * float(benlangd_bak_m)))
    return round(zf, 4), round(zb, 4)


def berakna_solref_tid(massa_kg: float) -> tuple[float, float]:
    """t_solref = clamp(0.006 * (m/1000)^0.25, 0.004, 0.014), zeta = 1.20."""
    t_s = max(0.004, min(0.014, 0.006 * (max(1.0, float(massa_kg)) / 1000.0) ** 0.25))
    return round(t_s, 5), 1.20


def berakna_mal_duty(fr: float, ar_fyrbent: bool) -> float:
    """Kontinuerlig Froude-beroende målduty per enskild fot."""
    fr_c = max(0.0, float(fr))
    if ar_fyrbent:
        if fr_c <= 0.002:
            return 1.00
        if fr_c <= 0.02:
            u = (fr_c - 0.002) / 0.018
            return 0.88 - 0.06 * u
        if fr_c <= 0.08:
            u = (fr_c - 0.02) / 0.06
            return 0.82 - 0.08 * u
        if fr_c <= 0.20:
            u = (fr_c - 0.08) / 0.12
            return 0.74 - 0.10 * u
        u = min(1.0, (fr_c - 0.20) / 0.25)
        return 0.64 - 0.08 * u
    # Tvåbent
    if fr_c <= 0.002:
        return 1.00
    if fr_c <= 0.08:
        return 0.68 - 0.06 * (fr_c / 0.08)
    u = min(1.0, (fr_c - 0.08) / 0.42)
    return 0.62 - 0.10 * u


def las_gang_profil(profil_path: str | pathlib.Path) -> dict[str, Any]:
    """Läser och kompletterar `gang_profil.toml` med härledda universella skalningsparametrar."""
    p = pathlib.Path(profil_path).resolve()
    raw = tomllib.loads(p.read_text(encoding="utf-8"))
    art = raw["art"]
    klass_nm = str(art["kroppsklass"])
    if klass_nm not in KROPPSKLASSER:
        raise ValueError(f"Okänd kroppsklass '{klass_nm}'. Giltiga: {sorted(KROPPSKLASSER)}")
    klass = dict(KROPPSKLASSER[klass_nm])
    if klass_nm == "ungdjur":
        bas_nm = str(art.get("ungdjur_basklass", "tung_fyrbent_elefantgang"))
        bas = KROPPSKLASSER[bas_nm]
        klass["ar_fyrbent"] = bas["ar_fyrbent"]
        klass["elefant_fas"] = bas["elefant_fas"]

    m = raw["auto_uppmatt_ur_glb"]
    h = float(m["hoft_hojd_m"])
    massa = float(m["massa_kg"])
    if klass_nm == "tvabent_rovdjur" and massa >= 6000.0:
        klass["tillat_flygfas_fr"] = None  # T. rex > 6 t har 0 % svävfas

    fs = raw.get("fartspann", {})
    fr_kryp = float(fs.get("fr_kryp", 0.015))
    fr_skritt = float(fs.get("fr_skritt", 0.045))
    fr_rask = float(fs.get("fr_rask", 0.14))
    fr_max = float(fs.get("fr_max", 0.28))

    v_kryp = froude_till_fart(fr_kryp, h)
    v_skritt = froude_till_fart(fr_skritt, h)
    v_rask = froude_till_fart(fr_rask, h)
    v_max = froude_till_fart(fr_max, h)

    zf, zb = berakna_svinglyft_fram_bak(float(m.get("benlangd_fram_m", 0.0)), float(m["benlangd_bak_m"]))
    t_solref, zeta_solref = berakna_solref_tid(massa)
    tr_sec = raw.get("traning", {})
    if "solref_t" in tr_sec:
        t_solref = float(tr_sec["solref_t"])
    if "solref_zeta" in tr_sec:
        zeta_solref = float(tr_sec["solref_zeta"])
    cykel_skritt = alexander_cykeltid(fr_skritt, h)
    cykel_rask = alexander_cykeltid(fr_rask, h)

    raw["_profil_path"] = str(p)
    raw["_profil_dir"] = str(p.parent)
    raw["_klass"] = klass
    raw["_harlett"] = {
        "ar_fyrbent": bool(klass["ar_fyrbent"]),
        "elefant_fas": bool(klass["elefant_fas"]),
        "v_kryp": round(v_kryp, 4),
        "v_skritt": round(v_skritt, 4),
        "v_rask": round(v_rask, 4),
        "v_max": round(v_max, 4),
        "cykel_skritt_s": round(cykel_skritt, 4),
        "cykel_rask_s": round(cykel_rask, 4),
        "z_lyft_fram_m": zf,
        "z_lyft_bak_m": zb,
        "solref_t": t_solref,
        "solref_zeta": zeta_solref,
        "duty_skritt": round(berakna_mal_duty(fr_skritt, bool(klass["ar_fyrbent"])), 4),
        "duty_rask": round(berakna_mal_duty(fr_rask, bool(klass["ar_fyrbent"])), 4),
    }
    return raw


def _resolve_path(profil: dict[str, Any], rel_or_abs: str, repo_root: pathlib.Path | None = None) -> pathlib.Path:
    p = pathlib.Path(rel_or_abs)
    if p.is_absolute():
        return p
    cand1 = pathlib.Path(profil["_profil_dir"]) / p
    if cand1.exists():
        return cand1
    if repo_root is not None:
        cand2 = repo_root / p
        if cand2.exists():
            return cand2
    return cand1


# ============================================================================
# 2B. GEMENSAM FOT- OCH TÅKONTAKTMÄTNING (ALT 7356 / CODEX 4562-4564)
# ============================================================================
def validera_andliga_varden(obj: Any, namn: str = "data") -> None:
    """Kastar RuntimeError omedelbart om något numeriskt värde i pytree/array/float är NaN eller Inf."""
    if obj is None or isinstance(obj, (str, bytes, bool)):
        return
    if isinstance(obj, (int, float, np.floating, np.integer)):
        if not math.isfinite(float(obj)):
            raise RuntimeError(f"STOPP ICKE-ÄNDLIGT TAL i {namn}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            validera_andliga_varden(v, f"{namn}[{k!r}]")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            validera_andliga_varden(v, f"{namn}[{i}]")
        return
    if hasattr(obj, "__dict__") and not hasattr(obj, "shape"):
        for k, v in vars(obj).items():
            validera_andliga_varden(v, f"{namn}.{k}")
        return
    try:
        arr = np.asarray(obj)
        if np.issubdtype(arr.dtype, np.number):
            if not bool(np.all(np.isfinite(arr))):
                n_bad = int(np.sum(~np.isfinite(arr)))
                raise RuntimeError(f"STOPP ICKE-ÄNDLIGT TAL i {namn}: {n_bad} icke-ändliga värden (shape={arr.shape})")
    except RuntimeError:
        raise
    except Exception:
        pass


def _samla_deltrad_kroppar(mj: mujoco.MjModel, rot_bid: int) -> set[int]:
    """Returnerar rotkroppen och samtliga dess barnkroppar (t.ex. bak_fot_V + bak_ta_V)."""
    if rot_bid < 0:
        return set()
    res = {int(rot_bid)}
    for b in range(int(mj.nbody)):
        cur = b
        while cur > 0 and cur != rot_bid:
            cur = int(mj.body_parentid[cur])
        if cur == rot_bid:
            res.add(int(b))
    return res


def bygg_fot_mark_karta(
    mj: mujoco.MjModel,
    ar_fyrbent: bool,
    krav_komplett: bool = False,
) -> dict[str, Any]:
    """Bygger namnbaserad fot+tå-kontaktkarta (aldrig hårdkodad sensorordning).

    Samlar alla bärande geometrier (contype > 0) i varje fots delträd (fot + tår)
    och kopplar dem mot <contact>-sensorer mot `mark_plan` med `data="force"`.
    """
    mark_gid = int(mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_GEOM, "mark_plan"))
    fot_namn = ["fram_H", "fram_V", "bak_H", "bak_V"] if ar_fyrbent else ["bak_V", "bak_H"]
    bw_n = float(np.sum(mj.body_mass)) * G_ACC
    if not math.isfinite(bw_n) or bw_n <= 0.0:
        raise RuntimeError(f"STOPP FOTKONTAKT: Ogiltig kroppstyngd bw_n={bw_n}")

    # Indexera alla <contact>-sensorer med force-data och geom-geom-matchning mot mark_plan
    geom_till_sensor_idx: dict[int, list[int]] = {}
    geom_till_sensor_namn: dict[int, list[str]] = {}
    s_contact = int(mujoco.mjtSensor.mjSENS_CONTACT)
    o_geom = int(mujoco.mjtObj.mjOBJ_GEOM)
    for sid in range(int(mj.nsensor)):
        if int(mj.sensor_type[sid]) != s_contact:
            continue
        if int(mj.sensor_objtype[sid]) != o_geom or int(mj.sensor_reftype[sid]) != o_geom:
            continue
        oid = int(mj.sensor_objid[sid])
        rid = int(mj.sensor_refid[sid])
        if oid == mark_gid:
            other_gid = rid
        elif rid == mark_gid:
            other_gid = oid
        else:
            continue
        dataspec = int(mj.sensor_intprm[sid, 0])
        reduce_mode = int(mj.sensor_intprm[sid, 1])
        if not (dataspec & (1 << 1)):  # force-bit krävs
            continue
        if reduce_mode == 3:  # netforce använder global ram (ej kompatibel med JAX-backend)
            continue
        # Räkna exakt slot-storlek och offset för normalkraft (force[0]) inom varje slot
        slot_sizes = [1, 3, 3, 1, 3, 3, 3, 3, 3]
        stride = sum(sz for bit, sz in enumerate(slot_sizes) if dataspec & (1 << bit))
        if stride <= 0:
            continue
        force_off = 1 if (dataspec & (1 << 0)) else 0
        adr = int(mj.sensor_adr[sid])
        dim = int(mj.sensor_dim[sid])
        if dim <= 0 or (dim % stride) != 0:
            continue
        idxs = [adr + k * stride + force_off for k in range(dim // stride)]
        geom_till_sensor_idx.setdefault(other_gid, []).extend(idxs)
        snm = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_SENSOR, sid) or f"sensor_{sid}"
        geom_till_sensor_namn.setdefault(other_gid, []).append(snm)

    geom_to_foot: dict[int, int] = {}
    geom_is_toe: dict[int, bool] = {}
    foot_body_ids: set[int] = set()
    per_fot_geoms: list[list[int]] = []
    per_fot_sensor_idx: list[list[int]] = []
    per_fot_sensor_namn: list[list[str]] = []
    saknade_geoms: list[str] = []

    for fi, fnm in enumerate(fot_namn):
        del_nm, sida = fnm.split("_")
        body_nm = f"{del_nm}_fot_{sida}"
        rot_bid = int(mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, body_nm))
        deltrad = _samla_deltrad_kroppar(mj, rot_bid)
        foot_body_ids.update(deltrad)
        g_list: list[int] = []
        s_idx_list: list[int] = []
        s_nm_list: list[str] = []
        for g in range(int(mj.ngeom)):
            bid = int(mj.geom_bodyid[g])
            if bid in deltrad and int(mj.geom_contype[g]) > 0:
                g_list.append(g)
                geom_to_foot[g] = fi
                geom_is_toe[g] = (bid != rot_bid)
                if g in geom_till_sensor_idx:
                    s_idx_list.extend(geom_till_sensor_idx[g])
                    s_nm_list.extend(geom_till_sensor_namn[g])
                else:
                    gnm = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
                    saknade_geoms.append(f"{fnm}:{gnm}")
        if not g_list:
            saknade_geoms.append(f"{fnm}:INGA_BARANDE_GEOMS")
        per_fot_geoms.append(g_list)
        per_fot_sensor_idx.append(s_idx_list)
        per_fot_sensor_namn.append(s_nm_list)

    komplett = (mark_gid >= 0) and (len(saknade_geoms) == 0) and all(len(x) > 0 for x in per_fot_sensor_idx)
    if krav_komplett and not komplett:
        raise RuntimeError(
            f"STOPP FOTKONTAKT-SENSORSPÄRR: Modell saknar kompletta mark-kontaktsensorer för fot+tår "
            f"(mark_gid={mark_gid}, saknade={saknade_geoms}) — ingen fallback till hårdkodad kanal eller 0,5 tillåten!"
        )

    # För tvåbenta är fot_namn=["bak_V", "bak_H"]; för fyrbenta samlas V- resp. H-sidan.
    v_idx: list[int] = []
    h_idx: list[int] = []
    for fnm, s_idxs in zip(fot_namn, per_fot_sensor_idx):
        if fnm.endswith("_V"):
            v_idx.extend(s_idxs)
        elif fnm.endswith("_H"):
            h_idx.extend(s_idxs)

    return {
        "mark_gid": mark_gid,
        "bw_n": bw_n,
        "fot_namn": fot_namn,
        "geom_to_foot": geom_to_foot,
        "geom_is_toe": geom_is_toe,
        "foot_body_ids": foot_body_ids,
        "per_fot_geoms": per_fot_geoms,
        "per_fot_sensor_idx": per_fot_sensor_idx,
        "per_fot_sensor_namn": per_fot_sensor_namn,
        "sensor_v_idx": np.array(v_idx, dtype=np.int32),
        "sensor_h_idx": np.array(h_idx, dtype=np.int32),
        "saknade_geoms": saknade_geoms,
        "komplett": komplett,
    }


def summera_cpu_mark_fotkrafter_bw(
    mj: mujoco.MjModel,
    d: mujoco.MjData,
    karta: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Summerar direkt CPU-MuJoCo normalkraft per fot (hela, dyna, tå) mot mark_plan i BW."""
    n_feet = len(karta["fot_namn"])
    mark_gid = int(karta["mark_gid"])
    geom_to_foot = karta["geom_to_foot"]
    geom_is_toe = karta["geom_is_toe"]
    bw_n = float(karta["bw_n"])
    f_hela = np.zeros(n_feet, dtype=np.float64)
    f_dyna = np.zeros(n_feet, dtype=np.float64)
    f_ta = np.zeros(n_feet, dtype=np.float64)
    c_vec = np.zeros(6, dtype=np.float64)
    for ci in range(int(d.ncon)):
        con = d.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        if g1 == mark_gid:
            other = g2
        elif g2 == mark_gid:
            other = g1
        else:
            continue
        fi = geom_to_foot.get(other, -1)
        if fi < 0:
            continue
        mujoco.mj_contactForce(mj, d, ci, c_vec)
        fn = float(c_vec[0])
        if not math.isfinite(fn):
            raise RuntimeError(f"STOPP ICKE-ÄNDLIG KONTAKTKRAFT i CPU-MuJoCo kontakt {ci}: {fn}")
        fn_bw = max(0.0, fn) / bw_n
        f_hela[fi] += fn_bw
        if geom_is_toe.get(other, False):
            f_ta[fi] += fn_bw
        else:
            f_dyna[fi] += fn_bw
    return f_hela, f_dyna, f_ta


def summera_sensor_fotkrafter_bw(sensordata: np.ndarray, karta: dict[str, Any]) -> np.ndarray:
    """Läser normalkrafter per fot (inkl. tår) ur namnbaserade <contact>-sensorer i BW."""
    sd = np.asarray(sensordata, dtype=np.float64)
    bw_n = float(karta["bw_n"])
    out = np.zeros(len(karta["fot_namn"]), dtype=np.float64)
    for fi, idxs in enumerate(karta["per_fot_sensor_idx"]):
        if not idxs:
            raise RuntimeError(f"STOPP FOTKONTAKT: Saknar sensorindex för fot {karta['fot_namn'][fi]}")
        vals = sd[np.asarray(idxs, dtype=np.int32)]
        if not bool(np.all(np.isfinite(vals))):
            raise RuntimeError(f"STOPP ICKE-ÄNDLIG SENSORKRAFT för fot {karta['fot_namn'][fi]}: {vals}")
        out[fi] = float(np.sum(np.maximum(0.0, vals))) / bw_n
    return out


def summera_warp_mark_fotkrafter_bw(
    mj: mujoco.MjModel,
    mjx_data: Any,
    karta: dict[str, Any],
    worldid: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Summerar direkt ur MuJoCo Warp lösardata för given worldid (dyna + tå) och verifierar mot qfrc_constraint[2]."""
    w = mjx_data._impl
    nacon = int(np.asarray(w.nacon)[0])
    c_geom = np.asarray(w.contact__geom)
    c_efc = np.asarray(w.contact__efc_address)
    c_wid = np.asarray(w.contact__worldid)
    c_dim = np.asarray(w.contact__dim)
    c_adh = np.asarray(w.contact__adhesion)
    efc_force = np.asarray(w.efc__force)
    nefc_arr = np.asarray(w.nefc)
    if efc_force.ndim == 2:
        f_vec = efc_force[worldid]
        nefc = int(nefc_arr[worldid])
        qz = float(np.asarray(mjx_data.qfrc_constraint)[worldid, 2])
    else:
        f_vec = efc_force
        nefc = int(nefc_arr)
        qz = float(np.asarray(mjx_data.qfrc_constraint)[2])
    if nacon >= c_geom.shape[0] or nefc >= f_vec.shape[0]:
        raise RuntimeError(f"STOPP WARP-ÖVERFLÖDE: nacon={nacon}/{c_geom.shape[0]}, nefc={nefc}/{f_vec.shape[0]}")

    n_feet = len(karta["fot_namn"])
    mark_gid = int(karta["mark_gid"])
    geom_to_foot = karta["geom_to_foot"]
    geom_is_toe = karta["geom_is_toe"]
    bw_n = float(karta["bw_n"])
    f_hela = np.zeros(n_feet, dtype=np.float64)
    f_dyna = np.zeros(n_feet, dtype=np.float64)
    f_ta = np.zeros(n_feet, dtype=np.float64)

    for ci in range(nacon):
        if int(c_wid[ci]) != worldid:
            continue
        adr = int(c_efc[ci, 0])
        if adr < 0:
            continue
        if int(c_dim[ci]) != 3:
            raise RuntimeError(f"STOPP WARP-KONTAKT: oväntad contact__dim={int(c_dim[ci])} (förväntade 3)")
        if adr + 4 > nefc:
            raise RuntimeError(f"STOPP WARP-KONTAKT: efc_address {adr}+4 > nefc {nefc}")
        g1, g2 = int(c_geom[ci, 0]), int(c_geom[ci, 1])
        if g1 == mark_gid:
            other = g2
        elif g2 == mark_gid:
            other = g1
        else:
            continue
        fi = geom_to_foot.get(other, -1)
        if fi < 0:
            gnm = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, other) or str(other)
            raise RuntimeError(f"STOPP WARP-KONTAKT: oväntad markkontakt med {gnm}")
        fn = float(np.sum(f_vec[adr : adr + 4])) - float(c_adh[ci])
        if not math.isfinite(fn) or fn < -1e-6:
            raise RuntimeError(f"STOPP WARP-KONTAKT: ogiltig normalkraft {fn}")
        fn_bw = max(0.0, fn) / bw_n
        f_hela[fi] += fn_bw
        if geom_is_toe.get(other, False):
            f_ta[fi] += fn_bw
        else:
            f_dyna[fi] += fn_bw
    qz_bw = qz / bw_n
    return f_hela, f_dyna, f_ta, qz_bw


def kor_forstart_fotlast_sparr(
    env,
    profil: dict[str, Any],
    krav_warp: bool = False,
) -> dict[str, Any]:
    """Obligatorisk förstartsspärr: verifierar fot+tå-belastning, 0 luftbonus och världsisolering i laddad miljö."""
    import jax
    import jax.numpy as jp

    mj = env.mj_model
    ar_fyr = bool(profil["_harlett"]["ar_fyrbent"])
    impl = str(getattr(env, "_mjx_impl", "jax")).lower()
    fel: list[str] = []
    if krav_warp and impl != "warp":
        fel.append(f"Förväntade mjx_impl='warp' på GPU, fick '{impl}'")
    karta = bygg_fot_mark_karta(mj, ar_fyrbent=ar_fyr, krav_komplett=False)
    if not karta["komplett"]:
        fel.append(f"Ofullständiga fot+tå-kontaktsensorer: saknade={karta['saknade_geoms']}")
        return {"godkand": False, "impl": impl, "fel": fel, "fall": [], "parallell": {}}

    # Stödprov gäller tvåbent balansträning (T. rex 7356 m.fl.)
    if ar_fyr:
        return {"godkand": len(fel) == 0, "impl": impl, "fel": fel, "fall": [], "parallell": {}}

    tol = 1e-5
    key = jax.random.PRNGKey(int(profil.get("traning", {}).get("seed", 73570)))
    st0 = jax.jit(env.reset)(key)
    step_jit = jax.jit(env.step)
    act0 = jp.zeros(env.action_size, dtype=jp.float32)

    q_base = np.asarray(env._init_q, dtype=np.float64)
    i_fv = int(mj.jnt_qposadr[mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, "bak_fot_V_pitch")])
    i_fh = int(mj.jnt_qposadr[mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, "bak_fot_H_pitch")])

    def _bygg_start(roll_r: float, lyft_z: float, fot_v: float):
        q = q_base.copy()
        q[2] += lyft_z
        q[3] = math.cos(0.5 * roll_r)
        q[4] = math.sin(0.5 * roll_r)
        q[i_fv] += fot_v
        q[i_fh] += fot_v
        d_ny = st0.data.replace(
            qpos=jp.array(q, dtype=jp.float32),
            qvel=jp.zeros_like(st0.data.qvel),
            ctrl=env._default_pose,
        )
        inf_ny = dict(st0.info)
        inf_ny["command"] = jp.zeros((3,), dtype=jp.float32)
        inf_ny["hold_start"] = jp.array(True)
        return st0.replace(data=d_ny, info=inf_ny)

    fall_spec = [
        ("neutral", 0.0, 0.0, 0.0),
        ("enbart_V", -0.06, 0.03, 0.0),
        ("enbart_H", 0.06, 0.03, 0.0),
        ("enbart_ta", 0.0, 0.04, 0.08),
        ("luft", 0.0, 0.20, 0.0),
    ]
    sett = [False, False, False, False]  # 0=inget, 1=V, 2=H, 3=båda
    sett_enbart_ta = False
    fall_log: list[dict[str, Any]] = []

    for etikett, r_val, z_val, v_val in fall_spec:
        start_st = _bygg_start(r_val, z_val, v_val)
        out = step_jit(start_st, act0)
        rew = float(out.reward)
        if not math.isfinite(rew) or not bool(np.all(np.isfinite(np.asarray(out.obs)))):
            fel.append(f"{etikett}: icke-ändlig reward/obs")
            continue
        f_sens = summera_sensor_fotkrafter_bw(np.asarray(out.data.sensordata), karta)
        fv_env, fh_env = env._las_fotlast_bw(out.data)
        fv_e, fh_e = float(fv_env), float(fh_env)
        if not (math.isfinite(fv_e) and math.isfinite(fh_e)):
            fel.append(f"{etikett}: icke-ändlig fotlast från env")
            continue
        if abs(fv_e - f_sens[0]) > tol or abs(fh_e - f_sens[1]) > tol:
            fel.append(f"{etikett}: env fotlast [{fv_e:.6f},{fh_e:.6f}] != sensor [{f_sens[0]:.6f},{f_sens[1]:.6f}]")

        sym_b = float(out.metrics.get("sparr/symmetri_bonus4", jp.float32(0.0)))
        stilla_v = float(out.metrics.get("sparr/stilla_r4", jp.float32(0.0)))
        post = {
            "fall": etikett,
            "roll": r_val,
            "lyft": z_val,
            "fot": v_val,
            "env_V_bw": round(fv_e, 6),
            "env_H_bw": round(fh_e, 6),
            "symmetri_bonus4": round(sym_b, 6),
            "stilla_r4": round(stilla_v, 6),
        }
        if impl == "warp":
            f_w, f_dyna, f_ta, qz_bw = summera_warp_mark_fotkrafter_bw(mj, out.data, karta, worldid=0)
            diff_v = abs(fv_e - f_w[0])
            diff_h = abs(fh_e - f_w[1])
            diff_qz = abs((f_w[0] + f_w[1]) - qz_bw)
            post.update({
                "warp_V_bw": round(float(f_w[0]), 6),
                "warp_H_bw": round(float(f_w[1]), 6),
                "warp_dyna": [round(float(f_dyna[0]), 6), round(float(f_dyna[1]), 6)],
                "warp_ta": [round(float(f_ta[0]), 6), round(float(f_ta[1]), 6)],
                "qfrc_z_bw": round(float(qz_bw), 6),
                "max_diff_bw": float(max(diff_v, diff_h, diff_qz)),
            })
            if diff_v > tol or diff_h > tol:
                fel.append(f"{etikett}: env fotlast [{fv_e:.6f},{fh_e:.6f}] != Warp [{f_w[0]:.6f},{f_w[1]:.6f}]")
            if diff_qz > tol:
                fel.append(f"{etikett}: Warp fotlastsumma {f_w[0]+f_w[1]:.6f} != qfrc_constraint[2] {qz_bw:.6f}")
            f_ref = f_w
            if float(f_ta[0] + f_ta[1]) > 0.02 and float(f_dyna[0] + f_dyna[1]) <= tol:
                sett_enbart_ta = True
        else:
            qz_bw = float(out.data.qfrc_constraint[2]) / float(karta["bw_n"])
            diff_qz = abs((fv_e + fh_e) - qz_bw)
            post["qfrc_z_bw"] = round(float(qz_bw), 6)
            post["max_diff_bw"] = float(diff_qz)
            if diff_qz > tol:
                fel.append(f"{etikett}: fotlastsumma {fv_e+fh_e:.6f} != qfrc_constraint[2] {qz_bw:.6f}")
            f_ref = f_sens

        stod_mask = int(f_ref[0] > 0.02) + 2 * int(f_ref[1] > 0.02)
        sett[stod_mask] = True
        if stod_mask == 0:
            if fv_e > tol or fh_e > tol:
                fel.append(f"{etikett}: positiv fotlast utan stöd ({fv_e:.6f}, {fh_e:.6f})")
            if sym_b > tol:
                fel.append(f"{etikett}: falsk symmetribonus i luften ({sym_b:.6f} > {tol})")
            if stilla_v > tol:
                fel.append(f"{etikett}: falsk balansbelöning i luften (stilla_r4={stilla_v:.6f} > {tol})")
        fall_log.append(post)

    if sett != [True, True, True, True]:
        fel.append(f"Ofullständig stödprovstäckning [inget,V,H,båda]={sett}")
    if impl == "warp" and not sett_enbart_ta:
        fel.append("Enbart-tå-stöd ej bekräftat i Warp-förstartsspärr")

    # Parallellvärldsprov: 2 samtidiga världar med motsatta stöd (värld 0 enbart V, värld 1 enbart H)
    # Skapa batch-tillstånd via jax.vmap(env.reset) (precis som Brax) så Warp behåller delade kontaktbuffertar!
    st_par0 = jax.jit(jax.vmap(env.reset))(jax.random.split(key, 2))
    q_v = q_base.copy()
    q_v[2] += 0.03
    q_v[3] = math.cos(-0.03)
    q_v[4] = math.sin(-0.03)
    q_h = q_base.copy()
    q_h[2] += 0.03
    q_h[3] = math.cos(0.03)
    q_h[4] = math.sin(0.03)
    d_par = st_par0.data.replace(
        qpos=jp.stack([jp.array(q_v, dtype=jp.float32), jp.array(q_h, dtype=jp.float32)], axis=0),
        qvel=jp.zeros_like(st_par0.data.qvel),
        ctrl=jp.stack([env._default_pose, env._default_pose], axis=0),
    )
    inf_par = dict(st_par0.info)
    inf_par["command"] = jp.zeros((2, 3), dtype=jp.float32)
    inf_par["hold_start"] = jp.array([True, True])
    st_par = st_par0.replace(data=d_par, info=inf_par)
    act_par = jp.zeros((2, env.action_size), dtype=jp.float32)
    out_par = jax.jit(jax.vmap(env.step))(st_par, act_par)
    sd_par = np.asarray(out_par.data.sensordata)
    f0 = summera_sensor_fotkrafter_bw(sd_par[0], karta)
    f1 = summera_sensor_fotkrafter_bw(sd_par[1], karta)
    parallell_log: dict[str, Any] = {
        "varld0_V_H": [round(float(f0[0]), 6), round(float(f0[1]), 6)],
        "varld1_V_H": [round(float(f1[0]), 6), round(float(f1[1]), 6)],
    }
    if not (f0[0] > 0.02 and f0[1] <= tol and f1[0] <= tol and f1[1] > 0.02):
        fel.append(f"Parallellvärld ihopblandning: w0={f0.tolist()} w1={f1.tolist()}")
    if impl == "warp":
        fw0, _, _, qz0 = summera_warp_mark_fotkrafter_bw(mj, out_par.data, karta, worldid=0)
        fw1, _, _, qz1 = summera_warp_mark_fotkrafter_bw(mj, out_par.data, karta, worldid=1)
        parallell_log["warp_w0_V_H"] = [round(float(fw0[0]), 6), round(float(fw0[1]), 6)]
        parallell_log["warp_w1_V_H"] = [round(float(fw1[0]), 6), round(float(fw1[1]), 6)]
        parallell_log["warp_w0_qfrc_z"] = round(float(qz0), 6)
        parallell_log["warp_w1_qfrc_z"] = round(float(qz1), 6)
        if abs(f0[0] - fw0[0]) > tol or abs(f0[1] - fw0[1]) > tol or abs((fw0[0] + fw0[1]) - qz0) > tol:
            fel.append(f"Parallell w0 avviker från Warp: sens={f0.tolist()} warp={fw0.tolist()} qz={qz0:.6f}")
        if abs(f1[0] - fw1[0]) > tol or abs(f1[1] - fw1[1]) > tol or abs((fw1[0] + fw1[1]) - qz1) > tol:
            fel.append(f"Parallell w1 avviker från Warp: sens={f1.tolist()} warp={fw1.tolist()} qz={qz1:.6f}")

    godkand = len(fel) == 0
    tag = "GRÖN" if godkand else "RÖD"
    print(
        f"  [FÖRSTART FOTLAST- & LUFTBONUSSPÄRR ({impl.upper()})] {tag} | "
        f"sett={sett} ta={sett_enbart_ta} w0={parallell_log['varld0_V_H']} w1={parallell_log['varld1_V_H']}",
        flush=True,
    )
    for f_txt in fel:
        print(f"    [FÖRSTART SPÄRRFEL] {f_txt}", flush=True)
    return {"godkand": godkand, "impl": impl, "fel": fel, "fall": fall_log, "parallell": parallell_log}


# ============================================================================
# 3. GRIND 0 — 5-SEKUNDERS AUTOMATISK STARTKONTROLL FÖRE COLAB
# ============================================================================
def kor_grind0_startkontroll(
    profil: dict[str, Any],
    env,
    repo_root: pathlib.Path | None = None,
    kor_jax_roktest: bool = True,
) -> dict[str, Any]:
    """Hård 5-sekunders förkontroll före GPU-start (Astra 6.3 Alt 6965 §4)."""
    import jax
    import jax.numpy as jp
    import alt6842_skyddsstandard as s6842

    art_nm = profil["art"]["namn"]
    m_auto = profil["auto_uppmatt_ur_glb"]
    anat = profil.get("anatomi_granser", {})
    harl = profil["_harlett"]
    fel: list[str] = []
    info: dict[str, Any] = {"art": art_nm}

    # 0.1 GLB SHA-256 (om angiven och filen finns på maskinen)
    glb_rel = profil["art"].get("glb", "")
    glb_sha_krav = str(m_auto.get("glb_sha256", "")).strip()
    glb_p = _resolve_path(profil, glb_rel, repo_root) if glb_rel else None
    if glb_p is not None and glb_p.is_file():
        glb_sha_nu = hashlib.sha256(glb_p.read_bytes()).hexdigest()
        info["glb_sha256"] = glb_sha_nu
        if glb_sha_krav and not glb_sha_nu.startswith(glb_sha_krav):
            fel.append(f"GLB SHA-256 avviker: {glb_sha_nu[:12]} != {glb_sha_krav[:12]}")
    else:
        info["glb_sha256"] = glb_sha_krav or "ej_lokal_pa_colab"

    # 0.2 Massa i XML mot profil (±1 %)
    mj = env.mj_model
    xml_massa = float(np.sum(mj.body_mass))
    prof_massa = float(m_auto["massa_kg"])
    info["xml_massa_kg"] = round(xml_massa, 1)
    if abs(xml_massa - prof_massa) / max(1.0, prof_massa) > 0.015:
        fel.append(f"XML massa {xml_massa:.1f} kg avviker >1,5% från profilens {prof_massa:.1f} kg")

    # 0.3 Alt 6842 #7 vikt-anpassad styvhet (kp_med / mgh)
    res_vikt = s6842.validera_vikt_anpassad_xml(env.xml_path)
    info["kp_med_per_mgh"] = res_vikt.get("kp_med_per_mgh")
    if not res_vikt["godkand"]:
        fel.append(res_vikt.get("fel", "Alt 6842 #7 misslyckades"))

    # 0.4 Samtliga bärande sulkapslar måste ha contype == krav_contype_sula (2) och rätt sullängd
    krav_ct = int(anat.get("krav_contype_sula", 2))
    max_sula_kvot = float(anat.get("max_sula_kvot_av_fot", 1.05))
    fot_geoms = (
        ["geom_fram_fot_H", "geom_fram_fot_V", "geom_bak_fot_H", "geom_bak_fot_V"]
        if harl["ar_fyrbent"]
        else ["geom_bak_fot_H", "geom_bak_fot_V"]
    )
    sul_info: dict[str, Any] = {}
    for gnm in fot_geoms:
        gid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_GEOM, gnm)
        if gid < 0:
            fel.append(f"Saknar bärande sulkapsel '{gnm}' i XML")
            continue
        ct = int(mj.geom_contype[gid])
        gtype = int(mj.geom_type[gid])
        gsz = mj.geom_size[gid]
        if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            sula_len = 2.0 * (float(gsz[1]) + float(gsz[0]))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            sula_len = 2.0 * float(gsz[0])
        else:
            sula_len = 2.0 * float(gsz[0])
        fot_ref = float(m_auto["fot_langd_fram_m"]) if "fram_" in gnm else float(m_auto["fot_langd_bak_m"])
        sul_info[gnm] = {"contype": ct, "len_m": round(sula_len, 4), "max_m": round(max_sula_kvot * fot_ref, 4)}
        if ct != krav_ct:
            fel.append(f"{gnm} har contype={ct} (krav {krav_ct} — risk för vristpinne/sulkrock!)")
        if sula_len > max_sula_kvot * fot_ref + 0.005:
            fel.append(f"{gnm} sullängd {sula_len:.3f} m > {max_sula_kvot:.2f} * fot ({fot_ref:.3f} m) — risk för hälsläp!")
    info["sulkapslar"] = sul_info

    # 0.5 Anatomisk bak-ankel-/metatarsusspärr mot Z-kollaps
    min_lut = float(anat.get("bak_metatarsus_min_lut_deg", 0.0))
    if min_lut > 0.0:
        max_bak_flex_tillaten = float(anat.get("bak_fot_max_flex_deg", 90.0 - min_lut))
        ankel_info = {}
        for side in ("H", "V"):
            jid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, f"bak_fot_{side}_pitch")
            if jid >= 0:
                lo_d = math.degrees(float(mj.jnt_range[jid, 0]))
                hi_d = math.degrees(float(mj.jnt_range[jid, 1]))
                ankel_info[f"bak_fot_{side}_pitch"] = [round(lo_d, 1), round(hi_d, 1)]
                if max(abs(lo_d), abs(hi_d)) > max_bak_flex_tillaten + 0.5:
                    fel.append(
                        f"bak_fot_{side}_pitch range [{lo_d:.1f}°, {hi_d:.1f}°] överskrider ankelspärr ±{max_bak_flex_tillaten:.1f}° "
                        f"(min lutning {min_lut:.1f}° mot Z-kollaps!)"
                    )
        info["ankel_range_deg"] = ankel_info

    # 0.6 Mass-skalad solref på mark och sulor
    t_sol_krav, z_sol_krav = harl["solref_t"], harl["solref_zeta"]
    mark_gid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_GEOM, "mark_plan")
    if mark_gid >= 0:
        sr = mj.geom_solref[mark_gid]
        info["mark_solref"] = [round(float(sr[0]), 5), round(float(sr[1]), 3)]
        if abs(float(sr[0]) - t_sol_krav) > 0.002:
            fel.append(f"mark_plan solref_t={sr[0]:.5f} != mass-skalad {t_sol_krav:.5f}")

    # 0.7 Stående 2,0 s neutralprov (alla fötter på z = 0,000 ± 0,005 m, 100 % stöd)
    d = mujoco.MjData(mj)
    d.qpos[:] = np.asarray(env._init_q, dtype=np.float64)
    d.qvel[:] = 0.0
    d.ctrl[:] = np.asarray(env._default_pose, dtype=np.float64)
    mujoco.mj_forward(mj, d)
    z0_f = []
    if getattr(env, "_har_fot_huvud_geom", False):
        for gid, hl, r in zip(env._fot_huvud_ids_np, np.asarray(env._fot_huvud_hl_jp), np.asarray(env._fot_huvud_r_jp)):
            z0_f.append(float(d.geom_xpos[gid, 2] - hl * abs(d.geom_xmat[gid].reshape(3, 3)[2, 2]) - r))
    else:
        for sid in np.asarray(env._foot_site_ids):
            z0_f.append(float(d.site_xpos[sid, 2]))
    info["start_fot_z_mm"] = [round(1000.0 * z, 2) for z in z0_f]
    if max(abs(z) for z in z0_f) > 0.008:
        fel.append(f"Startfötter ej på z=0 (±8 mm): {info['start_fot_z_mm']} mm")

    n_steg_2s = int(round(2.0 / float(mj.opt.timestep)))
    stod_ok_steg = 0
    for _ in range(n_steg_2s):
        d.ctrl[:] = np.asarray(env._default_pose, dtype=np.float64)
        mujoco.mj_step(mj, d)
        if getattr(env, "_har_fot_huvud_geom", False):
            zs = [
                float(d.geom_xpos[gid, 2] - hl * abs(d.geom_xmat[gid].reshape(3, 3)[2, 2]) - r)
                for gid, hl, r in zip(env._fot_huvud_ids_np, np.asarray(env._fot_huvud_hl_jp), np.asarray(env._fot_huvud_r_jp))
            ]
            if all(z <= 0.015 for z in zs):
                stod_ok_steg += 1
        else:
            stod_ok_steg += 1
    stod_2s_pct = 100.0 * stod_ok_steg / max(1, n_steg_2s)
    info["stand_2s_alla_fotter_pct"] = round(stod_2s_pct, 1)
    if stod_2s_pct < 95.0:
        fel.append(f"Stående 2 s tappade fotstöd ({stod_2s_pct:.1f}% < 95%)")
    if float(d.xpos[env._backen_id, 2]) < 0.85 * float(env._hoft_z_ref):
        fel.append(f"Stående 2 s sjönk kraftigt i höft ({d.xpos[env._backen_id, 2]:.3f} m vs {env._hoft_z_ref:.3f} m)")

    # 0.8 10-stegs JAX röktest (säkerställer positiv startgradient utan NaN/fall!)
    if kor_jax_roktest:
        reset_fn = jax.jit(env.reset)
        step_fn = jax.jit(env.step)
        st = reset_fn(jax.random.PRNGKey(6965))
        rews = []
        done_any = False
        act0 = jp.zeros(env.action_size, dtype=jp.float32)
        for _ in range(10):
            st = step_fn(st, act0)
            rews.append(float(st.reward))
            if float(st.done) > 0.5:
                done_any = True
        mean_r = float(np.mean(rews))
        info["jax_10steg_mean_rew"] = round(mean_r, 4)
        info["jax_10steg_done"] = done_any
        if done_any or not math.isfinite(mean_r) or mean_r <= 0.05:
            fel.append(f"JAX 10-stegs röktest underkänt: mean_rew={mean_r:.4f} (krav > 0.05), done={done_any}")

    # 0.9 Alt 7356 (CODEX 4562-4564): CPU-verifiering av fot+tå-kontaktsensorer mot direkt mj_contactForce och qfrc_constraint[2]
    tr_sec = profil.get("traning", {})
    krav_fotkontakt = any(
        bool(tr_sec.get(k, False))
        for k in ("alt7220_polering", "alt7247_v3_robust", "alt7251_r4_perfekt", "alt7268_r8_perfekt")
    )
    karta_g0 = bygg_fot_mark_karta(mj, ar_fyrbent=harl["ar_fyrbent"], krav_komplett=False)
    info["fotkontakt_komplett"] = bool(karta_g0["komplett"])
    if krav_fotkontakt and not karta_g0["komplett"]:
        fel.append(
            f"Fot+tå-kontaktsensorer ofullständiga i XML: saknade={karta_g0['saknade_geoms']}"
        )
    elif karta_g0["komplett"] and not harl["ar_fyrbent"]:
        d_c = mujoco.MjData(mj)
        q_c0 = np.asarray(env._init_q, dtype=np.float64)
        ctrl_c0 = np.asarray(env._default_pose, dtype=np.float64)
        i_fv_c = int(mj.jnt_qposadr[mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, "bak_fot_V_pitch")])
        i_fh_c = int(mj.jnt_qposadr[mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, "bak_fot_H_pitch")])
        cpu_max_diff = 0.0
        cpu_sett = [False, False, False, False]
        cpu_ta = False
        for etik, r_c, z_c, v_c in (
            ("neutral", 0.0, 0.0, 0.0),
            ("V", -0.04, 0.018, 0.0),
            ("H", 0.04, 0.018, 0.0),
            ("ta", 0.0, 0.04, 0.08),
            ("luft", 0.0, 0.20, 0.0),
        ):
            d_c.qpos[:] = q_c0
            d_c.qpos[2] += z_c
            d_c.qpos[3] = math.cos(0.5 * r_c)
            d_c.qpos[4] = math.sin(0.5 * r_c)
            d_c.qpos[i_fv_c] += v_c
            d_c.qpos[i_fh_c] += v_c
            d_c.qvel[:] = 0.0
            d_c.ctrl[:] = ctrl_c0
            mujoco.mj_step(mj, d_c)
            f_dir, f_dy, f_ta_v = summera_cpu_mark_fotkrafter_bw(mj, d_c, karta_g0)
            f_sns = summera_sensor_fotkrafter_bw(d_c.sensordata, karta_g0)
            qz_c = float(d_c.qfrc_constraint[2]) / float(karta_g0["bw_n"])
            d_err = float(max(abs(f_sns[0] - f_dir[0]), abs(f_sns[1] - f_dir[1]), abs((f_sns[0] + f_sns[1]) - qz_c)))
            cpu_max_diff = max(cpu_max_diff, d_err)
            if d_err > 1e-5:
                fel.append(
                    f"CPU fot+tå-sensor avviker vid {etik}: sens={f_sns.tolist()} dir={f_dir.tolist()} qz={qz_c:.6f} (err={d_err:.2e})"
                )
            st_m = int(f_dir[0] > 0.02) + 2 * int(f_dir[1] > 0.02)
            cpu_sett[st_m] = True
            if float(f_ta_v[0] + f_ta_v[1]) > 0.02 and float(f_dy[0] + f_dy[1]) <= 1e-5:
                cpu_ta = True
        info["cpu_fotkontakt_max_diff_bw"] = cpu_max_diff
        info["cpu_fotkontakt_sett"] = cpu_sett
        info["cpu_fotkontakt_enbart_ta"] = cpu_ta
        if cpu_sett != [True, True, True, True] or not cpu_ta:
            fel.append(f"CPU fot+tå-sensorprov ofullständig täckning: sett={cpu_sett}, ta={cpu_ta}")

    godkand = len(fel) == 0
    res = {"grind": "Grind_0_startkontroll", "godkand": godkand, "info": info, "fel": fel}
    tag = "GRÖN" if godkand else "RÖD"
    print(
        f"  [GRIND 0 STARTKONTROLL {art_nm}] {tag} | massa={info['xml_massa_kg']}kg "
        f"kp/mgh={info.get('kp_med_per_mgh')} stand2s={stod_2s_pct:.0f}% "
        f"jax10={info.get('jax_10steg_mean_rew')} solref={info.get('mark_solref')}",
        flush=True,
    )
    for f_txt in fel:
        print(f"    [GRIND 0 FEL] {f_txt}", flush=True)
    return res


# ============================================================================
# 4. GRIND 1 — INBYGGD 5-FARTS MINI-FARTSTEGE VID 25 / 50 / 75 % I COLAB
# ============================================================================
def _kor_cpu_fartstege_sekvens(
    env,
    inference_fn,
    profil: dict[str, Any],
    segment_schema: list[tuple[str, float, float, float]],
    seed: int = 6965,
) -> dict[str, Any]:
    """Kör en sammanhängande 500 Hz CPU-MuJoCo-fartstege med exakt samma styrning som eval/export."""
    import jax
    import jax.numpy as jp
    import pilot_playground_alt3716 as pp

    mj = env.mj_model
    d = mujoco.MjData(mj)
    d.qpos[:] = np.asarray(env._init_q, dtype=np.float64)
    d.qvel[:] = 0.0
    d.ctrl[:] = np.asarray(env._default_pose, dtype=np.float64)
    mujoco.mj_forward(mj, d)

    harl = profil["_harlett"]
    ar_fyr = harl["ar_fyrbent"]
    n_feet = 4 if ar_fyr else 2
    substeps = int(env.n_substeps)
    ctrl_dt = float(env.dt)
    sim_dt = float(mj.opt.timestep)
    mg_n = float(np.sum(mj.body_mass)) * G_ACC

    # Mappa samtliga bärande fot- OCH tåkapslar (hela delträdet!) -> fotindex för exakt 500 Hz kontaktkraft
    karta = bygg_fot_mark_karta(mj, ar_fyrbent=ar_fyr, krav_komplett=False)
    fot_namn = karta["fot_namn"]
    if getattr(env, "_har_fot_huvud_geom", False):
        fot_gids = list(map(int, env._fot_huvud_ids_np))
        fot_hl = np.asarray(env._fot_huvud_hl_jp, dtype=np.float64)
        fot_r = np.asarray(env._fot_huvud_r_jp, dtype=np.float64)
    else:
        fot_gids = []
        fot_hl = np.zeros(n_feet)
        fot_r = np.zeros(n_feet)
    geom_to_foot = karta["geom_to_foot"]
    foot_body_ids = karta["foot_body_ids"]
    nonfoot_bids = [bi for bi in range(1, mj.nbody) if bi not in foot_body_ids]

    svans_yaw_jids = [
        mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, nm)
        for nm in ("svans_rot_yaw", "svans_mitt_yaw", "svans_spets_yaw")
        if mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, nm) >= 0
    ]

    phase = np.asarray(env._base_phase, dtype=np.float64).copy()
    last_act = np.zeros(env.action_size, dtype=np.float64)
    rng = jax.random.PRNGKey(seed)
    target_yaw = 0.0
    prev_huv_yaw = 0.0
    prev_huv_pitch = float(getattr(env, "_huvud_pitch_ref_rad", 0.0))
    v_norm = max(0.5, float(getattr(env._config, "cmd_v_norm", env._config.v_max)))

    seg_res: dict[str, dict[str, Any]] = {}
    fallen = False
    t_tot = 0.0
    y0_start = float(d.xpos[env._backen_id, 1])

    for seg_namn, v_start_seg, v_slut_seg, dur_s in segment_schema:
        n_ctrl = max(1, int(round(dur_s / ctrl_dt)))
        v_list, pitch_list, nf_z_list, yaw_list, y_list, svans_list = [], [], [], [], [], []
        fz_per_fot = []
        z_sole_list = []
        stod_bool_list = []
        chatter_cnt = np.zeros(n_feet, dtype=np.int32)
        prev_c = np.ones(n_feet, dtype=bool)
        run_len = np.full(n_feet, 99, dtype=np.int32)

        for k in range(n_ctrl):
            u = k / max(1, n_ctrl - 1) if n_ctrl > 1 else 1.0
            v_cmd = v_start_seg + (v_slut_seg - v_start_seg) * (u * u * (3.0 - 2.0 * u))
            mat = d.xmat[env._backen_id].reshape(3, 3)
            grav = mat[2, :]
            linvel = mat.T @ d.qvel[:3]
            angvel = d.qvel[3:6]
            yaw_now = math.atan2(mat[1, 0], mat[0, 0])
            yaw_err = math.atan2(math.sin(yaw_now - target_yaw), math.cos(yaw_now - target_yaw))
            q_rel = d.qpos[7:] - np.asarray(env._default_pose, dtype=np.float64)
            qd = d.qvel[6:] * 0.2
            phase_obs = np.concatenate([np.sin(phase), np.cos(phase)])
            cmd_obs = np.array([v_cmd / v_norm, yaw_err, 0.0], dtype=np.float64)
            obs = np.clip(
                np.concatenate([grav, linvel * 0.5, angvel * 0.25, q_rel, qd, last_act, phase_obs, cmd_obs]),
                -10.0, 10.0,
            ).astype(np.float32)

            rng, k_act = jax.random.split(rng)
            act_raw, _ = inference_fn(jp.array(obs), k_act)
            act = np.clip(np.asarray(act_raw, dtype=np.float64), -1.0, 1.0)
            act_filt = 0.5 * act + 0.5 * last_act
            last_act = act_filt

            fas_01 = ((phase[0] + math.pi) / (2.0 * math.pi)) % 1.0
            _f_steg = bool(getattr(env._config, "alt6965_universell", False))
            q_base = np.asarray(
                pp.interpolera_q_ref(
                    fas_01, np.asarray(env._q_ref_tab), np.asarray(env._q_ref_mean),
                    np.asarray(env._orig_pose), abs(v_cmd), env._ref_v, np, ramp=1.0,
                    fart_steglangd=_f_steg,
                ),
                dtype=np.float64,
            ).copy()
            _hbi_g1 = int(getattr(env, "_hals_bas_idx", -1))
            _arm_g1 = getattr(env, "_arm_act_ids", None)
            if _hbi_g1 >= 0 and _arm_g1 is not None:
                _hl_g1 = float(getattr(env._config, "hals_lyft_rad", -0.040))
                _u_hl = max(0.0, min(1.0, (abs(v_cmd) - 0.02) / 0.26))
                q_base[_hbi_g1] += (_u_hl * _u_hl * (3.0 - 2.0 * _u_hl)) * _hl_g1
            scale_eff = np.asarray(env._act_scale, dtype=np.float64).copy()
            if _f_steg and ar_fyr:
                _v_span = max(0.5, float(profil["_harlett"]["v_max"]) - float(env._ref_v))
                _fast_u = max(0.0, min(1.0, (abs(v_cmd) - float(env._ref_v)) / _v_span))
                scale_eff = scale_eff * (1.0 + 0.45 * _fast_u)
            if _arm_g1 is not None and not ar_fyr:
                _arm_np = np.asarray(_arm_g1, dtype=int)
                _lugn_g1 = 1.0 - max(0.0, min(1.0, (abs(v_cmd) - 1.85) / 0.45))
                scale_eff[_arm_np] = scale_eff[_arm_np] + _lugn_g1 * (np.minimum(scale_eff[_arm_np], 0.050) - scale_eff[_arm_np])
            raw_ctrl, _, _, _ = pp.berakna_p0a_styrning(
                q_base, np.asarray(env._q_grav_ff_np, dtype=np.float64), act_filt, scale_eff,
                np.asarray(env._lowers, dtype=np.float64), np.asarray(env._uppers, dtype=np.float64),
                fas_01, 0.0, yaw_err, grav, v_cmd, env._p0a_idx, np, ar_fyrbent=ar_fyr,
                angvel_z=float(d.qvel[5]),
                yaw_lar_kp=float(getattr(env._config, "yaw_lar_kp", 0.0)),
                yaw_lar_kd=float(getattr(env._config, "yaw_lar_kd", 0.0)),
                yaw_lar_cos=float(getattr(env._config, "yaw_lar_cos", 0.0)),
                kake_marginal_rad=float(getattr(env._config, "kake_marginal_rad", 0.0)),
            )
            if env._alt6712_hals_stab and env._alt6712_meta.get("giltig", False):
                import alt6712_hals_regulator as _h6712
                _hm_p = d.xmat[env._alt6712_meta["huv_id"]].reshape(3, 3)
                _hp_ny = math.atan2(-_hm_p[2, 0], math.hypot(_hm_p[2, 1], _hm_p[2, 2]))
                _ps = len(env._alt6712_meta.get("pitch_ids", ())) > 0
                raw_ctrl, prev_huv_yaw = _h6712.korrigera(
                    raw_ctrl, d.xmat[env._alt6712_meta["brost_id"]], d.xmat[env._alt6712_meta["huv_id"]],
                    prev_huv_yaw, target_yaw, 0.0, 0.0, ctrl_dt,
                    np.asarray(env._lowers), np.asarray(env._uppers), env._alt6712_meta, xp=np,
                    kp_pitch=0.65 if _ps else 0.0, kd_pitch=0.28 if _ps else 0.0,
                    ff_pitch_brost=1.00 if _ps else 0.0, blend_pitch=0.88 if _ps else 0.0,
                    pitch_mal=float(env._huvud_pitch_ref_rad), prev_huv_pitch=prev_huv_pitch,
                )
                prev_huv_pitch = _hp_ny
            d.ctrl[:] = np.clip(raw_ctrl, np.asarray(env._lowers), np.asarray(env._uppers))

            for _ in range(substeps):
                mujoco.mj_step(mj, d)
                t_tot += sim_dt
                # 500 Hz mark-kontaktkrafter per fot INKLUSIVE SAMTLIGA TÅR (samma definition som träning)
                f_bw, _, _ = summera_cpu_mark_fotkrafter_bw(mj, d, karta)
                fz_per_fot.append(f_bw)
                c_now = f_bw > 0.02
                for fi in range(n_feet):
                    if c_now[fi] != prev_c[fi]:
                        if prev_c[fi] and run_len[fi] <= 10:  # <= 20 ms skrap!
                            chatter_cnt[fi] += 1
                        prev_c[fi] = c_now[fi]
                        run_len[fi] = 1
                    else:
                        run_len[fi] += 1
                stod_bool_list.append(c_now)

                if fot_gids:
                    zs = np.array([
                        max(0.0, float(d.geom_xpos[gid, 2] - hl * abs(d.geom_xmat[gid].reshape(3, 3)[2, 2]) - r))
                        for gid, hl, r in zip(fot_gids, fot_hl, fot_r)
                    ])
                else:
                    zs = np.array([max(0.0, float(d.site_xpos[sid, 2])) for sid in np.asarray(env._foot_site_ids)])
                z_sole_list.append(zs)

            mat2 = d.xmat[env._backen_id].reshape(3, 3)
            vx_now = float((mat2.T @ d.qvel[:3])[0])
            v_list.append(vx_now)
            pitch_list.append(abs(math.degrees(math.atan2(-float(mat2[2, 0]), math.hypot(float(mat2[2, 1]), float(mat2[2, 2]))))))
            yaw_list.append(math.degrees(math.atan2(mat2[1, 0], mat2[0, 0])))
            y_list.append(float(d.xpos[env._backen_id, 1]) - y0_start)
            if nonfoot_bids:
                nf_z_list.append(min(float(d.xpos[bi, 2]) for bi in nonfoot_bids))
            if svans_yaw_jids:
                svans_list.append([math.degrees(float(d.qpos[int(mj.jnt_qposadr[j])])) for j in svans_yaw_jids])
            if d.xpos[env._backen_id, 2] < 0.60 * float(env._hoft_z_ref) or mat2[2, 2] < 0.65:
                fallen = True
                break

            # Alt 7141: låt djuret ta naturliga bromssteg tills verklig fart sjunkit under 0,22 m/s!
            v_fas = max(abs(v_cmd), min(0.85, abs(vx_now))) if (v_slut_seg < 0.05 and abs(vx_now) > 0.22) else abs(v_cmd)
            if v_fas > 0.15:
                freq_scale = float(pp.berakna_fas_frekvensskala(v_fas, env._ref_v, np))
                freq = freq_scale / max(0.3, float(env._ref_cykel_s))
                phase = np.mod(phase + 2.0 * math.pi * ctrl_dt * freq + math.pi, 2.0 * math.pi) - math.pi
            else:
                phase = np.asarray(env._base_phase, dtype=np.float64).copy()

        fz_arr = np.array(fz_per_fot) if fz_per_fot else np.zeros((1, n_feet))
        st_arr = np.array(stod_bool_list) if stod_bool_list else np.ones((1, n_feet), dtype=bool)
        zs_arr = np.array(z_sole_list) if z_sole_list else np.zeros((1, n_feet))
        n_st = np.sum(st_arr, axis=1)
        duty_per_fot = [round(100.0 * float(np.mean(st_arr[:, i])), 1) for i in range(n_feet)]
        sv_arr = np.array(svans_list) if svans_list else np.zeros((1, 1))
        svans_yaw_amp = round(0.5 * float(np.max(np.ptp(sv_arr, axis=0))), 2) if sv_arr.size else 0.0

        seg_res[seg_namn] = {
            "v_mal": round(v_slut_seg, 3),
            "v_uppnadd": round(float(np.mean(v_list[len(v_list) // 3 :])) if v_list else 0.0, 3),
            "v_abs_slut": round(float(np.mean(np.abs(v_list[2 * len(v_list) // 3 :]))) if v_list else 0.0, 3),
            "max_pitch_deg": round(float(np.max(pitch_list[len(pitch_list) // 2 :])) if pitch_list else 0.0, 2),
            "nonfoot_zmin_cm": round(100.0 * float(np.min(nf_z_list)) if nf_z_list else 99.0, 1),
            "pct_alla_fotter": round(100.0 * float(np.mean(n_st == n_feet)), 1),
            "duty_per_fot_pct": duty_per_fot,
            "per_fot_duty_min": min(duty_per_fot),
            "per_fot_duty_max": max(duty_per_fot),
            "pct_4f": round(100.0 * float(np.mean(n_st == 4)), 2) if ar_fyr else 0.0,
            "pct_ge3f": round(100.0 * float(np.mean(n_st >= 3)), 2) if ar_fyr else 0.0,
            "pct_le1f": round(100.0 * float(np.mean(n_st <= 1)), 2),
            "pct_0f": round(100.0 * float(np.mean(n_st == 0)), 2),
            "max_tot_bw": round(float(np.max(np.sum(fz_arr, axis=1))), 2),
            "max_fot_bw": round(float(np.max(fz_arr)), 2),
            "fram_lyft_cm": round(100.0 * float(np.percentile(zs_arr[:, :2], 98)), 2) if ar_fyr else 0.0,
            "bak_lyft_cm": round(100.0 * float(np.percentile(zs_arr[:, 2:] if ar_fyr else zs_arr, 98)), 2),
            "chatter_tot": int(np.sum(chatter_cnt)),
            "yaw_drift_deg": round(float(np.max(np.abs(yaw_list))) if yaw_list else 0.0, 2),
            "sidodrift_cm": round(100.0 * float(np.max(np.abs(y_list))) if y_list else 0.0, 1),
            "svans_yaw_deg": svans_yaw_amp,
        }
        if fallen:
            break

    return {"fallen": fallen, "segment": seg_res}


def kor_grind1_mittkontroll(
    env,
    inference_fn,
    profil: dict[str, Any],
    progress_pct: int,
    auto_stopp: bool = True,
    tidigare_fall_antal: int = 0,
) -> dict[str, Any]:
    """Inbyggd 5-farts mini-fartstege (0 -> kryp -> skritt -> rask -> stopp) vid 25 / 50 / 75 %."""
    h = profil["_harlett"]
    kl = profil["_klass"]
    schema = [
        ("0_vila", 0.0, 0.0, 1.0),
        ("1_kryp", 0.0, h["v_kryp"], 2.5),
        ("2_skritt", h["v_kryp"], h["v_skritt"], 4.5),
        ("3_rask", h["v_skritt"], h["v_rask"], 4.0),
        ("4_stopp", h["v_rask"], 0.0, 2.5),
    ]
    raw = _kor_cpu_fartstege_sekvens(env, inference_fn, profil, schema, seed=6965 + progress_pct)
    s_sk = raw["segment"].get("2_skritt", {})
    s_rk = raw["segment"].get("3_rask", {})
    rask_kvot = round(s_rk.get("v_uppnadd", 0.0) / max(0.2, h["v_rask"]), 3) if s_rk else 0.0

    # Trafikljus på Astras 10 nyckelmått
    p0_fel: list[str] = []
    if raw["fallen"]:
        p0_fel.append("FÖLL i mini-fartstegen")
    if s_sk:
        if h["ar_fyrbent"] and s_sk["per_fot_duty_min"] < 100.0 * kl["skritt_duty_min"] - 10.0:
            p0_fel.append(f"skritt duty_min={s_sk['per_fot_duty_min']}% för låg")
        if h["ar_fyrbent"] and s_sk["pct_le1f"] > 15.0:
            p0_fel.append(f"skritt <=1f={s_sk['pct_le1f']}% (>15%)")
        if s_sk["pct_0f"] > kl["max_0f_pct"] + 2.0:
            p0_fel.append(f"skritt 0f={s_sk['pct_0f']}% svävfas")
        if s_sk["bak_lyft_cm"] < 3.0:
            p0_fel.append(f"bakfot klistrad i backen ({s_sk['bak_lyft_cm']} cm < 3 cm)")
        if s_sk["svans_yaw_deg"] < 0.5 and profil.get("overlinje_liv", {}).get("svans_yaw_deg", [0, 0])[0] >= 4.0:
            p0_fel.append(f"stel svans ({s_sk['svans_yaw_deg']}°)")

    fall_nu = bool(raw["fallen"])
    fall_i_rad = (int(tidigare_fall_antal) + 1) if fall_nu else 0
    status = "RÖD" if p0_fel else ("GRÖN" if rask_kvot >= 0.78 else "GUL")
    # Punkt 4 (REALISM realism-1905): obligatoriskt stopp vid upprepade fall (>=2 i rad) även utan något andra fel,
    # samt vid >=2 P0-fel från 50 % och framåt.
    stoppa_nu = bool(auto_stopp and ((fall_i_rad >= 2) or (progress_pct >= 50 and len(p0_fel) >= 2)))
    print(
        f"  [GRIND 1 MITTKONTROLL {progress_pct:2d}%] {status} | fallen={raw['fallen']} (fall_i_rad={fall_i_rad}) "
        f"skritt(v={s_sk.get('v_uppnadd',0):.2f}/{h['v_skritt']:.2f} duty={s_sk.get('duty_per_fot_pct')} "
        f"4f={s_sk.get('pct_4f',0):.1f}% >=3f={s_sk.get('pct_ge3f',0):.1f}% <=1f={s_sk.get('pct_le1f',0):.1f}% "
        f"0f={s_sk.get('pct_0f',0):.1f}% totBW={s_sk.get('max_tot_bw',0):.2f} fotBW={s_sk.get('max_fot_bw',0):.2f} "
        f"fram={s_sk.get('fram_lyft_cm',0):.1f}cm bak={s_sk.get('bak_lyft_cm',0):.1f}cm "
        f"yaw={s_sk.get('yaw_drift_deg',0):.1f}° sido={s_sk.get('sidodrift_cm',0):.0f}cm svans={s_sk.get('svans_yaw_deg',0):.1f}°) "
        f"| rask_kvot={rask_kvot:.2f} (v={s_rk.get('v_uppnadd',0):.2f}/{h['v_rask']:.2f})",
        flush=True,
    )
    if p0_fel:
        print(f"    [GRIND 1 P0-VARNINGAR] {'; '.join(p0_fel)} | auto_stopp={stoppa_nu}", flush=True)
    return {
        "progress_pct": progress_pct,
        "status": status,
        "fallen": fall_nu,
        "fall_i_rad": fall_i_rad,
        "p0_fel": p0_fel,
        "stoppa_nu": stoppa_nu,
        "rask_kvot": rask_kvot,
        "raw": raw,
    }


# ============================================================================
# 5. GRIND 2 — MULTIFARTS SLUTVAL & EXPORTPARITET (UV-NORMALSVETSNING)
# ============================================================================
def svetsa_uv_normaler_3d(pos_world: np.ndarray, nrm_world: np.ndarray, tol_mm: float = 0.25) -> tuple[np.ndarray, float]:
    """Svetsar hörnnormaler över alla UV-söm-dubletter i exakt samma 3D-position -> nrm_gap == 0.0000."""
    q = np.round(pos_world.astype(np.float64) / (tol_mm * 1e-3)).astype(np.int64)
    # Lexikografisk sortering grupperar alla exakt lika 3D-hörn i O(N log N) utan extra paket
    order = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
    qs = q[order]
    diff = np.any(qs[1:] != qs[:-1], axis=1)
    starts = np.concatenate(([0], np.nonzero(diff)[0] + 1, [len(order)]))
    nrm_out = nrm_world.astype(np.float64).copy()
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a > 1:
            idx = order[a:b]
            avg = np.sum(nrm_out[idx], axis=0)
            ln = float(np.linalg.norm(avg))
            if ln > 1e-8:
                nrm_out[idx] = avg / ln
    # Verifiera max normalglapp efter svetsning
    max_gap = 0.0
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a > 1:
            idx = order[a:b]
            g = float(np.max(np.linalg.norm(nrm_out[idx] - nrm_out[idx[0]], axis=1)))
            if g > max_gap:
                max_gap = g
    return nrm_out.astype(np.float32), round(max_gap, 6)


def kor_grind2_multifarts_cgrind(
    env,
    make_inf,
    kandidater: list[tuple[str, str]],
    profil: dict[str, Any],
) -> dict[str, Any]:
    """Utvärderar samtliga snapshots över alla 5 fartzoner och väljer bästa multifarts-snapshot."""
    import jax
    import pickle

    h = profil["_harlett"]
    kl = profil["_klass"]
    schema = [
        ("0_vila", 0.0, 0.0, 1.5),
        ("1_kryp", 0.0, h["v_kryp"], 3.5),
        ("2_skritt", h["v_kryp"], h["v_skritt"], 6.0),
        ("3_rask", h["v_skritt"], h["v_rask"], 5.0),
        ("4_lunk", h["v_rask"], h["v_max"], 4.0),
        ("5_stopp", h["v_max"], 0.0, 3.0),
    ]
    utfall: dict[str, Any] = {}
    for etikett, pkl_p in kandidater:
        if not pathlib.Path(pkl_p).is_file():
            continue
        with open(pkl_p, "rb") as f:
            params = pickle.load(f)
        inf = jax.jit(make_inf(params, deterministic=True))
        raw = _kor_cpu_fartstege_sekvens(env, inf, profil, schema, seed=69650)
        s2 = raw["segment"].get("2_skritt", {})
        s3 = raw["segment"].get("3_rask", {})
        s4 = raw["segment"].get("4_lunk", {})
        s5 = raw["segment"].get("5_stopp", {})

        # Alt 7141 (CODEX/REALISM 18:05): krav på återvunnen balans efter inbromsning (fart + bålvinkel + icke-fot)
        stopp_godkand = (
            (not raw["fallen"])
            and bool(s5)
            and (float(s5.get("v_abs_slut", 9.9)) <= 0.30)
            and (float(s5.get("max_pitch_deg", 99.0)) <= 22.0)
            and (float(s5.get("nonfoot_zmin_cm", -9.0)) >= 10.0)
        )

        # Beräkna objektiv multifarts-poäng (0..100) inkl. återvunnen balans efter bromsning
        poang = 0.0
        if not raw["fallen"] and s2 and s3:
            poang += 15.0
            dmin, dmax = s2["per_fot_duty_min"], s2["per_fot_duty_max"]
            poang += 12.0 * max(0.0, 1.0 - max(0.0, 100.0 * kl["skritt_duty_min"] - dmin) / 15.0)
            poang += 8.0 * max(0.0, 1.0 - max(0.0, dmax - 100.0 * kl["skritt_duty_max"]) / 15.0)
            poang += 10.0 * max(0.0, 1.0 - s2["pct_le1f"] / 5.0)
            poang += 10.0 * max(0.0, 1.0 - max(s2["pct_0f"], s3["pct_0f"], s4.get("pct_0f", 0.0)) / 2.0)
            poang += 8.0 * max(0.0, 1.0 - max(0.0, s2["max_tot_bw"] - kl["max_tot_bw_skritt"]) / 1.0)
            poang += 7.0 * min(1.0, s2["bak_lyft_cm"] / max(4.0, 100.0 * h["z_lyft_bak_m"] * 0.70))
            poang += 6.0 * max(0.0, 1.0 - s2["yaw_drift_deg"] / 8.0) * max(0.0, 1.0 - s2["sidodrift_cm"] / 40.0)
            poang += 4.0 * min(1.0, s2["svans_yaw_deg"] / 6.0)
            rask_q = s3["v_uppnadd"] / max(0.2, h["v_rask"])
            poang += 5.0 * min(1.0, rask_q)
            if s5:
                v_st = float(s5.get("v_abs_slut", 9.9))
                p_st = float(s5.get("max_pitch_deg", 99.0))
                poang += 15.0 * max(0.0, 1.0 - v_st / 0.40) * max(0.0, 1.0 - max(0.0, p_st - 12.0) / 18.0)

        utfall[etikett] = {
            "pkl": pkl_p,
            "poang_100": round(poang, 2),
            "fallen": raw["fallen"],
            "stopp_godkand": stopp_godkand,
            "segment": raw["segment"],
        }
        print(
            f"  [GRIND 2 {etikett:14s}] poang={poang:5.1f}/100 fallen={raw['fallen']} stopp_ok={stopp_godkand} "
            f"skritt(v={s2.get('v_uppnadd',0):.2f} duty={s2.get('duty_per_fot_pct')} <=1f={s2.get('pct_le1f',0):.1f}% "
            f"totBW={s2.get('max_tot_bw',0):.2f} bak={s2.get('bak_lyft_cm',0):.1f}cm) "
            f"rask={s3.get('v_uppnadd',0):.2f} stopp(v={s5.get('v_abs_slut',-1):.2f} pitch={s5.get('max_pitch_deg',-1):.1f}°)",
            flush=True,
        )

    # HÅRD SPÄRR (CODEX 18:05): fallande eller 0-poängskandidat får ALDRIG utses till vinnare!
    giltiga_stopp = [k for k, v in utfall.items() if (not v["fallen"]) and v["poang_100"] > 0.0 and v["stopp_godkand"]]
    giltiga_ej_fall = [k for k, v in utfall.items() if (not v["fallen"]) and v["poang_100"] > 0.0]
    if giltiga_stopp:
        vinnare = max(giltiga_stopp, key=lambda k: utfall[k]["poang_100"])
        grind2_godkand = True
    else:
        vinnare = None
        grind2_godkand = False
        print(
            f"  [GRIND 2 SPÄRR] INGEN GODKÄND VINNARE (ej_fall={len(giltiga_ej_fall)}, stopp_ok=0) — sparar EJ grind2_vinnare.pkl!",
            flush=True,
        )
    return {"vinnare": vinnare, "grind2_godkand": grind2_godkand, "kandidater": utfall}


def validera_exportparitet_grind2(
    meta_json_path: str | pathlib.Path,
    profil: dict[str, Any],
    max_nrm_gap: float = 0.0,
    max_pos_seam: float = 0.0,
    max_jord_cp_mm: float = 0.0,
    stock_korsningar: int = 0,
) -> dict[str, Any]:
    """Hårda assert-spärrar före Hektar-PT-leverans (stänger alla 3 Alt 6940-exportbuggarna!)."""
    import alt6842_skyddsstandard as s6842

    meta = json.loads(pathlib.Path(meta_json_path).read_text(encoding="utf-8"))
    m_auto = profil["auto_uppmatt_ur_glb"]
    harl = profil["_harlett"]
    fel: list[str] = []

    if max_pos_seam > 1e-4:
        fel.append(f"pos_seam={max_pos_seam:.6f} m > 0")
    if max_nrm_gap > 1e-3:
        fel.append(f"nrm_gap={max_nrm_gap:.6f} > 0 (UV-normalsvetsning saknas!)")
    if abs(float(meta.get("massa_kg", 0.0)) - float(m_auto["massa_kg"])) / max(1.0, float(m_auto["massa_kg"])) > 0.01:
        fel.append(f"meta.json massa_kg={meta.get('massa_kg')} != profilens {m_auto['massa_kg']}")
    if stock_korsningar > 0:
        fel.append(f"stock_korsningar={stock_korsningar} > 0")
    if max_jord_cp_mm > 110.0:
        fel.append(f"max_jord_cp={max_jord_cp_mm:.1f} mm > 110 mm")

    hp = meta.get("hoof_plants", [])
    fot_raknare: dict[str, int] = {}
    for item in hp:
        fn = str(item.get("foot", "okand"))
        fot_raknare[fn] = fot_raknare.get(fn, 0) + 1
    krav_fotter = ("fram_H", "fram_V", "bak_H", "bak_V") if harl["ar_fyrbent"] else ("bak_H", "bak_V")
    saknade = [f for f in krav_fotter if fot_raknare.get(f, 0) < 1]
    if saknade:
        fel.append(f"hoof_plants saknar isättningar för fötter: {saknade} (har: {fot_raknare})")

    min_stegl = s6842.berakna_min_steglangd_m(float(m_auto["hoft_hojd_m"]))
    g1 = s6842.validera_inga_tramp_pa_stallet_alt6838(hp, min_stegl_m=min_stegl, max_tillatna_tramp=0)
    if not g1["godkand"]:
        fel.append(g1.get("fel", "Alt 6838 tramp på stället"))

    return {
        "grind": "Grind_2_exportparitet",
        "godkand": len(fel) == 0,
        "massa_kg": meta.get("massa_kg"),
        "nrm_gap": max_nrm_gap,
        "pos_seam": max_pos_seam,
        "max_jord_cp_mm": max_jord_cp_mm,
        "hoof_plants_per_fot": fot_raknare,
        "alt6838": g1,
        "fel": fel,
    }
