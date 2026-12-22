#!/usr/bin/env python3
"""Alt 6256 Våg 2 (Astra 6.3 spec, 2026-12-22): 100 % fuskfri tvåkroppars dynamisk stridsträning & C-verifiering.

Garantier (Astra 6.3 Section 5):
  - TVÅ helt fria dynamiska djurkroppar (2x freejoint, nmocap = 0) med låsta massor och tröghetstensorer.
  - NOLL dolda krafter: qfrc_applied == 0, xfrc_applied == 0, 0 post-reset qpos/qvel-ändringar (0 dv_krock).
  - NOLL initial penetration: startavstånd >= 1,80 m mellan närmaste kollisionsytor, verifierat vid t=0.
  - Motståndare B styrs av sin egen riktiga frysta gångpolicy (egna muskler & markreaktionskrafter, äkta rekyl).
  - Separat kontaktimpuls (Ns) per geometripar mätt via mj_contactForce i varje 500 Hz fysikdelsteg:
    vapenkontakt (huvud/käke mot huvud/hals/rygg) strikt skild från fot-fot-kontakt!
  - Tidsstegskonvergenskontroll (dt=0,002 s mot dt=0,001 s) inbyggd i slututvärderingen.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import pathlib
import pickle
import shutil
import sys
import time
from typing import Any, Dict, Tuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import mujoco
import numpy as np

DIR = pathlib.Path(__file__).resolve().parent
REPO_ROT = DIR.parent
KOD_6042 = REPO_ROT / "alt6042_trex_last" / "kod"
PKG_6060 = REPO_ROT / "alt6060_16arter_last"
PKG_6042 = REPO_ROT / "alt6042_trex_last"
for p in (str(DIR), str(KOD_6042)):
    if p not in sys.path:
        sys.path.insert(0, p)

from miljo_gemensam import berakna_fas_frekvensskala, berakna_p0a_styrning, berakna_q_grav_ff, bygg_p0a_styrindex, interpolera_q_ref

# Astra 6.3 Section 5C: föreslagna ledskalor för stridsroller (behåller anatomiska led- och momentgränser!)
VAG2_ROLLER = {
    "Pachycephalosaurus_wyomingensis": {
        "roll": "skallstangning",
        "xml_par": "Pachycephalosaurus_vs_Pachy_fysisk.xml",
        "pkg": PKG_6060,
        "spec": "spec_alt6060_16arter.json",
        "ws_a": "pachycephalosaurus_6218_snap04.pkl",
        "ws_b": "pachycephalosaurus_6218_snap04.pkl",
        "skalor": {"hals_bas": 0.14, "hals_topp": 0.14, "huvud": 0.14, "huvud_roll": 0.07, "arm_strid": 0.15, "kake": 0.035},
    },
    "Dakotaraptor_steini": {
        "roll": "rovdjur_anfall",
        "xml_par": "Dakotaraptor_vs_Dakotaraptor_fysisk.xml",
        "pkg": PKG_6060,
        "spec": "spec_alt6060_16arter.json",
        "ws_a": "dakotaraptor_6269_best.pkl",
        "ws_b": "dakotaraptor_6269_best.pkl",
        "skalor": {"hals_bas": 0.20, "hals_topp": 0.20, "huvud": 0.105, "huvud_roll": 0.07, "arm_strid": 0.35, "kake": 0.035},
    },
    "Nanotyrannus_lancensis": {
        "roll": "rovdjur_anfall",
        "xml_par": "Nanotyrannus_lancensis_vs_Nano_fysisk.xml",
        "pkg": PKG_6060,
        "spec": "spec_alt6060_16arter.json",
        "ws_a": "nanotyrannus_lancensis_6218_best.pkl",
        "ws_b": "nanotyrannus_lancensis_6218_best.pkl",
        "skalor": {"hals_bas": 0.14, "hals_topp": 0.14, "huvud": 0.14, "huvud_roll": 0.07, "arm_strid": 0.25, "kake": 0.035},
    },
    "Tyrannosaurus_rex": {
        "roll": "rovdjur_anfall",
        "xml_par": "Trex_vs_Trex_fysisk.xml",
        "pkg": PKG_6042,
        "spec": "spec_alt6042_trex.json",
        "ws_a": "tyrannosaurus_rex_6218_snap04.pkl",
        "ws_b": "tyrannosaurus_rex_6218_snap04.pkl",
        "skalor": {"hals_bas": 0.14, "hals_topp": 0.14, "huvud": 0.14, "huvud_roll": 0.07, "arm_strid": 0.20, "kake": 0.060},
    },
    # Alt 6256 Våg 3 (100 % fuskfri tvåkroppars ersättning för gamla mocap-Alt 6070/Våg 1):
    "Ankylosaurus_magniventris": {
        "roll": "klubba_forsvar",
        "xml_par": "Ankylosaurus_vs_Trex_fysisk.xml",
        "pkg": PKG_6060,
        "spec": "spec_alt6060_16arter.json",
        "art_b": "Tyrannosaurus_rex",
        "pkg_b": PKG_6042,
        "spec_b": "spec_alt6042_trex.json",
        "ws_a": "ankylosaurus_6060_best.pkl",
        "ws_b": "tyrannosaurus_rex_6218_snap04.pkl",
        "svans_mot_b": True,
        "start_extra_m": 0.40,
        "skalor": {"hals_bas": 0.14, "hals_topp": 0.14, "huvud": 0.14, "huvud_roll": 0.07, "arm_strid": 0.0, "kake": 0.035, "svans": 0.35},
    },
    "Torosaurus_latus": {
        "roll": "horn_forsvar",
        "xml_par": "Torosaurus_vs_Trex_fysisk.xml",
        "pkg": PKG_6060,
        "spec": "spec_alt6060_16arter.json",
        "art_b": "Tyrannosaurus_rex",
        "pkg_b": PKG_6042,
        "spec_b": "spec_alt6042_trex.json",
        "ws_a": "torosaurus_6249_best.pkl",
        "ws_b": "tyrannosaurus_rex_6218_snap04.pkl",
        "svans_mot_b": False,
        "start_extra_m": 0.0,
        "skalor": {"hals_bas": 0.22, "hals_topp": 0.22, "huvud": 0.22, "huvud_roll": 0.12, "arm_strid": 0.0, "kake": 0.035, "svans": 0.20},
    },
    "Edmontosaurus": {
        "roll": "flykt_svansslag",
        "xml_par": "Edmontosaurus_vs_Trex_fysisk.xml",
        "pkg": PKG_6060,
        "spec": "spec_alt6060_16arter.json",
        "art_b": "Tyrannosaurus_rex",
        "pkg_b": PKG_6042,
        "spec_b": "spec_alt6042_trex.json",
        "ws_a": "edmontosaurus_6249_best.pkl",
        "ws_b": "tyrannosaurus_rex_6218_snap04.pkl",
        "svans_mot_b": True,
        "start_extra_m": -0.50,
        "skalor": {"hals_bas": 0.14, "hals_topp": 0.14, "huvud": 0.14, "huvud_roll": 0.07, "arm_strid": 0.0, "kake": 0.035, "svans": 0.35},
    },
    # Alt 6256 Våg 4-6: övriga 11 låsta Hell Creek-arter (samtliga 18/18 arter!)
    "Acheroraptor_temertyorum": {
        "roll": "rovdjur_anfall",
        "xml_par": "Acheroraptor_vs_Acheroraptor_fysisk.xml",
        "pkg": PKG_6060, "spec": "spec_alt6060_16arter.json",
        "ws_a": "acheroraptor_6269_best.pkl", "ws_b": "acheroraptor_6269_best.pkl",
        "v_anfall_skala": 0.55,
        "skalor": {"hals_bas": 0.20, "hals_topp": 0.20, "huvud": 0.12, "huvud_roll": 0.07, "arm_strid": 0.35, "kake": 0.035},
    },
    "Nanotyrannus_lethaeus": {
        "roll": "rovdjur_anfall",
        "xml_par": "Nanotyrannus_lethaeus_vs_NanoL_fysisk.xml",
        "pkg": PKG_6060, "spec": "spec_alt6060_16arter.json",
        "ws_a": "nanotyrannus_lethaeus_6269_best.pkl", "ws_b": "nanotyrannus_lethaeus_6269_best.pkl",
        "v_anfall_skala": 0.55,
        "skalor": {"hals_bas": 0.14, "hals_topp": 0.14, "huvud": 0.14, "huvud_roll": 0.07, "arm_strid": 0.25, "kake": 0.035},
    },
    "Anzu_wyliei": {
        "roll": "rovdjur_anfall",
        "xml_par": "Anzu_vs_Anzu_fysisk.xml",
        "pkg": PKG_6060, "spec": "spec_alt6060_16arter.json",
        "ws_a": "anzu_6085_best.pkl", "ws_b": "anzu_6085_best.pkl",
        "v_anfall_skala": 0.50,
        "skalor": {"hals_bas": 0.20, "hals_topp": 0.20, "huvud": 0.14, "huvud_roll": 0.07, "arm_strid": 0.35, "kake": 0.035},
    },
    "Dromaeosaurus_albertensis": {
        "roll": "rovdjur_anfall",
        "xml_par": "Dromaeosaurus_vs_Dromaeosaurus_fysisk.xml",
        "pkg": PKG_6060, "spec": "spec_alt6060_16arter.json",
        "ws_a": "dromaeosaurus_6085_best.pkl", "ws_b": "dromaeosaurus_6085_best.pkl",
        "v_anfall_skala": 0.55,
        "skalor": {"hals_bas": 0.20, "hals_topp": 0.20, "huvud": 0.12, "huvud_roll": 0.07, "arm_strid": 0.35, "kake": 0.035},
    },
    "Saurornitholestes_langstoni": {
        "roll": "rovdjur_anfall",
        "xml_par": "Saurornitholestes_vs_Saurornith_fysisk.xml",
        "pkg": PKG_6060, "spec": "spec_alt6060_16arter.json",
        "ws_a": "saurornitholestes_6085_best.pkl", "ws_b": "saurornitholestes_6085_best.pkl",
        "v_anfall_skala": 0.55,
        "skalor": {"hals_bas": 0.20, "hals_topp": 0.20, "huvud": 0.12, "huvud_roll": 0.07, "arm_strid": 0.35, "kake": 0.035},
    },
    "Richardoestesia_gilmorei": {
        "roll": "rovdjur_anfall",
        "xml_par": "Richardoestesia_gilmorei_vs_Rg_fysisk.xml",
        "pkg": PKG_6060, "spec": "spec_alt6060_16arter.json",
        "ws_a": "richardoestesia_gilmorei_6085_best.pkl", "ws_b": "richardoestesia_gilmorei_6085_best.pkl",
        "v_anfall_skala": 0.55,
        "skalor": {"hals_bas": 0.20, "hals_topp": 0.20, "huvud": 0.12, "huvud_roll": 0.07, "arm_strid": 0.30, "kake": 0.035},
    },
    "Richardoestesia_isosceles": {
        "roll": "rovdjur_anfall",
        "xml_par": "Richardoestesia_isosceles_vs_Ri_fysisk.xml",
        "pkg": PKG_6060, "spec": "spec_alt6060_16arter.json",
        "ws_a": "richardoestesia_isosceles_6085_best.pkl", "ws_b": "richardoestesia_isosceles_6085_best.pkl",
        "v_anfall_skala": 0.55,
        "skalor": {"hals_bas": 0.20, "hals_topp": 0.20, "huvud": 0.12, "huvud_roll": 0.07, "arm_strid": 0.30, "kake": 0.035},
    },
    "Thescelosaurus_neglectus": {
        "roll": "skallstangning",
        "xml_par": "Thescelosaurus_vs_Thescelosaurus_fysisk.xml",
        "pkg": PKG_6060, "spec": "spec_alt6060_16arter.json",
        "ws_a": "thescelosaurus_6085_best.pkl", "ws_b": "thescelosaurus_6085_best.pkl",
        "v_anfall_skala": 0.50,
        "skalor": {"hals_bas": 0.16, "hals_topp": 0.16, "huvud": 0.14, "huvud_roll": 0.07, "arm_strid": 0.18, "kake": 0.035},
    },
    "Didelphodon_vorax": {
        "roll": "rovdjur_anfall",
        "xml_par": "Didelphodon_vs_Didelphodon_fysisk.xml",
        "pkg": PKG_6060, "spec": "spec_alt6060_16arter.json",
        "ws_a": "didelphodon_6249_last.pkl", "ws_b": "didelphodon_6249_last.pkl",
        "start_extra_m": -0.45,
        "skalor": {"hals_bas": 0.18, "hals_topp": 0.18, "huvud": 0.16, "huvud_roll": 0.08, "arm_strid": 0.0, "kake": 0.050},
    },
    "Borealosuchus_sternbergii": {
        "roll": "rovdjur_anfall",
        "xml_par": "Borealosuchus_vs_Borealosuchus_fysisk.xml",
        "pkg": PKG_6060, "spec": "spec_alt6060_16arter.json",
        "ws_a": "borealosuchus_6249_best.pkl", "ws_b": "borealosuchus_6249_best.pkl",
        "skalor": {"hals_bas": 0.16, "hals_topp": 0.16, "huvud": 0.16, "huvud_roll": 0.08, "arm_strid": 0.0, "kake": 0.060, "svans": 0.30},
    },
    "Infernodrakon_hastacollis": {
        "roll": "rovdjur_anfall",
        "xml_par": "Infernodrakon_vs_Infernodrakon_fysisk.xml",
        "pkg": PKG_6060, "spec": "spec_alt6060_16arter.json",
        "ws_a": "infernodrakon_6249_best.pkl", "ws_b": "infernodrakon_6249_best.pkl",
        "skalor": {"hals_bas": 0.16, "hals_topp": 0.16, "huvud": 0.14, "huvud_roll": 0.07, "arm_strid": 0.0, "kake": 0.045},
    },
}


def _hitta_huvud_site(m: mujoco.MjModel) -> int:
    """Astra Omg2 §2.4: hitta XML-filens riktiga huvudpunkt (huvud_site) — fall aldrig tyst tillbaka till bäckenet."""
    for nm in ("huvud_site", "huvud_spets", "huvud"):
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, nm)
        if sid >= 0:
            return int(sid)
    return -1


def _applicera_fyrbent_motordynamik(m: mujoco.MjModel, u_a: dict, u_b: dict, sim_dt: float) -> None:
    """Astra Omg2 §3.3 & §7D: ge fyrbent Djur A (och ev. fyrbent Djur B) samma kp/kv och effektiv ledtröghet
    (armature += dt*kv) som gångmiljön pilot_playground_alt3716.py — med bibehållna ursprungliga momentgränser!"""
    nu_a = int(u_a["nu"])
    nu_b = int(u_b["nu"])
    segment = []
    if u_a.get("ar_fyrbent", False):
        segment.append((0, nu_a, ""))
    if u_b.get("ar_fyrbent", False):
        segment.append((nu_a, nu_a + nu_b, "b_"))
    for i0, i1, pref in segment:
        for i in range(i0, i1):
            nm_raw = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
            nm = nm_raw[len(pref):] if (pref and nm_raw.startswith(pref)) else nm_raw
            fak = 1.0
            if nm.startswith(("act_fram_", "act_vinge_")):
                fak = 1.45
            elif any(k in nm for k in ("rygg", "hals", "huvud")):
                fak = 1.35
            if fak != 1.0:
                m.actuator_gainprm[i, 0] *= fak
                m.actuator_biasprm[i, 1] *= fak
                m.actuator_biasprm[i, 2] *= fak
            kv = abs(float(m.actuator_biasprm[i, 2]))
            jid = int(m.actuator_trnid[i, 0])
            if jid >= 0:
                dof = int(m.jnt_dofadr[jid])
                m.dof_armature[dof] = float(m.dof_armature[dof]) + float(sim_dt) * kv
    if segment:
        # Astra Omg3 §3.1: uppdatera härledda modellkonstanter (dof_invweight0 m.fl.) efter ändrad armature!
        mujoco.mj_setConst(m, mujoco.MjData(m))


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _ladda_enkelt_artunderlag(art: str, pkg_dir: pathlib.Path, spec_fn: str):
    sp = json.loads((pkg_dir / spec_fn).read_text(encoding="utf-8"))[art]
    art_dir = pkg_dir / "arter" / art
    xml_p0 = art_dir / f"{art}_alt5847_p0.xml"
    xml_s = xml_p0 if xml_p0.is_file() else (art_dir / f"{art}_alt3471.xml")
    map_doc = json.loads((art_dir / f"{art}_mappning.json").read_text(encoding="utf-8"))
    npz = np.load(art_dir / f"{art}_ref_ga.npz", allow_pickle=True)
    m_single = mujoco.MjModel.from_xml_path(str(xml_s))
    d_single = mujoco.MjData(m_single)
    act_namn = [mujoco.mj_id2name(m_single, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(m_single.nu)]
    fot_sites = map_doc["fot_sites"]
    fids = [mujoco.mj_name2id(m_single, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]
    ar_fyrbent_init = any(("fram_" in s or "vinge_hand_" in s) for s in fot_sites)
    if m_single.nkey > 0:
        mujoco.mj_resetDataKeyframe(m_single, d_single, 0)
    if not art.startswith("Infernodrakon"):
        d_single.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        for i, nm in enumerate(act_namn):
            if not nm.startswith(("act_bak_", "act_fram_")):
                d_single.qpos[7 + i] = 0.0
    mujoco.mj_forward(m_single, d_single)
    if not ar_fyrbent_init:
        sp_ids = [fi for s, fi in zip(fot_sites, fids) if s.endswith("_spets")]
        ha_ids = [fi for s, fi in zip(fot_sites, fids) if s.endswith("_hal")]
        if sp_ids and ha_ids:
            dz_fot = abs(float(np.mean([d_single.site_xpos[i, 2] for i in sp_ids])) - float(np.mean([d_single.site_xpos[i, 2] for i in ha_ids])))
            if dz_fot > 0.05:
                idx_m0 = {nm: i for i, nm in enumerate(act_namn)}
                i_lv, i_lh = idx_m0.get("act_bak_lar_V_pitch", -1), idx_m0.get("act_bak_lar_H_pitch", -1)
                i_fv, i_fh = idx_m0.get("act_bak_fot_V_pitch", -1), idx_m0.get("act_bak_fot_H_pitch", -1)
                if min(i_lv, i_lh, i_fv, i_fh) >= 0:
                    basta_fel, basta_th = 1e9, -0.58
                    for th_deg in np.linspace(-38.0, -10.0, 57):
                        th = math.radians(float(th_deg))
                        for i, nm in enumerate(act_namn):
                            if nm.startswith("act_bak_"):
                                d_single.qpos[7 + i] = 0.0
                        d_single.qpos[7 + i_lv] = th
                        d_single.qpos[7 + i_lh] = th
                        d_single.qpos[7 + i_fv] = -th
                        d_single.qpos[7 + i_fh] = -th
                        mujoco.mj_forward(m_single, d_single)
                        fmid = 0.5 * (float(np.mean([d_single.site_xpos[i, 0] for i in sp_ids])) + float(np.mean([d_single.site_xpos[i, 0] for i in ha_ids])))
                        fel = abs(fmid - (float(d_single.subtree_com[1, 0]) + 0.10 * float(map_doc["hoft_m"])))
                        if fel < basta_fel:
                            basta_fel, basta_th = fel, th
                    for i, nm in enumerate(act_namn):
                        if nm.startswith("act_bak_"):
                            d_single.qpos[7 + i] = 0.0
                    d_single.qpos[7 + i_lv] = basta_th
                    d_single.qpos[7 + i_lh] = basta_th
                    d_single.qpos[7 + i_fv] = -basta_th
                    d_single.qpos[7 + i_fh] = -basta_th
                    mujoco.mj_forward(m_single, d_single)
    if art == "Edmontosaurus":
        fram_ids = [fi for s, fi in zip(fot_sites, fids) if s.startswith("fram_") and s.endswith("_spets")]
        bak_ids = [fi for s, fi in zip(fot_sites, fids) if s.startswith("bak_") and s.endswith("_spets")]
        if fram_ids and bak_ids:
            xf = float(np.mean([d_single.site_xpos[i, 0] for i in fram_ids]))
            zf = float(np.mean([d_single.site_xpos[i, 2] for i in fram_ids]))
            xb = float(np.mean([d_single.site_xpos[i, 0] for i in bak_ids]))
            zb = float(np.mean([d_single.site_xpos[i, 2] for i in bak_ids]))
            if abs(xf - xb) > 0.2:
                pitch0 = math.atan2(zf - zb, xf - xb)
                d_single.qpos[3:7] = [math.cos(0.5 * pitch0), 0.0, math.sin(0.5 * pitch0), 0.0]
                mujoco.mj_forward(m_single, d_single)
    z_fot_min = min(float(d_single.site_xpos[fi, 2]) for fi in fids)
    d_single.qpos[2] -= z_fot_min
    _kake_jid = mujoco.mj_name2id(m_single, mujoco.mjtObj.mjOBJ_JOINT, "kake_pitch")
    if _kake_jid >= 0 and float(m_single.jnt_range[_kake_jid, 0]) < -1e-4:
        d_single.qpos[int(m_single.jnt_qposadr[_kake_jid])] = float(m_single.jnt_range[_kake_jid, 0])
    mujoco.mj_forward(m_single, d_single)
    q0 = d_single.qpos.copy()
    orig_pose = q0[7:].copy()
    # Exakt samma gravitationskompensation som pilot_playground_alt3716.py (0.0 på benleder!)
    q_grav_ff = berakna_q_grav_ff(m_single, q0)

    # Ledvisa standard-act_scale (exakt bit-för-bit samma som pilot_playground_alt3716.py)
    scales = np.zeros(m_single.nu, dtype=np.float64)
    lowers = m_single.actuator_ctrlrange[:, 0].copy()
    uppers = m_single.actuator_ctrlrange[:, 1].copy()
    if "act_kake_pitch" in act_namn:
        _ki = act_namn.index("act_kake_pitch")
        if q_grav_ff[_ki] < -1e-4:
            lowers[_ki] = min(lowers[_ki], float(orig_pose[_ki] + q_grav_ff[_ki] - 0.08))
    default_pose = np.clip(orig_pose + q_grav_ff, lowers, uppers)
    half_r = 0.5 * (m_single.actuator_ctrlrange[:, 1] - m_single.actuator_ctrlrange[:, 0])
    for i, nm in enumerate(act_namn):
        hr = max(0.02, float(half_r[i]))
        if nm.startswith(("act_bak_", "act_fram_", "act_vinge_lar_", "act_vinge_skank_", "act_vinge_hand_")):
            scales[i] = min(0.10, 0.45 * hr) if ("roll" in nm or "yaw" in nm) else min(0.24, 0.35 * hr)
        elif nm.startswith("act_arm_"):
            scales[i] = min(0.45, 0.55 * hr)
        elif any(k in nm for k in ("hals", "svans", "huvud")):
            scales[i] = min(0.22, 0.40 * hr)
        else:
            scales[i] = min(0.08, 0.35 * hr)

    q_ref = np.asarray(npz["q_ref"], dtype=np.float64)
    v_ref = float(npz["v_ref"])
    cykel_s = float(npz["cykel_s"])
    q_ref_mean = np.mean(q_ref, axis=0)

    # Beräkna z_start_tab och referenshöjder
    z_start = np.zeros(q_ref.shape[0], dtype=np.float64)
    for k in range(q_ref.shape[0]):
        d_single.qpos[:] = q0
        d_single.qpos[7:] = q_ref[k]
        mujoco.mj_forward(m_single, d_single)
        z_min_k = min(float(d_single.site_xpos[fi, 2]) for fi in fids)
        z_start[k] = float(q0[2]) - z_min_k + 0.002

    d_single.qpos[:] = q0
    mujoco.mj_forward(m_single, d_single)
    huv_sid = _hitta_huvud_site(m_single)
    assert huv_sid >= 0, f"Saknar huvud_site i {art}!"
    huv_z_ref = float(d_single.site_xpos[huv_sid, 2])
    hoft_z_ref = float(d_single.xpos[1, 2])
    p0a_idx = bygg_p0a_styrindex(act_namn, mj_model=m_single, ref_cykel_s=cykel_s, duty_factor=0.62)

    # Spegelkarta för symmetriska PPO-nätverk (exakt samma som colab_trana_alt4890)
    idx_map = {n: i for i, n in enumerate(act_namn)}
    a_perm = np.arange(m_single.nu, dtype=np.int32)
    a_sign = np.ones(m_single.nu, dtype=np.float32)
    for i, n in enumerate(act_namn):
        if "_H_" in n:
            m_n = n.replace("_H_", "_V_")
            if m_n in idx_map: a_perm[i] = idx_map[m_n]
            a_sign[i] = -1.0 if ("_roll" in n or "_yaw" in n) else 1.0
        elif "_V_" in n:
            m_n = n.replace("_V_", "_H_")
            if m_n in idx_map: a_perm[i] = idx_map[m_n]
            a_sign[i] = -1.0 if ("_roll" in n or "_yaw" in n) else 1.0
        else:
            a_sign[i] = -1.0 if ("_roll" in n or "_yaw" in n) else 1.0

    arm_ids = np.array([i for i, n in enumerate(act_namn) if n.startswith("act_arm_")], dtype=np.int32)
    hals_bas_idx = idx_map.get("act_hals_bas_pitch", -1)
    ar_fyrbent = any(("fram_" in s or "vinge_hand_" in s) for s in fot_sites)
    n_fot = 4 if ar_fyrbent else 2
    if ar_fyrbent:
        base_phase = np.array([-math.pi, 0.0, -math.pi, 0.0], dtype=np.float64) if art.startswith("Infernodrakon") else np.array([-math.pi, 0.0, 0.0, -math.pi], dtype=np.float64)
    else:
        base_phase = np.array([-math.pi, 0.0], dtype=np.float64)
    return {
        "art": art, "sp": sp, "map_doc": map_doc, "m_single": m_single,
        "nq": int(m_single.nq), "nv": int(m_single.nv), "nu": int(m_single.nu),
        "ar_fyrbent": bool(ar_fyrbent), "n_fot": int(n_fot), "base_phase": base_phase,
        "q0": q0, "orig_pose": orig_pose, "default_pose": default_pose, "q_grav_ff": q_grav_ff,
        "act_namn": act_namn, "act_scale": scales, "lowers": lowers, "uppers": uppers,
        "q_ref": q_ref, "q_ref_mean": q_ref_mean, "v_ref": v_ref, "cykel_s": cykel_s,
        "z_start": z_start, "hoft_z_ref": hoft_z_ref, "huv_z_ref": huv_z_ref,
        "hoft_m": float(map_doc["hoft_m"]), "p0a_idx": p0a_idx,
        "arm_ids": arm_ids, "hals_bas_idx": hals_bas_idx,
        "a_perm": a_perm, "a_sign": a_sign,
    }


def _bygg_obs_spegel(nu: int, a_perm: np.ndarray, a_sign: np.ndarray, n_fot: int = 2):
    """Bygger exakt samma spegelkarta som colab_trana_alt4890 (både 2 fötter och 4 fötter)."""
    obs_dim = 9 + 3 * nu + 2 * n_fot + 3
    o_perm = np.arange(obs_dim, dtype=np.int32)
    o_sign = np.ones(obs_dim, dtype=np.float32)
    # grav(3): y speglas; linvel(3): y speglas; angvel(3): x,z speglas
    o_sign[1] = -1.0
    o_sign[4] = -1.0
    o_sign[6] = -1.0
    o_sign[8] = -1.0
    for block in range(3):
        off = 9 + block * nu
        o_perm[off:off + nu] = off + a_perm
        o_sign[off:off + nu] = a_sign
    # phase_obs: [sin(...), cos(...)]
    po = 9 + 3 * nu
    p_fot = [1, 0] if n_fot == 2 else [1, 0, 3, 2]
    for i, pf in enumerate(p_fot):
        o_perm[po + i] = po + pf
        o_perm[po + n_fot + i] = po + n_fot + pf
    # cmd_obs: [v, yaw_err, wz] -> yaw_err & wz speglas
    co = po + 2 * n_fot
    o_sign[co + 1] = -1.0
    o_sign[co + 2] = -1.0
    return o_perm, o_sign


def _ladda_pkl_numpy(path: str | pathlib.Path):
    """Laddar Brax/JAX-pickle i ren NumPy även på maskiner utan jax/brax installerat."""
    try:
        return pickle.load(open(path, "rb"))
    except ModuleNotFoundError:
        class _DummyObj:
            def __new__(cls, *a, **kw):
                return super().__new__(cls)
            def __init__(self, *a, **kw): pass
            def __setstate__(self, state):
                if isinstance(state, dict): self.__dict__.update(state)
        def _recon(fn, args, state=None, *_):
            a = fn(*args)
            if state is not None:
                a.__setstate__(state)
            return a
        class _SafeUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if name == "_reconstruct_array":
                    return _recon
                if module.startswith(("jax", "brax", "flax")):
                    return _DummyObj
                return super().find_class(module, name)
        return _SafeUnpickler(open(path, "rb")).load()


def _numpy_policy_infer(params_pkl, obs: np.ndarray, o_perm, o_sign, a_perm, a_sign) -> np.ndarray:
    """Ren NumPy-inferens (exakt identisk med Brax symmetric PPO + running_statistics) för C-prov utan JAX."""
    norm_s = params_pkl[0]
    pol_p = params_pkl[1]["params"]
    mean = np.asarray(norm_s.mean, dtype=np.float64)
    std = np.asarray(norm_s.std, dtype=np.float64)

    def _fwd(x_raw):
        x = (x_raw - mean) / np.maximum(std, 1e-6)
        x = np.clip(x, -5.0, 5.0)
        for k in sorted(pol_p.keys(), key=lambda s: int(s.split("_")[-1])):
            w = np.asarray(pol_p[k]["kernel"], dtype=np.float64)
            b = np.asarray(pol_p[k]["bias"], dtype=np.float64)
            x = x @ w + b
            if k != sorted(pol_p.keys(), key=lambda s: int(s.split("_")[-1]))[-1]:
                # Brax default activation: swish / silu
                x = x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
        nu = x.shape[-1] // 2
        return x[:nu]

    l1 = _fwd(obs)
    obs_m = obs[o_perm] * o_sign
    l2 = _fwd(obs_m)[a_perm] * a_sign
    return np.tanh(0.5 * (l1 + l2))


def utvardera_tvakropps_strid_c(
    art: str,
    xml_par_path: pathlib.Path,
    u_a: dict,
    u_b: dict,
    params_a,
    params_b,
    n_prov: int = 10,
    sim_dt_override: float | None = None,
    n_steg: int = 300,
    start_dist_extra: float = 0.0,
) -> dict:
    """100 % fuskfri MuJoCo C-verifiering av två helt fria dynamiska kroppar (Astra Section 5D)."""
    m = mujoco.MjModel.from_xml_path(str(xml_par_path))
    if sim_dt_override is not None:
        m.opt.timestep = float(sim_dt_override)
    assert m.nmocap == 0, f"FUSK-SPÄRR: nmocap={m.nmocap} != 0!"
    sim_dt = float(m.opt.timestep)
    _applicera_fyrbent_motordynamik(m, u_a, u_b, sim_dt)
    d = mujoco.MjData(m)
    dt = 0.02
    substeps = max(1, int(round(dt / sim_dt)))

    nu_a, nq_a, nv_a = u_a["nu"], u_a["nq"], u_a["nv"]
    nu_b, nq_b, nv_b = u_b["nu"], u_b["nq"], u_b["nv"]
    o_perm_a, o_sign_a = _bygg_obs_spegel(nu_a, u_a["a_perm"], u_a["a_sign"], n_fot=u_a["n_fot"])
    o_perm_b, o_sign_b = _bygg_obs_spegel(nu_b, u_b["a_perm"], u_b["a_sign"], n_fot=u_b["n_fot"])

    # Hitta kropps- och geomindex för A och B
    bid_a = 1
    bid_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "b_backen")
    assert bid_b > 0, "Kunde inte hitta b_backen i tvåkroppars-XML!"
    huv_sid_a = _hitta_huvud_site(m)
    assert huv_sid_a >= 0, "Kunde inte hitta huvud_site i tvåkroppars-XML!"

    # Fot-sites och fotkroppar för A
    spets_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in u_a["map_doc"]["fot_sites"] if s.endswith("_spets")]
    hal_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in u_a["map_doc"]["fot_sites"] if s.endswith("_hal")]
    fot_bids_a = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("bak_fot_V", "bak_fot_H", "fram_fot_V", "fram_fot_H", "vinge_hand_V", "vinge_hand_H") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0}

    roll_cfg = VAG2_ROLLER[art]
    roll_namn = str(roll_cfg["roll"])
    svans_mot_b = bool(roll_cfg.get("svans_mot_b", False))
    v_skala = float(roll_cfg.get("v_anfall_skala", 1.0))
    extra_dist = float(roll_cfg.get("start_extra_m", 0.0)) + float(start_dist_extra)

    # Kategorisera geoms strikt (Astra Omg2 §2.5 + Omg3 §2.3: skilj fysisk klubba, distalt skaft och övrig svans!)
    geom_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)]
    klubba_sid_a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "vapen_svansklubba")
    def _ar_klubba_geom_a(gn: str) -> bool:
        if gn.startswith("b_"): return False
        return "klubba" in gn
    def _ar_skaft_geom_a(gn: str) -> bool:
        if gn.startswith("b_"): return False
        return "svans_skaft" in gn
    def _ar_horn_v_geom_a(gn: str) -> bool:
        if gn.startswith("b_"): return False
        return "horn_V" in gn
    def _ar_horn_h_geom_a(gn: str) -> bool:
        if gn.startswith("b_"): return False
        return "horn_H" in gn
    def _ar_huvud_skalle_geom_a(gn: str) -> bool:
        if gn.startswith("b_"): return False
        return any(k in gn for k in ("huvud", "kake", "nos", "skalle", "krage")) and ("horn" not in gn)
    def _ar_vapen_spets_a(gn: str) -> bool:
        if gn.startswith("b_"): return False
        if roll_namn in ("klubba_forsvar", "flykt_svansslag"):
            return ("svans_spets" in gn) or ("klubba" in gn) or ("svans_skaft" in gn)
        if roll_namn == "horn_forsvar":
            # Astra Omg5 §3.2: vid hornförsvar räknas ENBART riktiga fysiska horngeometrier (aldrig geom_huvud/krage)!
            return "horn" in gn
        return any(k in gn for k in ("huvud", "kake", "nos", "skalle", "horn", "krage"))
    def _ar_vapen_geom_a(gn: str) -> bool:
        if gn.startswith("b_"): return False
        if roll_namn in ("klubba_forsvar", "flykt_svansslag"):
            return any(k in gn for k in ("svans", "klubba"))
        return any(k in gn for k in ("huvud", "kake", "nos", "skalle", "horn", "krage", "klo", "arm_hand"))
    def _ar_kropp_mal_b(gn: str) -> bool:
        if not gn.startswith("b_"): return False
        if roll_namn in ("klubba_forsvar", "flykt_svansslag"):
            return any(k in gn for k in ("huvud", "hals", "rygg", "bröst", "brost", "backen", "kake", "skuldra", "bak_lar", "bak_skank"))
        return any(k in gn for k in ("huvud", "hals", "rygg", "bröst", "brost", "backen", "kake", "skuldra"))
    def _ar_fot_geom(gn: str) -> bool:
        return "fot" in gn

    v_ref_a, v_norm_a, ref_cykel_a = u_a["v_ref"], float(u_a["sp"]["cmd_v_norm"]), u_a["cykel_s"]
    v_ref_b, v_norm_b, ref_cykel_b = u_b["v_ref"], float(u_b["sp"]["cmd_v_norm"]), u_b["cykel_s"]
    kontakt_m = max(0.0035, 0.003 * u_a["hoft_m"])
    mg_a = float(np.sum(u_a["m_single"].body_mass)) * 9.81

    # Bygg stridsskalor för A (med Astra 5C-ledskalor) och gångskalor för B
    scale_a = u_a["act_scale"].copy()
    sk = roll_cfg["skalor"]
    for i, nm in enumerate(u_a["act_namn"]):
        if "hals_bas_" in nm: scale_a[i] = min(scale_a[i], sk["hals_bas"])
        elif "hals_topp_" in nm: scale_a[i] = min(scale_a[i], sk["hals_topp"])
        elif "huvud_" in nm and "_roll" in nm: scale_a[i] = min(scale_a[i], sk["huvud_roll"])
        elif "huvud_" in nm: scale_a[i] = min(scale_a[i], sk["huvud"])
        elif "kake" in nm: scale_a[i] = min(scale_a[i], sk["kake"])
        elif "svans_" in nm and "svans" in sk: scale_a[i] = max(scale_a[i], sk["svans"])
    scale_b = u_b["act_scale"].copy()
    if len(u_b["arm_ids"]) > 0:
        scale_b[u_b["arm_ids"]] = np.minimum(scale_b[u_b["arm_ids"]], 0.050)

    # Mät neutral start_x_b ur XML (b_backens body_pos[0])
    start_x_b_base = float(m.body_pos[bid_b, 0])

    cf = np.zeros(6, dtype=np.float64)
    prov_res = []
    n_init_pen_ab = 0
    n_init_pen_ground = 0
    max_init_depth_m = 0.0
    max_hidden_force = 0.0
    bad_nonfinite = 0
    bad_qvel_a = 0
    bad_qvel_b = 0

    for fr in range(n_prov):
        rng = np.random.default_rng(6256 + fr)
        # Astra Omg2 §3.1 & §7A: startfaser oberoende av n_prov (samma 10 starter vid både 500 Hz och 1 000 Hz!)
        fas_a = ((fr % 10) / 10.0) % 1.0
        fas_b = (((fr % 10) + 3) / 10.0) % 1.0
        ia0 = int(round(fas_a * len(u_a["q_ref"]))) % len(u_a["q_ref"])
        ib0 = int(round(fas_b * len(u_b["q_ref"]))) % len(u_b["q_ref"])

        mujoco.mj_resetData(m, d)
        qa = u_a["q0"].copy()
        qa[2] = float(u_a["z_start"][ia0])
        if svans_mot_b:
            ang = math.radians(155.0)
            q_rot = np.array([math.cos(0.5 * ang), 0.0, 0.0, math.sin(0.5 * ang)])
            q_arot = np.zeros(4)
            mujoco.mju_mulQuat(q_arot, q_rot, qa[3:7])
            qa[3:7] = q_arot
        qa[7:] = u_a["q_ref"][ia0] + rng.normal(0.0, 0.003, size=nu_a)

        qb = u_b["q0"].copy()
        qb[0] = start_x_b_base + extra_dist + float(rng.uniform(-0.15, 0.25))
        qb[1] = float(rng.uniform(-0.15, 0.15))
        qb[2] = float(u_b["z_start"][ib0])
        q_z180 = np.array([0.0, 0.0, 0.0, 1.0])
        q_brot = np.zeros(4)
        mujoco.mju_mulQuat(q_brot, q_z180, qb[3:7])
        qb[3:7] = q_brot
        qb[7:] = u_b["q_ref"][ib0] + rng.normal(0.0, 0.003, size=nu_b)

        d.qpos[:nq_a] = qa
        d.qpos[nq_a:] = qb
        d.qvel[:] = 0.0
        d.qvel[0] = (-v_ref_a * 0.4) if svans_mot_b else (v_ref_a * 0.8 * v_skala)
        d.qvel[nv_a + 0] = -v_ref_b * 0.8 * v_skala
        d.ctrl[:nu_a] = np.clip(u_a["q_ref"][ia0] + u_a["q_grav_ff"], u_a["lowers"], u_a["uppers"])
        d.ctrl[nu_a:] = np.clip(u_b["q_ref"][ib0] + u_b["q_grav_ff"], u_b["lowers"], u_b["uppers"])
        mujoco.mj_forward(m, d)

        # Astra Omg2 §2.2: efterkontrollerad markfrigång EFTER ledbrus (0,0 mm markpenetration på både A och B!)
        for _ in range(2):
            min_da, min_db = 0.0, 0.0
            for ci in range(d.ncon):
                c = d.contact[ci]
                ct1, ct2 = int(m.geom_contype[c.geom1]), int(m.geom_contype[c.geom2])
                if c.dist < 0.0:
                    if (ct1 == 1 and ct2 == 2) or (ct1 == 2 and ct2 == 1):
                        min_da = min(min_da, float(c.dist))
                    elif (ct1 == 1 and ct2 == 4) or (ct1 == 4 and ct2 == 1):
                        min_db = min(min_db, float(c.dist))
            if min_da < 0.0:
                d.qpos[2] += (-min_da + 0.001)
            if min_db < 0.0:
                d.qpos[nq_a + 2] += (-min_db + 0.001)
            if min_da < 0.0 or min_db < 0.0:
                mujoco.mj_forward(m, d)
            else:
                break

        # Kontroll 1: verifiera både A-B-penetration OCH markpenetration efter kalibrering (Astra Omg3 §3.1: c.dist < 0.0)!
        for ci in range(d.ncon):
            c = d.contact[ci]
            ct1, ct2 = int(m.geom_contype[c.geom1]), int(m.geom_contype[c.geom2])
            if (ct1 == 2 and ct2 == 4) or (ct1 == 4 and ct2 == 2):
                n_init_pen_ab += 1
            elif c.dist < 0.0 and ((ct1 == 1 and ct2 in (2, 4)) or (ct2 == 1 and ct1 in (2, 4))):
                n_init_pen_ground += 1
                max_init_depth_m = max(max_init_depth_m, float(-c.dist))

        phase_a = np.mod(u_a["base_phase"] + 2.0 * math.pi * fas_a + math.pi, 2.0 * math.pi) - math.pi
        phase_b = np.mod(u_b["base_phase"] + 2.0 * math.pi * fas_b + math.pi, 2.0 * math.pi) - math.pi
        last_act_a = np.zeros(nu_a, dtype=np.float64)
        last_act_b = np.zeros(nu_b, dtype=np.float64)
        prev_fxy_a = 0.5 * (d.site_xpos[spets_ids, :2] + d.site_xpos[hal_ids, :2])
        glid_a = [[] for _ in spets_ids]
        glid_jac_a = {int(b): [] for b in fot_bids_a}
        jacp_buf = np.zeros((3, m.nv), dtype=np.float64)

        imp_vapen = 0.0
        imp_vapen_norm = 0.0
        imp_vapen_spets = 0.0
        imp_vapen_spets_norm = 0.0
        imp_klubba = 0.0
        imp_klubba_norm = 0.0
        imp_skaft = 0.0
        imp_skaft_norm = 0.0
        imp_horn_v = 0.0
        imp_horn_h = 0.0
        imp_huvud_skalle = 0.0
        min_klubba_avst = 99.0
        imp_fot_fot = 0.0
        imp_fot_kropp = 0.0
        imp_tot_ab = 0.0
        n_vapen_sub = 0
        n_ab_sub = 0
        fz_mark_sum = 0.0
        n_kraftlosa = 0
        tot_sub = 0
        steg = 0
        fel_avbrott = False

        for s in range(n_steg):
            # Verifiera 0 dolda krafter!
            hf = float(max(np.max(np.abs(d.qfrc_applied)), np.max(np.abs(d.xfrc_applied))))
            if hf > max_hidden_force:
                max_hidden_force = hf

            # Styr Djur A (ren fysisk muskelstyrning!)
            mat_a = d.xmat[bid_a].reshape(3, 3)
            grav_a = mat_a[2, :]
            lv_a = mat_a.T @ d.qvel[:3]
            av_a = d.qvel[3:6]
            yaw_a = math.atan2(float(mat_a[1, 0]), float(mat_a[0, 0]))
            dx_ab = float(d.xpos[bid_b, 0] - d.xpos[bid_a, 0])
            dy_ab = float(d.xpos[bid_b, 1] - d.xpos[bid_a, 1])
            yaw_tgt_a = math.atan2(-dy_ab, -dx_ab) if svans_mot_b else math.atan2(dy_ab, dx_ab)
            yaw_err_a = _wrap_pi(yaw_a - yaw_tgt_a)
            v_cmd_a = (v_ref_a * 0.55) if svans_mot_b else (v_ref_a * v_skala)
            v_cmd_b = v_ref_b * v_skala
            obs_a = np.clip(np.concatenate([
                grav_a, lv_a * 0.5, av_a * 0.25,
                d.qpos[7:nq_a] - u_a["default_pose"], d.qvel[6:nv_a] * 0.2, last_act_a,
                np.sin(phase_a), np.cos(phase_a),
                [v_cmd_a / max(0.5, v_norm_a), np.clip(yaw_err_a, -0.8, 0.8), 0.0],
            ]), -10.0, 10.0)
            act_a = 0.5 * np.clip(_numpy_policy_infer(params_a, obs_a, o_perm_a, o_sign_a, u_a["a_perm"], u_a["a_sign"]), -1.0, 1.0) + 0.5 * last_act_a
            last_act_a = act_a
            fas01_a = ((float(phase_a[0]) + math.pi) / (2.0 * math.pi)) % 1.0
            qb_a = interpolera_q_ref(fas01_a, u_a["q_ref"], u_a["q_ref_mean"], u_a["orig_pose"], v_cmd_a, v_ref_a, np, ramp=1.0).copy()
            dist_ab = math.hypot(dx_ab, dy_ab)
            sc_a_now = scale_a.copy()
            if len(u_a["arm_ids"]) > 0:
                arm_lim = sk["arm_strid"] if dist_ab < 2.2 else 0.050
                sc_a_now[u_a["arm_ids"]] = np.minimum(sc_a_now[u_a["arm_ids"]], arm_lim)
            ctrl_a, _, _, _ = berakna_p0a_styrning(qb_a, u_a["q_grav_ff"], act_a, sc_a_now, u_a["lowers"], u_a["uppers"], fas01_a, 0.0, yaw_err_a, grav_a, v_cmd_a, u_a["p0a_idx"], np, ar_fyrbent=u_a["ar_fyrbent"])
            d.ctrl[:nu_a] = np.clip(ctrl_a, u_a["lowers"], u_a["uppers"])

            # Styr Djur B (egen riktig fryst gångpolicy mot A!)
            mat_b = d.xmat[bid_b].reshape(3, 3)
            grav_b = mat_b[2, :]
            lv_b = mat_b.T @ d.qvel[nv_a:nv_a + 3]
            av_b = d.qvel[nv_a + 3:nv_a + 6]
            yaw_b = math.atan2(float(mat_b[1, 0]), float(mat_b[0, 0]))
            yaw_tgt_b = math.atan2(-dy_ab, -dx_ab)
            yaw_err_b = _wrap_pi(yaw_b - yaw_tgt_b)
            obs_b = np.clip(np.concatenate([
                grav_b, lv_b * 0.5, av_b * 0.25,
                d.qpos[nq_a + 7:] - u_b["default_pose"], d.qvel[nv_a + 6:] * 0.2, last_act_b,
                np.sin(phase_b), np.cos(phase_b),
                [v_cmd_b / max(0.5, v_norm_b), np.clip(yaw_err_b, -0.8, 0.8), 0.0],
            ]), -10.0, 10.0)
            act_b = 0.5 * np.clip(_numpy_policy_infer(params_b, obs_b, o_perm_b, o_sign_b, u_b["a_perm"], u_b["a_sign"]), -1.0, 1.0) + 0.5 * last_act_b
            last_act_b = act_b
            fas01_b = ((float(phase_b[0]) + math.pi) / (2.0 * math.pi)) % 1.0
            qb_b = interpolera_q_ref(fas01_b, u_b["q_ref"], u_b["q_ref_mean"], u_b["orig_pose"], v_cmd_b, v_ref_b, np, ramp=1.0).copy()
            ctrl_b, _, _, _ = berakna_p0a_styrning(qb_b, u_b["q_grav_ff"], act_b, scale_b, u_b["lowers"], u_b["uppers"], fas01_b, 0.0, yaw_err_b, grav_b, v_cmd_b, u_b["p0a_idx"], np, ar_fyrbent=u_b["ar_fyrbent"])
            d.ctrl[nu_a:] = np.clip(ctrl_b, u_b["lowers"], u_b["uppers"])

            for _ in range(substeps):
                mujoco.mj_step(m, d)
                # Astra Omg2 §2.3: separata räknare och OMEDELBART avbrott av hela provet vid första numeriska felet!
                if (not np.all(np.isfinite(d.qpos))) or (not np.all(np.isfinite(d.qvel))):
                    bad_nonfinite += 1
                    fel_avbrott = True
                    break
                if float(np.max(np.abs(d.qvel[:nv_a]))) > 80.0:
                    bad_qvel_a += 1
                    fel_avbrott = True
                    break
                if float(np.max(np.abs(d.qvel[nv_a:]))) > 80.0:
                    bad_qvel_b += 1
                    fel_avbrott = True
                    break
                tot_sub += 1
                fz_sub_a = 0.0
                hit_ab = False
                hit_vapen = False
                for ci in range(d.ncon):
                    con = d.contact[ci]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    ct1, ct2 = int(m.geom_contype[g1]), int(m.geom_contype[g2])
                    # A-B fysisk kollision!
                    if (ct1 == 2 and ct2 == 4) or (ct1 == 4 and ct2 == 2):
                        mujoco.mj_contactForce(m, d, ci, cf)
                        fn = float(np.linalg.norm(cf[:3]))
                        fn_norm = max(0.0, float(cf[0]))
                        if fn > 1e-3:
                            imp = fn * sim_dt
                            imp_n = fn_norm * sim_dt
                            imp_tot_ab += imp
                            hit_ab = True
                            gn_a = geom_names[g1] if ct1 == 2 else geom_names[g2]
                            gn_b = geom_names[g2] if ct1 == 2 else geom_names[g1]
                            if _ar_vapen_geom_a(gn_a) and _ar_kropp_mal_b(gn_b):
                                imp_vapen += imp
                                imp_vapen_norm += imp_n
                                if _ar_vapen_spets_a(gn_a):
                                    imp_vapen_spets += imp
                                    imp_vapen_spets_norm += imp_n
                                if _ar_klubba_geom_a(gn_a):
                                    imp_klubba += imp
                                    imp_klubba_norm += imp_n
                                elif _ar_skaft_geom_a(gn_a):
                                    imp_skaft += imp
                                    imp_skaft_norm += imp_n
                                if _ar_horn_v_geom_a(gn_a):
                                    imp_horn_v += imp
                                elif _ar_horn_h_geom_a(gn_a):
                                    imp_horn_h += imp
                                elif _ar_huvud_skalle_geom_a(gn_a):
                                    imp_huvud_skalle += imp
                                if klubba_sid_a >= 0 and _ar_vapen_spets_a(gn_a):
                                    da_kl = float(np.linalg.norm(con.pos - d.site_xpos[klubba_sid_a]))
                                    if da_kl < min_klubba_avst:
                                        min_klubba_avst = da_kl
                                hit_vapen = True
                            elif _ar_fot_geom(gn_a) and _ar_fot_geom(gn_b):
                                imp_fot_fot += imp
                            elif _ar_fot_geom(gn_a) or _ar_fot_geom(gn_b):
                                imp_fot_kropp += imp
                    # Markkontakt för A:s fötter (Astra Omg3 §2.4: mät även belastat Jacobian-glid > 1% kroppsvikt!)
                    elif (ct1 == 1 and ct2 == 2) or (ct1 == 2 and ct2 == 1):
                        b_f = int(m.geom_bodyid[g2 if ct1 == 1 else g1])
                        if b_f in fot_bids_a:
                            mujoco.mj_contactForce(m, d, ci, cf)
                            fw = con.frame.reshape(3, 3).T @ cf[:3]
                            fz_v = max(0.0, float(fw[2] if ct1 == 1 else -fw[2]))
                            fz_sub_a += fz_v
                            if s >= 20 and fz_v > 0.01 * mg_a:
                                mujoco.mj_jac(m, d, jacp_buf, None, con.pos, b_f)
                                vc = jacp_buf @ d.qvel
                                glid_jac_a[b_f].append(float(math.hypot(vc[0], vc[1])))
                if hit_ab: n_ab_sub += 1
                if hit_vapen: n_vapen_sub += 1
                fz_mark_sum += fz_sub_a
                if fz_sub_a < 0.01 * mg_a:
                    n_kraftlosa += 1
                # Kontrollera balans och verklig huvudhöjd i varje delsteg (Astra §2.4 & §6)
                mat_sub = d.xmat[bid_a].reshape(3, 3)
                if d.xpos[bid_a, 2] < 0.60 * u_a["hoft_z_ref"] or mat_sub[2, 2] < 0.65 or float(d.site_xpos[huv_sid_a, 2]) < 0.35 * u_a["huv_z_ref"]:
                    fel_avbrott = True
                    break
            if fel_avbrott:
                break
            steg += 1

            # Fotglid på A
            fz_a = np.minimum(d.site_xpos[spets_ids, 2], d.site_xpos[hal_ids, 2])
            fxy_a = 0.5 * (d.site_xpos[spets_ids, :2] + d.site_xpos[hal_ids, :2])
            fv_a = np.linalg.norm(fxy_a - prev_fxy_a, axis=-1) / dt
            prev_fxy_a = fxy_a.copy()
            if s >= 20:
                for fi in range(len(spets_ids)):
                    if float(fz_a[fi]) <= kontakt_m:
                        glid_a[fi].append(float(fv_a[fi]))

            freq_a = float(berakna_fas_frekvensskala(v_cmd_a, v_ref_a, np)) / max(0.3, ref_cykel_a)
            freq_b = float(berakna_fas_frekvensskala(v_cmd_b, v_ref_b, np)) / max(0.3, ref_cykel_b)
            phase_a = np.mod(phase_a + 2.0 * math.pi * dt * freq_a + math.pi, 2.0 * math.pi) - math.pi
            phase_b = np.mod(phase_b + 2.0 * math.pi * dt * freq_b + math.pi, 2.0 * math.pi) - math.pi

        p90_a = [round(float(np.percentile(g, 90)), 4) if g else 99.0 for g in glid_a]
        p90_jac_list = [round(float(np.percentile(g, 90)), 4) for g in glid_jac_a.values() if g]
        p90_jac_max = round(max(p90_jac_list), 4) if p90_jac_list else 99.0
        prov_res.append({
            "fro": fr, "steg": steg, "uppratt_a": bool((steg == n_steg) and (not fel_avbrott)),
            "impuls_vapen_ns": round(imp_vapen, 2),
            "impuls_vapen_normal_ns": round(imp_vapen_norm, 2),
            "impuls_vapen_spets_ns": round(imp_vapen_spets, 2),
            "impuls_vapen_spets_normal_ns": round(imp_vapen_spets_norm, 2),
            "impuls_klubba_ns": round(imp_klubba, 2),
            "impuls_klubba_normal_ns": round(imp_klubba_norm, 2),
            "impuls_skaft_ns": round(imp_skaft, 2),
            "impuls_skaft_normal_ns": round(imp_skaft_norm, 2),
            "impuls_horn_v_ns": round(imp_horn_v, 2),
            "impuls_horn_h_ns": round(imp_horn_h, 2),
            "impuls_horn_tot_ns": round(imp_horn_v + imp_horn_h, 2),
            "impuls_huvud_skalle_ns": round(imp_huvud_skalle, 2),
            "min_klubba_avstand_m": round(min_klubba_avst, 4) if min_klubba_avst < 50.0 else None,
            "impuls_fot_ns": round(imp_fot_fot, 2),
            "impuls_fot_kropp_ns": round(imp_fot_kropp, 2),
            "impuls_tot_ab_ns": round(imp_tot_ab, 2),
            "n_vapen_sub": int(n_vapen_sub),
            "n_ab_sub": int(n_ab_sub),
            "p90_a": p90_a,
            "p90_jac_a_max": p90_jac_max,
            "medel_fotkraft_bw": round((fz_mark_sum / max(1, tot_sub)) / max(1.0, mg_a), 3),
        })

    n_up = sum(1 for r in prov_res if r["uppratt_a"])
    n_vap = sum(1 for r in prov_res if r["impuls_vapen_ns"] >= 5.0)
    n_spets = sum(1 for r in prov_res if r["impuls_vapen_spets_ns"] >= 5.0)
    n_klubba = sum(1 for r in prov_res if r["impuls_klubba_ns"] >= 5.0)
    n_horn = sum(1 for r in prov_res if r["impuls_horn_tot_ns"] >= 5.0)
    n_ab = sum(1 for r in prov_res if r["impuls_tot_ab_ns"] >= 5.0)
    med_vap = round(float(np.mean([r["impuls_vapen_ns"] for r in prov_res])), 1)
    med_spets = round(float(np.mean([r["impuls_vapen_spets_ns"] for r in prov_res])), 1)
    med_klubba = round(float(np.mean([r["impuls_klubba_ns"] for r in prov_res])), 1)
    med_klubba_norm = round(float(np.mean([r["impuls_klubba_normal_ns"] for r in prov_res])), 1)
    med_skaft_norm = round(float(np.mean([r["impuls_skaft_normal_ns"] for r in prov_res])), 1)
    med_horn_v = round(float(np.mean([r["impuls_horn_v_ns"] for r in prov_res])), 1)
    med_horn_h = round(float(np.mean([r["impuls_horn_h_ns"] for r in prov_res])), 1)
    med_horn_tot = round(float(np.mean([r["impuls_horn_tot_ns"] for r in prov_res])), 1)
    med_huvud_skalle = round(float(np.mean([r["impuls_huvud_skalle_ns"] for r in prov_res])), 1)
    med_fot = round(float(np.mean([r["impuls_fot_ns"] for r in prov_res])), 1)
    med_p90 = round(float(np.mean([max(r["p90_a"]) for r in prov_res if max(r["p90_a"]) < 50])), 4) if any(max(r["p90_a"]) < 50 for r in prov_res) else 9.9
    med_p90_jac = round(float(np.mean([r["p90_jac_a_max"] for r in prov_res if r["p90_jac_a_max"] < 50])), 4) if any(r["p90_jac_a_max"] < 50 for r in prov_res) else 9.9
    n_nan_bad = bad_nonfinite + bad_qvel_a + bad_qvel_b
    return {
        "art": art, "roll": roll_cfg["roll"], "sim_dt": sim_dt, "nmocap": int(m.nmocap),
        "n_init_pen": int(n_init_pen_ab), "n_init_pen_ab": int(n_init_pen_ab),
        "n_init_pen_ground": int(n_init_pen_ground), "max_init_depth_m": round(max_init_depth_m, 5),
        "max_hidden_force": float(max_hidden_force),
        "n_nan_bad": int(n_nan_bad), "bad_nonfinite": int(bad_nonfinite),
        "bad_qvel_a": int(bad_qvel_a), "bad_qvel_b": int(bad_qvel_b),
        "n_uppratt": int(n_up), "n_prov": int(n_prov),
        "n_vapen_traff": int(n_vap), "n_spets_traff": int(n_spets), "n_klubba_traff": int(n_klubba), "n_horn_traff": int(n_horn), "n_ab_traff": int(n_ab),
        "medel_impuls_vapen_ns": med_vap, "medel_impuls_spets_ns": med_spets,
        "medel_impuls_klubba_ns": med_klubba, "medel_impuls_klubba_normal_ns": med_klubba_norm,
        "medel_impuls_skaft_normal_ns": med_skaft_norm,
        "medel_impuls_horn_v_ns": med_horn_v, "medel_impuls_horn_h_ns": med_horn_h,
        "medel_impuls_horn_tot_ns": med_horn_tot, "medel_impuls_huvud_skalle_ns": med_huvud_skalle,
        "medel_impuls_fot_ns": med_fot,
        "medel_p90_a": med_p90, "medel_p90_jac_a": med_p90_jac, "prov": prov_res,
    }


def _kor_mjx_tvakropps_traning(args, rcfg: dict, u_a: dict, u_b: dict, xml_par: pathlib.Path, ws_a_path: pathlib.Path, ws_b_path: pathlib.Path):
    """100 % fuskfri MJX/Warp tvåkroppars PPO-träning (nmocap=0, 0 dolda krafter, 0 dv_krock).
    Djur A tränas med PPO; Djur B styrs i varje steg av sin egen frysta gångpolicy!
    """
    import jax
    import jax.numpy as jp
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as brax_ppo
    from ml_collections import config_dict
    from mujoco import mjx
    from mujoco_playground._src import mjx_env
    from mujoco_playground._src import wrapper as pg_wrapper
    import colab_trana_alt4890_trex_p0_omg2 as sym_p0

    nu_a, nq_a, nv_a = u_a["nu"], u_a["nq"], u_a["nv"]
    nu_b, nq_b, nv_b = u_b["nu"], u_b["nq"], u_b["nv"]
    o_perm_a, o_sign_a = _bygg_obs_spegel(nu_a, u_a["a_perm"], u_a["a_sign"], n_fot=u_a["n_fot"])
    o_perm_b, o_sign_b = _bygg_obs_spegel(nu_b, u_b["a_perm"], u_b["a_sign"], n_fot=u_b["n_fot"])
    obs_dim_a, obs_dim_b = int(len(o_perm_a)), int(len(o_perm_b))

    make_networks_a = functools.partial(
        sym_p0.make_symmetric_ppo_networks,
        o_perm=o_perm_a, o_sign=o_sign_a, a_perm=u_a["a_perm"], a_sign=u_a["a_sign"],
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )
    make_networks_b = functools.partial(
        sym_p0.make_symmetric_ppo_networks,
        o_perm=o_perm_b, o_sign=o_sign_b, a_perm=u_b["a_perm"], a_sign=u_b["a_sign"],
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )
    p_ws_a = pickle.load(open(ws_a_path, "rb"))
    p_ws_b = pickle.load(open(ws_b_path, "rb"))
    net_b = make_networks_b(obs_dim_b, nu_b, preprocess_observations_fn=running_statistics.normalize)
    inf_b_fn = ppo_networks.make_inference_fn(net_b)(p_ws_b, deterministic=True)
    svans_mot_b = bool(rcfg.get("svans_mot_b", False))
    v_skala = float(rcfg.get("v_anfall_skala", 1.0))
    extra_dist = float(rcfg.get("start_extra_m", 0.0))

    class TvakroppsFysiskStridEnv(mjx_env.MjxEnv):
        def __init__(self, cfg):
            super().__init__(cfg)
            self._mj_model = mujoco.MjModel.from_xml_path(str(xml_par))
            self._mj_model.opt.timestep = float(cfg.sim_dt)
            assert self._mj_model.nmocap == 0, "FUSK-SPÄRR: nmocap != 0!"
            _applicera_fyrbent_motordynamik(self._mj_model, u_a, u_b, float(cfg.sim_dt))
            self._mjx_impl = str(cfg.mjx_impl).lower()
            self._naconmax = int(cfg.naconmax)
            self._njmax = int(cfg.njmax)
            if self._mjx_impl == "warp":
                self._mjx_model = mjx.put_model(self._mj_model, impl="warp")
                warn_ov = getattr(getattr(self._mjx_model.opt, "_impl", None), "warn_overflow", None)
                if isinstance(warn_ov, int):
                    try:
                        from mujoco.mjx.warp import mujoco_warp as _mjw
                        ov_t = getattr(_mjw, "OverflowType", None)
                        if ov_t is not None:
                            mask = ~(ov_t.ITERATIONS | ov_t.LS_ITERATIONS)
                            self._mjx_model = self._mjx_model.tree_replace({"opt._impl.warn_overflow": warn_ov & mask})
                    except Exception:
                        pass
            else:
                self._mjx_model = mjx.put_model(self._mj_model)
            self._bid_a = 1
            self._bid_b = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "b_backen"))
            self._vapen_a = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "svans_spets" if svans_mot_b else "huvud"))
            # Astra Omg3 §2.3 & Omg5 §3.2: använd vapen_svansklubba eller hornspetsar som målpunkt!
            self._vapen_sid_a = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, "vapen_svansklubba")) if svans_mot_b else -1
            self._horn_v_sid_a = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, "vapen_horn_V")) if (not svans_mot_b and str(rcfg["roll"]) == "horn_forsvar") else -1
            self._horn_h_sid_a = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, "vapen_horn_H")) if (not svans_mot_b and str(rcfg["roll"]) == "horn_forsvar") else -1
            self._mal_b = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "b_huvud"))
            self._huv_sid_a = _hitta_huvud_site(self._mj_model)
            assert self._huv_sid_a >= 0, "Kunde inte hitta huvud_site i MJX-modellen!"
            self._spets_ids = jp.array([mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, s) for s in u_a["map_doc"]["fot_sites"] if s.endswith("_spets")], dtype=jp.int32)
            self._hal_ids = jp.array([mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, s) for s in u_a["map_doc"]["fot_sites"] if s.endswith("_hal")], dtype=jp.int32)
            self._all_fids_a = jp.concatenate([self._spets_ids, self._hal_ids])
            self._all_fids_b = jp.array([mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, "b_" + s) for s in u_b["map_doc"]["fot_sites"]], dtype=jp.int32)
            # Djur A data
            self._q0_a = jp.array(u_a["q0"], dtype=jp.float32)
            self._orig_a = jp.array(u_a["orig_pose"], dtype=jp.float32)
            self._def_a = jp.array(u_a["default_pose"], dtype=jp.float32)
            self._gff_a = jp.array(u_a["q_grav_ff"], dtype=jp.float32)
            self._lo_a = jp.array(u_a["lowers"], dtype=jp.float32)
            self._hi_a = jp.array(u_a["uppers"], dtype=jp.float32)
            self._qref_a = jp.array(u_a["q_ref"], dtype=jp.float32)
            self._qrefm_a = jp.array(u_a["q_ref_mean"], dtype=jp.float32)
            self._zst_a = jp.array(u_a["z_start"], dtype=jp.float32)
            self._bph_a = jp.array(u_a["base_phase"], dtype=jp.float32)
            self._vref_a = float(u_a["v_ref"])
            self._vcmd_a = float(u_a["v_ref"] * 0.55) if svans_mot_b else float(u_a["v_ref"] * v_skala)
            self._vnorm_a = float(u_a["sp"]["cmd_v_norm"])
            self._cyk_a = float(u_a["cykel_s"])
            self._p0a_a = u_a["p0a_idx"]
            self._fyr_a = bool(u_a["ar_fyrbent"])
            # Djur B data
            self._q0_b = jp.array(u_b["q0"], dtype=jp.float32)
            self._orig_b = jp.array(u_b["orig_pose"], dtype=jp.float32)
            self._def_b = jp.array(u_b["default_pose"], dtype=jp.float32)
            self._gff_b = jp.array(u_b["q_grav_ff"], dtype=jp.float32)
            self._lo_b = jp.array(u_b["lowers"], dtype=jp.float32)
            self._hi_b = jp.array(u_b["uppers"], dtype=jp.float32)
            self._qref_b = jp.array(u_b["q_ref"], dtype=jp.float32)
            self._qrefm_b = jp.array(u_b["q_ref_mean"], dtype=jp.float32)
            self._zst_b = jp.array(u_b["z_start"], dtype=jp.float32)
            self._bph_b = jp.array(u_b["base_phase"], dtype=jp.float32)
            self._vref_b = float(u_b["v_ref"])
            self._vcmd_b = float(u_b["v_ref"] * v_skala)
            self._vnorm_b = float(u_b["sp"]["cmd_v_norm"])
            self._cyk_b = float(u_b["cykel_s"])
            self._p0a_b = u_b["p0a_idx"]
            self._fyr_b = bool(u_b["ar_fyrbent"])

            self._hoft_m = float(u_a["hoft_m"])
            self._hoft_z_ref = float(u_a["hoft_z_ref"])
            self._huv_z_ref = float(u_a["huv_z_ref"])
            self._kontakt_z = float(max(0.0035, 0.003 * self._hoft_m))
            self._start_x_b = float(self._mj_model.body_pos[self._bid_b, 0]) + extra_dist
            self._roll = str(rcfg["roll"])
            sk = rcfg["skalor"]
            sc_a = u_a["act_scale"].copy()
            for i, nm in enumerate(u_a["act_namn"]):
                if "hals_bas_" in nm: sc_a[i] = min(sc_a[i], sk["hals_bas"])
                elif "hals_topp_" in nm: sc_a[i] = min(sc_a[i], sk["hals_topp"])
                elif "huvud_" in nm and "_roll" in nm: sc_a[i] = min(sc_a[i], sk["huvud_roll"])
                elif "huvud_" in nm: sc_a[i] = min(sc_a[i], sk["huvud"])
                elif "kake" in nm: sc_a[i] = min(sc_a[i], sk["kake"])
                elif "svans_" in nm and "svans" in sk: sc_a[i] = max(sc_a[i], sk["svans"])
            self._scale_a_strid = jp.array(sc_a, dtype=jp.float32)
            sc_b = u_b["act_scale"].copy()
            if len(u_b["arm_ids"]) > 0:
                sc_b[u_b["arm_ids"]] = np.minimum(sc_b[u_b["arm_ids"]], 0.050)
            self._scale_b = jp.array(sc_b, dtype=jp.float32)
            self._arm_ids = jp.array(u_a["arm_ids"], dtype=jp.int32) if len(u_a["arm_ids"]) > 0 else None
            self._arm_strid_lim = float(sk["arm_strid"])

        @property
        def xml_path(self) -> str: return str(xml_par)
        @property
        def action_size(self) -> int: return int(nu_a)
        @property
        def mj_model(self) -> mujoco.MjModel: return self._mj_model
        @property
        def mjx_model(self) -> mjx.Model: return self._mjx_model

        def _make_obs_a(self, data, last_act, phase):
            mat = data.xmat[self._bid_a].reshape(3, 3)
            grav = mat[2, :]
            lv = mat.T @ data.qvel[:3]
            av = data.qvel[3:6]
            yaw = jp.arctan2(mat[1, 0], mat[0, 0])
            dxy = data.xpos[self._bid_b, :2] - data.xpos[self._bid_a, :2]
            yaw_tgt = jp.arctan2(-dxy[1], -dxy[0]) if svans_mot_b else jp.arctan2(dxy[1], dxy[0])
            yaw_err = jp.mod(yaw - yaw_tgt + jp.pi, 2.0 * jp.pi) - jp.pi
            q_rel = data.qpos[7:nq_a] - self._def_a
            qd = data.qvel[6:nv_a] * 0.2
            obs = jp.concatenate([
                grav, lv * 0.5, av * 0.25, q_rel, qd, last_act,
                jp.sin(phase), jp.cos(phase),
                jp.array([self._vcmd_a / max(0.5, self._vnorm_a), jp.clip(yaw_err, -0.8, 0.8), 0.0]),
            ])
            return jp.clip(jp.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0), yaw_err, grav, lv

        def _make_obs_b(self, data, last_act, phase):
            mat = data.xmat[self._bid_b].reshape(3, 3)
            grav = mat[2, :]
            lv = mat.T @ data.qvel[nv_a:nv_a + 3]
            av = data.qvel[nv_a + 3:nv_a + 6]
            yaw = jp.arctan2(mat[1, 0], mat[0, 0])
            dxy = data.xpos[self._bid_a, :2] - data.xpos[self._bid_b, :2]
            yaw_tgt = jp.arctan2(dxy[1], dxy[0])
            yaw_err = jp.mod(yaw - yaw_tgt + jp.pi, 2.0 * jp.pi) - jp.pi
            q_rel = data.qpos[nq_a + 7:] - self._def_b
            qd = data.qvel[nv_a + 6:] * 0.2
            obs = jp.concatenate([
                grav, lv * 0.5, av * 0.25, q_rel, qd, last_act,
                jp.sin(phase), jp.cos(phase),
                jp.array([self._vcmd_b / max(0.5, self._vnorm_b), jp.clip(yaw_err, -0.8, 0.8), 0.0]),
            ])
            return jp.clip(jp.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0), yaw_err, grav, lv

        def reset(self, rng):
            rng, ka, kb, kx, ky, kna, knb = jax.random.split(rng, 7)
            ia0 = jax.random.randint(ka, (), 0, self._qref_a.shape[0])
            ib0 = jax.random.randint(kb, (), 0, self._qref_b.shape[0])
            qa = self._q0_a.at[2].set(self._zst_a[ia0])
            if svans_mot_b:
                ang = math.radians(155.0)
                cw, sz = math.cos(0.5 * ang), math.sin(0.5 * ang)
                w0, x0, y0, z0 = qa[3], qa[4], qa[5], qa[6]
                qa = qa.at[3:7].set(jp.array([cw * w0 - sz * z0, cw * x0 - sz * y0, cw * y0 + sz * x0, cw * z0 + sz * w0]))
            qa = qa.at[7:].set(self._qref_a[ia0] + jax.random.normal(kna, (nu_a,)) * 0.003)
            xb = self._start_x_b + jax.random.uniform(kx, (), minval=-0.10, maxval=0.35)
            yb = jax.random.uniform(ky, (), minval=-0.20, maxval=0.20)
            qb = self._q0_b.at[0].set(xb).at[1].set(yb).at[2].set(self._zst_b[ib0])
            w0, x0, y0, z0 = qb[3], qb[4], qb[5], qb[6]
            qb = qb.at[3:7].set(jp.array([-z0, -y0, x0, w0]))
            qb = qb.at[7:].set(self._qref_b[ib0] + jax.random.normal(knb, (nu_b,)) * 0.003)
            qpos = jp.concatenate([qa, qb])
            qvel = jp.zeros(nv_a + nv_b, dtype=jp.float32)
            vx_a0 = (-self._vref_a * 0.4) if svans_mot_b else (self._vref_a * 0.8 * v_skala)
            qvel = qvel.at[0].set(vx_a0).at[nv_a].set(-self._vref_b * 0.8 * v_skala)
            ca = jp.clip(self._qref_a[ia0] + self._gff_a, self._lo_a, self._hi_a)
            cb = jp.clip(self._qref_b[ib0] + self._gff_b, self._lo_b, self._hi_b)
            ctrl = jp.concatenate([ca, cb])
            if self._mjx_impl == "warp":
                data = mjx.make_data(self._mj_model, impl="warp", naconmax=self._naconmax, njmax=self._njmax)
            else:
                data = mjx.make_data(self._mjx_model)
            data = data.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
            data = mjx.forward(self._mjx_model, data)
            # Astra Omg2 §2.2: efterkalibrera markfrigång efter ledbrus även i MJX (0 mm startpenetration mot mark!)
            za_min = jp.min(data.site_xpos[self._all_fids_a, 2])
            zb_min = jp.min(data.site_xpos[self._all_fids_b, 2])
            qpos = qpos.at[2].add(jp.maximum(0.0, -za_min + 0.002)).at[nq_a + 2].add(jp.maximum(0.0, -zb_min + 0.002))
            data = mjx.forward(self._mjx_model, data.replace(qpos=qpos))
            fas_a = ia0.astype(jp.float32) / float(self._qref_a.shape[0])
            fas_b = ib0.astype(jp.float32) / float(self._qref_b.shape[0])
            phase_a = jp.mod(self._bph_a + 2.0 * jp.pi * fas_a + jp.pi, 2.0 * jp.pi) - jp.pi
            phase_b = jp.mod(self._bph_b + 2.0 * jp.pi * fas_b + jp.pi, 2.0 * jp.pi) - jp.pi
            fxy_a = 0.5 * (data.site_xpos[self._spets_ids, :2] + data.site_xpos[self._hal_ids, :2])
            info = {
                "rng": rng, "step": jp.int32(0),
                "last_act_a": jp.zeros(nu_a), "last_act_b": jp.zeros(nu_b),
                "phase_a": phase_a, "phase_b": phase_b, "prev_fxy_a": fxy_a,
            }
            obs_a, _, _, _ = self._make_obs_a(data, info["last_act_a"], phase_a)
            return mjx_env.State(data, obs_a, jp.zeros(()), jp.zeros(()), {}, info)

        def step(self, state, action):
            rng, kb_inf = jax.random.split(state.info["rng"])
            data = state.data
            # 1. Styrning Djur A (tränbar PPO-policy)
            act_a = 0.5 * jp.clip(action, -1.0, 1.0) + 0.5 * state.info["last_act_a"]
            _, yaw_err_a, grav_a, _ = self._make_obs_a(data, state.info["last_act_a"], state.info["phase_a"])
            fas01_a = jp.mod((state.info["phase_a"][0] + jp.pi) / (2.0 * jp.pi), 1.0)
            qb_a = interpolera_q_ref(fas01_a, self._qref_a, self._qrefm_a, self._orig_a, self._vcmd_a, self._vref_a, jp, ramp=1.0)
            dist_ab = jp.linalg.norm(data.xpos[self._bid_b, :2] - data.xpos[self._bid_a, :2])
            sc_a = self._scale_a_strid
            if self._arm_ids is not None:
                arm_lim = jp.where(dist_ab < 2.2, self._arm_strid_lim, 0.050)
                sc_a = sc_a.at[self._arm_ids].set(jp.minimum(sc_a[self._arm_ids], arm_lim))
            ctrl_a, _, _, _ = berakna_p0a_styrning(qb_a, self._gff_a, act_a, sc_a, self._lo_a, self._hi_a, fas01_a, 0.0, yaw_err_a, grav_a, self._vcmd_a, self._p0a_a, jp, ar_fyrbent=self._fyr_a)
            ctrl_a = jp.clip(ctrl_a, self._lo_a, self._hi_a)

            # 2. Styrning Djur B (fryst äkta gångpolicy — 0 fusk!)
            obs_b, yaw_err_b, grav_b, _ = self._make_obs_b(data, state.info["last_act_b"], state.info["phase_b"])
            act_b_raw, _ = inf_b_fn(obs_b, kb_inf)
            act_b = 0.5 * jp.clip(act_b_raw, -1.0, 1.0) + 0.5 * state.info["last_act_b"]
            fas01_b = jp.mod((state.info["phase_b"][0] + jp.pi) / (2.0 * jp.pi), 1.0)
            qb_b = interpolera_q_ref(fas01_b, self._qref_b, self._qrefm_b, self._orig_b, self._vcmd_b, self._vref_b, jp, ramp=1.0)
            ctrl_b, _, _, _ = berakna_p0a_styrning(qb_b, self._gff_b, act_b, self._scale_b, self._lo_b, self._hi_b, fas01_b, 0.0, yaw_err_b, grav_b, self._vcmd_b, self._p0a_b, jp, ar_fyrbent=self._fyr_b)
            ctrl_b = jp.clip(ctrl_b, self._lo_b, self._hi_b)

            ctrl_all = jp.concatenate([ctrl_a, ctrl_b])
            # Astra Omg3 §3.2: kontrollera isfinite(qpos/qvel) och |qvel|<=80 i VARJE fysikdelsteg via jax.lax.scan!
            def _sub_fn(carry, _):
                d_c, bad_c = carry
                d_n = mjx.step(self.mjx_model, d_c.replace(ctrl=ctrl_all))
                bad_n = (
                    bad_c
                    | (~jp.all(jp.isfinite(d_n.qpos)))
                    | (~jp.all(jp.isfinite(d_n.qvel)))
                    | (jp.max(jp.abs(d_n.qvel)) > 80.0)
                )
                return (d_n, bad_n), None

            (data_ny, substep_bad), _ = jax.lax.scan(_sub_fn, (data, jp.bool_(False)), None, length=self.n_substeps)

            # 3. Skriv fram faserna FÖRE nästa observation (fixar Astra Omg2 §2.6 1-stegs fasfördröjning!)
            freq_a = float(berakna_fas_frekvensskala(self._vcmd_a, self._vref_a, np)) / max(0.3, self._cyk_a)
            freq_b = float(berakna_fas_frekvensskala(self._vcmd_b, self._vref_b, np)) / max(0.3, self._cyk_b)
            phase_a_ny = jp.mod(state.info["phase_a"] + 2.0 * jp.pi * self.dt * freq_a + jp.pi, 2.0 * jp.pi) - jp.pi
            phase_b_ny = jp.mod(state.info["phase_b"] + 2.0 * jp.pi * self.dt * freq_b + jp.pi, 2.0 * jp.pi) - jp.pi

            # 4. Fysisk belöning för Djur A (balans + fotgrepp + äkta vapennärkontakt & rekylkontroll)
            obs_a_ny, yaw_err_ny, grav_ny, lv_ny = self._make_obs_a(data_ny, act_a, phase_a_ny)
            huv_z_a = data_ny.site_xpos[self._huv_sid_a, 2]
            fz_a = jp.minimum(data_ny.site_xpos[self._spets_ids, 2], data_ny.site_xpos[self._hal_ids, 2])
            fxy_a = 0.5 * (data_ny.site_xpos[self._spets_ids, :2] + data_ny.site_xpos[self._hal_ids, :2])
            fv_a = jp.linalg.norm(fxy_a - state.info["prev_fxy_a"], axis=-1) / self.dt
            ckon = fz_a <= self._kontakt_z
            nkon = jp.sum(ckon.astype(jp.float32))
            slip_err = jp.maximum(0.0, fv_a - 0.14) * ckon.astype(jp.float32)
            r_slip = float(args.slip_vikt) * (22.0 * jp.sum(slip_err) / jp.maximum(nkon, 1.0) + 14.0 * jp.max(slip_err))
            r_bal = 14.0 * jp.exp(-(jp.square(grav_ny[0]) + 2.5 * jp.square(grav_ny[1])) / 0.08)
            r_hojd = 8.0 * jp.exp(-jp.square((data_ny.xpos[self._bid_a, 2] - self._hoft_z_ref) / max(0.2, self._hoft_m)) / 0.06)
            r_yaw = 10.0 * jp.exp(-jp.square(yaw_err_ny) / 0.15)
            if self._vapen_sid_a >= 0:
                vap_pos_a = data_ny.site_xpos[self._vapen_sid_a]
            elif self._horn_v_sid_a >= 0 and self._horn_h_sid_a >= 0:
                vap_pos_a = 0.5 * (data_ny.site_xpos[self._horn_v_sid_a] + data_ny.site_xpos[self._horn_h_sid_a])
            else:
                vap_pos_a = data_ny.xpos[self._vapen_a]
            d_vap = jp.linalg.norm(vap_pos_a - data_ny.xpos[self._mal_b])
            r_narm = 16.0 * jp.exp(-jp.square(jp.maximum(0.0, d_vap - 0.30)) / 2.0)
            r_fart = 8.0 * jp.exp(-jp.square((lv_ny[0] - self._vcmd_a) / max(0.4, 0.4 * self._vref_a)))
            r_mjuk = 4.0 * jp.mean(jp.square(act_a - state.info["last_act_a"]))
            net = r_bal + r_hojd + r_yaw + r_narm + r_fart - r_slip - r_mjuk
            pos_sum = 5.0 * jp.logaddexp(0.0, net / 5.0)

            # Astra Omg2 §2.3 + Omg3 §3.2: kontrollera balans + per-delsteg numeriskt fel på BÅDE A och B!
            fallen = (
                substep_bad
                | (data_ny.xpos[self._bid_a, 2] < 0.60 * self._hoft_z_ref)
                | (grav_ny[2] < 0.65)
                | (huv_z_a < 0.35 * self._huv_z_ref)
                | (~jp.all(jp.isfinite(data_ny.qpos)))
                | (~jp.all(jp.isfinite(data_ny.qvel)))
                | (jp.max(jp.abs(data_ny.qvel)) > 80.0)
            )
            done = fallen.astype(jp.float32)
            reward = jp.where(jp.isnan(pos_sum), -5.0, jp.clip((1.0 - done) * (pos_sum * self.dt) - 5.0 * done, -5.0, 5.0))
            info_ny = {
                **state.info,
                "rng": rng, "step": state.info["step"] + jp.int32(1),
                "last_act_a": act_a, "last_act_b": act_b,
                "phase_a": phase_a_ny, "phase_b": phase_b_ny, "prev_fxy_a": fxy_a,
            }
            return state.replace(data=data_ny, obs=obs_a_ny, reward=reward, done=done, info=info_ny)

    cfg = config_dict.create(sim_dt=args.sim_dt, ctrl_dt=0.02, mjx_impl=args.impl, naconmax=args.naconmax, njmax=args.njmax)
    env = TvakroppsFysiskStridEnv(cfg)
    eval_env = TvakroppsFysiskStridEnv(cfg)
    ut_mapp = pathlib.Path(args.ut_mapp)
    ut_mapp.mkdir(parents=True, exist_ok=True)
    snap_dir = ut_mapp / "snapshots"
    snap_dir.mkdir(exist_ok=True)
    slug = args.art.lower()
    out_best = ut_mapp / f"{slug}_alt6256_fysisk_best_params.pkl"
    out_last = ut_mapp / f"{slug}_alt6256_fysisk_last_params.pkl"
    step_to_pkl = {}
    best_rew = [-1e9]
    t0 = time.time()

    def save_ckpt(step, _make, params):
        p = snap_dir / f"step_{int(step):09d}.pkl"
        with open(p, "wb") as f: pickle.dump(params, f)
        step_to_pkl[int(step)] = p

    def progress(step, metrics):
        rew = float(metrics.get("eval/episode_reward", 0.0))
        elen = float(metrics.get("eval/avg_episode_length", 0.0))
        print(f"  [alt6256-fysisk-{slug}] step={int(step):>10,d} ({time.time()-t0:5.0f}s) eval_rew={rew:+8.2f} ep_len={elen:6.1f}", flush=True)
        if rew >= best_rew[0] or not out_best.is_file():
            best_rew[0] = rew
            src = step_to_pkl.get(int(step))
            if src and src.is_file():
                shutil.copy2(src, out_best)

    wrap_fn = functools.partial(pg_wrapper.wrap_for_brax_training, full_reset=True)
    _, params_final, _ = brax_ppo.train(
        environment=env, eval_env=eval_env, wrap_env_fn=wrap_fn,
        num_timesteps=args.timesteps, num_evals=args.num_evals, reward_scaling=1.0, episode_length=300,
        normalize_observations=True, action_repeat=1, unroll_length=20, num_minibatches=32,
        num_updates_per_batch=4, discounting=0.99, learning_rate=args.lr, entropy_cost=args.ent,
        num_envs=args.num_envs, batch_size=256, network_factory=make_networks_a,
        progress_fn=progress, policy_params_fn=save_ckpt,
        restore_params=p_ws_a, restore_value_fn=False, seed=args.seed,
    )
    with open(out_last, "wb") as f: pickle.dump(params_final, f)
    if not out_best.is_file():
        shutil.copy2(out_last, out_best)

    # 100 % fuskfri C-utvärdering med EXAKT SAMMA 10 starter vid både 1 000 Hz och 500 Hz (Astra Omg2 §7A+C)!
    utfall = {}
    for et, pkl_p in [("ws0", ws_a_path), ("best", out_best), ("last", out_last)]:
        if not pkl_p.is_file(): continue
        pa = pickle.load(open(pkl_p, "rb"))
        r1 = utvardera_tvakropps_strid_c(args.art, xml_par, u_a, u_b, pa, p_ws_b, n_prov=10, sim_dt_override=0.001)
        r2 = utvardera_tvakropps_strid_c(args.art, xml_par, u_a, u_b, pa, p_ws_b, n_prov=10, sim_dt_override=0.002)
        # Astra Omg3 §3.1: spara HELA 500 Hz-utvärderingen (inkl. alla frön, klubba/skaft/Jacobian) i JSON!
        r1["jamforelse_500hz_full"] = r2
        r1["jamforelse_500hz"] = {
            "up": r2["n_uppratt"], "n": r2["n_prov"], "nan": r2["n_nan_bad"],
            "vapen_imp": r2["medel_impuls_vapen_ns"], "spets_imp": r2["medel_impuls_spets_ns"],
            "klubba_imp": r2["medel_impuls_klubba_ns"], "klubba_traff": r2["n_klubba_traff"],
            "p90": r2["medel_p90_a"], "p90_jac": r2["medel_p90_jac_a"],
        }
        hz2_str = ""
        if getattr(args, "eval_2000hz", False):
            r3 = utvardera_tvakropps_strid_c(args.art, xml_par, u_a, u_b, pa, p_ws_b, n_prov=10, sim_dt_override=0.0005)
            r1["jamforelse_2000hz_full"] = r3
            hz2_str = f" | 2000Hz: up={r3['n_uppratt']}/10 klubba={r3['n_klubba_traff']}/10({r3['medel_impuls_klubba_ns']}Ns) p90={r3['medel_p90_a']} nan={r3['n_nan_bad']}"
        utfall[et] = r1
        print(
            f"  [ALT6256 FYSISK 1000Hz {args.art} {et:5s}] nmocap={r1['nmocap']} pen_ab={r1['n_init_pen_ab']} pen_mark={r1['n_init_pen_ground']} dold={r1['max_hidden_force']} "
            f"bad=(nf={r1['bad_nonfinite']},qa={r1['bad_qvel_a']},qb={r1['bad_qvel_b']}) "
            f"| up={r1['n_uppratt']}/10 vapen={r1['n_vapen_traff']}/10({r1['medel_impuls_vapen_ns']}Ns) spets={r1['n_spets_traff']}/10({r1['medel_impuls_spets_ns']}Ns) "
            f"klubba={r1['n_klubba_traff']}/10({r1['medel_impuls_klubba_ns']}Ns) "
            f"fot={r1['medel_impuls_fot_ns']}Ns p90={r1['medel_p90_a']}(jac={r1['medel_p90_jac_a']}) | 500Hz: up={r2['n_uppratt']}/10 spets={r2['medel_impuls_spets_ns']}Ns klubba={r2['n_klubba_traff']}/10({r2['medel_impuls_klubba_ns']}Ns) p90={r2['medel_p90_a']} nan={r2['n_nan_bad']}{hz2_str}",
            flush=True,
        )
    (ut_mapp / f"{slug}_alt6256_fysisk_eval.json").write_text(json.dumps(utfall, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"KLAR_ALT6256_FYSISK_{args.art.upper()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art", choices=list(VAG2_ROLLER.keys()))
    ap.add_argument("--torrprov-c", action="store_true", help="Kör 100 % fuskfritt lokalt MuJoCo C-baslinjeprov med frysta gångpolicyer")
    ap.add_argument("--n-prov", type=int, default=10)
    ap.add_argument("--sim-dt", type=float, default=0.001, help="Fysiktidssteg (0,001 s = 1 000 Hz referens per Astra Omg2 §7C)")
    ap.add_argument("--ws-dir", type=str, default=str(DIR / "varmstart"))
    ap.add_argument("--ws-a", type=str, default="", help="Valfri direkt sökväg till Djur A:s varmstart-.pkl")
    ap.add_argument("--timesteps", type=int, default=3_932_160)
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--num-evals", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--ent", type=float, default=0.0004)
    ap.add_argument("--seed", type=int, default=6256)
    ap.add_argument("--impl", choices=["jax", "warp"], default="warp")
    ap.add_argument("--naconmax", type=int, default=65536)
    ap.add_argument("--njmax", type=int, default=512)
    ap.add_argument("--slip-vikt", type=float, default=1.0, help="Multiplikator på fotglidskostnaden i strid (Alt 6297: 2,2 för strikt lågt glid)")
    ap.add_argument("--eval-2000hz", action="store_true", help="Kör även matchad 2 000 Hz C-konvergenskontroll efter träning (Astra Omg4 §3)")
    ap.add_argument("--ut-mapp", type=str, default="/content/work_alt6256_fysisk")
    args = ap.parse_args()

    rcfg = VAG2_ROLLER[args.art]
    u_a = _ladda_enkelt_artunderlag(args.art, rcfg["pkg"], rcfg["spec"])
    art_b = rcfg.get("art_b", args.art)
    u_b = u_a if art_b == args.art else _ladda_enkelt_artunderlag(art_b, rcfg.get("pkg_b", rcfg["pkg"]), rcfg.get("spec_b", rcfg["spec"]))
    ws_a = pathlib.Path(args.ws_a) if args.ws_a else (pathlib.Path(args.ws_dir) / rcfg["ws_a"])
    ws_b = pathlib.Path(args.ws_dir) / rcfg["ws_b"]
    xml_par = DIR / "xml" / rcfg["xml_par"]

    if args.torrprov_c:
        pa = _ladda_pkl_numpy(ws_a)
        pb = pa if ws_b == ws_a else _ladda_pkl_numpy(ws_b)
        r1 = utvardera_tvakropps_strid_c(args.art, xml_par, u_a, u_b, pa, pb, n_prov=args.n_prov, sim_dt_override=0.001)
        r2 = utvardera_tvakropps_strid_c(args.art, xml_par, u_a, u_b, pa, pb, n_prov=args.n_prov, sim_dt_override=0.002)
        print(
            f"[FYSISK TVÅKROPP C-BASLINJE {args.art}] nmocap={r1['nmocap']} pen_ab={r1['n_init_pen_ab']} pen_mark={r1['n_init_pen_ground']} "
            f"dold={r1['max_hidden_force']} | 1000Hz: up={r1['n_uppratt']}/{r1['n_prov']} spets={r1['n_spets_traff']}/{r1['n_prov']}({r1['medel_impuls_spets_ns']}Ns) "
            f"klubba={r1['n_klubba_traff']}/{r1['n_prov']}({r1['medel_impuls_klubba_ns']}Ns) "
            f"p90={r1['medel_p90_a']}(jac={r1['medel_p90_jac_a']}) nan={r1['n_nan_bad']} | 500Hz: up={r2['n_uppratt']}/{r2['n_prov']} spets={r2['n_spets_traff']}/{r2['n_prov']}({r2['medel_impuls_spets_ns']}Ns) "
            f"klubba={r2['n_klubba_traff']}/{r2['n_prov']}({r2['medel_impuls_klubba_ns']}Ns) "
            f"p90={r2['medel_p90_a']} nan={r2['n_nan_bad']}"
        )
        assert r1["nmocap"] == 0 and r1["n_init_pen_ab"] == 0 and r1["n_init_pen_ground"] == 0 and r1["max_hidden_force"] == 0.0 and r1["n_nan_bad"] == 0
        assert r2["nmocap"] == 0 and r2["n_init_pen_ab"] == 0 and r2["n_init_pen_ground"] == 0 and r2["max_hidden_force"] == 0.0 and r2["n_nan_bad"] == 0
    else:
        _kor_mjx_tvakropps_traning(args, rcfg, u_a, u_b, xml_par, ws_a, ws_b)


if __name__ == "__main__":
    main()
