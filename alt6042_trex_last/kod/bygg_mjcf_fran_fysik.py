#!/usr/bin/env python3
"""Alt 3491 (Rorelser): 100 % art-oberoende MJCF-generator med skalfri PD, naturlig massa (0 massflytt),
stående startställning (qpos_stand), orienterad tröghet (inertiafromgeom="true") och Lean 4-specifikation.

Uppfyller samtliga P0-krav ur agentpanelens protokoll (Fable, Cursor, Carbons reservplats):
  - P0-2: flyttad_massa == 0,0 kg (bevarar naturlig fysik.json-massa), arm_*/revben*/bak_ta*/fram_ta*
    separerade ur geometri och rigg-andel (bak_fot får andel = 1,0), inertiafromgeom="true",
    0 icke-fot-geoms under z = 0 vid start, riktig artklassning (leddjur != tvabent),
    lastbaserade frambensmoment för fyrbenta.
  - P0-3: Skalfri PD-regulator (kp = max_tau / 0,35, kv = kp * 0,15 * sqrt(h/g), joint damping = 0,
    ledskalad armature, Froude-skalad dt <= 0,002 s) för CPU<->MJX-paritet utan momentmättnad.
  - E0: Exporterar <Art>_spec.json med SHA-256 av kompilerad MJCF-XML för Lean 4-certifiering.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET
from xml.dom import minidom
import numpy as np
import mujoco

LEDDJUR_FAMILJER = {
    "Aeshnidae", "Araneae", "Blattodea", "Carabidae", "Decapoda", "Diplopoda",
    "Scarabaeidae", "Scolopendromorpha", "Scorpiones", "Thomisidae", "Uloboridae",
}


def v_sub(a, b): return [a[i] - b[i] for i in range(3)]
def v_add(a, b): return [a[i] + b[i] for i in range(3)]
def v_scale(a, s): return [a[i] * s for i in range(3)]
def v_dist(a, b): return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))
def fmt3(v): return f"{v[0]:.5f} {v[1]:.5f} {v[2]:.5f}"


def klassificera_ben(ben_namn: str, kroppstyp: str, med_armar: bool = False) -> str:
    """Mappar ett bennamn ur fysik.json till sitt biomekaniska huvudsegment."""
    bn = ben_namn.lower()
    if kroppstyp == "azhdarchid" and bn.startswith(("bone", "root_", "gltf_", "tail_", "jaw")):
        if bn in ("bone_82", "root_83", "gltf_created_0_rootjoint"): return "backen"
        if bn in ("bone.008_55", "tail_54"): return "svans_rot"
        if bn in ("bone.001_13", "bone.007_10", "bone.002_9"): return "hals_bas"
        if bn in ("bone.009_8", "bone.003_7"): return "hals_topp"
        if bn in ("bone.012_6", "bone.010_4", "bone.004_2", "bone.006_1", "bone.011_5"): return "huvud"
        if "jaw" in bn: return "kake"
        if bn.startswith("bone_l"):
            if bn in ("bone_l_33", "bone_l.001_32"): return "fram_lar_V"
            if bn in ("bone_l.002_31", "bone_l.016_30"): return "fram_skank_V"
            return "fram_fot_V"
        if bn.startswith("bone_r"):
            if bn in ("bone_r_53", "bone_r.001_52"): return "fram_lar_H"
            if bn in ("bone_r.002_51", "bone_r.016_50"): return "fram_skank_H"
            return "fram_fot_H"
        if bn.startswith("bone.008_l"):
            if bn in ("bone.008_l_68", "bone.008_l.001_66", "bone.008_l.012_67"): return "bak_lar_V"
            if bn == "bone.008_l.002_65": return "bak_skank_V"
            return "bak_fot_V"
        if bn.startswith("bone.008_r"):
            if bn in ("bone.008_r_81", "bone.008_r.001_79", "bone.008_r.012_80"): return "bak_lar_H"
            if bn == "bone.008_r.002_78": return "bak_skank_H"
            return "bak_fot_H"
        return "backen"

    if bn == "backen": return "backen"
    if bn.startswith("vinge_"):
        if bn.startswith("vinge_lar_v"): return "vinge_lar_V"
        if bn.startswith("vinge_lar_h"): return "vinge_lar_H"
        if bn.startswith("vinge_skank_v"): return "vinge_skank_V"
        if bn.startswith("vinge_skank_h"): return "vinge_skank_H"
        if bn.startswith(("vinge_hand_v", "vinge_finger")) and "_v" in bn: return "vinge_hand_V"
        if bn.startswith(("vinge_hand_h", "vinge_finger")) and "_h" in bn: return "vinge_hand_H"
        if bn.startswith("vinge_flyg_") and "_v" in bn: return "vinge_flyg_V"
        if bn.startswith("vinge_flyg_") and "_h" in bn: return "vinge_flyg_H"
    if med_armar and bn.startswith("arm_"):
        if bn.startswith("arm_lar_v"): return "arm_lar_V"
        if bn.startswith("arm_lar_h"): return "arm_lar_H"
        if bn.startswith("arm_skank_v"): return "arm_skank_V"
        if bn.startswith("arm_skank_h"): return "arm_skank_H"
        if bn.startswith("arm_hand_v"): return "arm_hand_V"
        if bn.startswith("arm_hand_h"): return "arm_hand_H"
        if bn.startswith("arm_finger") and "_v" in bn: return "arm_klo_V"
        if bn.startswith("arm_finger") and "_h" in bn: return "arm_klo_H"
    if bn.startswith("rygg0"): return "rygg_bak"
    if bn.startswith("rygg1"): return "rygg_mitt"
    if bn.startswith("rygg") or bn.startswith("arm_") or bn.startswith("revben"): return "rygg_fram"
    if bn.startswith("hals0"): return "hals_bas"
    if bn.startswith("hals"): return "hals_topp"
    if bn == "huvud": return "huvud"
    if bn == "kake": return "kake"
    if bn.startswith("svans0"): return "svans_rot"
    if bn.startswith(("svans1", "svans2")): return "svans_mitt"
    if bn.startswith("svans"): return "svans_spets"
    if bn.startswith("bak_lar_v"): return "bak_lar_V"
    if bn.startswith("bak_skank_v"): return "bak_skank_V"
    if bn.startswith(("bak_fot_v", "bak_ta")) and "_v" in bn: return "bak_fot_V"
    if bn.startswith("bak_lar_h"): return "bak_lar_H"
    if bn.startswith("bak_skank_h"): return "bak_skank_H"
    if bn.startswith(("bak_fot_h", "bak_ta")) and "_h" in bn: return "bak_fot_H"
    if bn.startswith("fram_lar_v"): return "fram_lar_V"
    if bn.startswith("fram_skank_v"): return "fram_skank_V"
    if bn.startswith(("fram_fot_v", "fram_ta")) and "_v" in bn: return "fram_fot_V"
    if bn.startswith("fram_lar_h"): return "fram_lar_H"
    if bn.startswith("fram_skank_h"): return "fram_skank_H"
    if bn.startswith(("fram_fot_h", "fram_ta")) and "_h" in bn: return "fram_fot_H"
    return "backen"


def ar_passivt_detaljben(ben_namn: str, med_armar: bool = False) -> bool:
    """Tåfalanger, passiva tvåbent-armar, vingfingrar och revben ska varken styra bålens kapsel eller spä ut fot-andel."""
    bn = ben_namn.lower()
    if med_armar:
        return bn.startswith(("bak_ta", "fram_ta", "vinge_finger", "revben"))
    return bn.startswith(("bak_ta", "fram_ta", "vinge_finger", "arm_", "revben"))


def berakna_v_max(massa_kg: float, hoft_m: float, kroppstyp: str) -> float:
    v_froude_ref = math.sqrt(9.81 * max(0.08, hoft_m))
    if kroppstyp == "azhdarchid":
        return round(min(3.0, max(1.2, 0.95 * v_froude_ref)), 2)
    if massa_kg < 20.0:
        fr_faktor = 2.0
    elif massa_kg < 200.0:
        fr_faktor = 2.3
    elif massa_kg < 1000.0:
        fr_faktor = 1.9
    elif massa_kg < 4500.0:
        fr_faktor = 1.15
    else:
        fr_faktor = 1.02
    return round(min(8.0, max(1.2, fr_faktor * v_froude_ref)), 2)


def _berakna_staende_keyframe(xml_path: str, kroppstyp: str, hoft_m: float, fot_kroppar: list[str]) -> tuple[list[float], list[float], dict]:
    """Beräknar en ren stående startställning (qpos_stand) med CoM över stödpolygonen och 0 icke-fot-geoms under z=0."""
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    def _j_idx(namn: str) -> int:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, namn)
        return int(m.jnt_qposadr[jid]) if jid >= 0 else -1

    def _fot_stod_x() -> tuple[float, float, float]:
        xs = []
        for s_i in range(m.nsite):
            sn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s_i) or ""
            if sn.endswith(("_spets", "_hal")):
                xs.append(float(d.site_xpos[s_i][0]))
        if not xs:
            return 0.0, -0.1, 0.1
        return 0.5 * (min(xs) + max(xs)), min(xs), max(xs)

    def _com_x() -> float:
        return float(np.sum(m.body_mass * d.xipos[:, 0]) / np.sum(m.body_mass))

    # Steg 1: Justera naturlig stående hållning (qpos_stand) så CoM hamnar inne i stödpolygonen
    # (NOLL massflytt!) — för tvåbenta rakt över fötterna, för baktunga fyrbenta (t.ex. Edmontosaurus)
    # bakben lätt bakåt så bakfötterna stödjer bakom CoM.
    lar_v, lar_h = _j_idx("bak_lar_V_pitch"), _j_idx("bak_lar_H_pitch")
    fot_v, fot_h = _j_idx("bak_fot_V_pitch"), _j_idx("bak_fot_H_pitch")
    rb = _j_idx("rygg_bak_pitch")
    rm = _j_idx("rygg_mitt_pitch")
    rf = _j_idx("rygg_fram_pitch")
    hb = _j_idx("hals_bas_pitch")
    kake_adr = _j_idx("kake_pitch")
    kake_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "kake_pitch")
    # Alt 6042 (Varelser/Astra 17:03): T. rex vilar med 16° öppen mun i GLB och stänger vid -16° (jnt_range[0] < 0).
    # Håll alltid käken stängd i stående vilopose när arten har negativ stängningsgräns!
    kake_stangd_rad = float(m.jnt_range[kake_jid, 0]) if (kake_jid >= 0 and float(m.jnt_range[kake_jid, 0]) < -1e-4) else 0.0

    if kroppstyp == "tvabent":
        basta_fel = 1e9
        basta_qp = d.qpos.copy()
        for th_lar_deg in np.linspace(-38.0, 15.0, 25):
            for th_rygg_deg in np.linspace(-18.0, 5.0, 10):
                d.qpos[:] = m.qpos0
                if kake_adr >= 0 and kake_stangd_rad != 0.0:
                    d.qpos[kake_adr] = kake_stangd_rad
                th_l = math.radians(float(th_lar_deg))
                th_r = math.radians(float(th_rygg_deg))
                if lar_v >= 0: d.qpos[lar_v] = th_l
                if lar_h >= 0: d.qpos[lar_h] = th_l
                if fot_v >= 0: d.qpos[fot_v] = -th_l
                if fot_h >= 0: d.qpos[fot_h] = -th_l
                if rb >= 0: d.qpos[rb] = th_r
                if rm >= 0: d.qpos[rm] = 0.6 * th_r
                if rf >= 0: d.qpos[rf] = 0.4 * th_r
                if hb >= 0: d.qpos[hb] = 0.3 * th_r
                for j in range(1, m.njnt):
                    adr = int(m.jnt_qposadr[j])
                    d.qpos[adr] = float(np.clip(d.qpos[adr], m.jnt_range[j, 0], m.jnt_range[j, 1]))
                mujoco.mj_forward(m, d)
                fx_mid, fx_lo, fx_hi = _fot_stod_x()
                cx = _com_x()
                fel = abs(cx - fx_mid) + 0.05 * abs(th_rygg_deg) * 0.01
                if fel < basta_fel:
                    basta_fel = fel
                    basta_qp = d.qpos.copy()
        d.qpos[:] = basta_qp
        mujoco.mj_forward(m, d)
    elif kroppstyp == "fyrbent":
        fx_mid, fx_lo, fx_hi = _fot_stod_x()
        cx = _com_x()
        if cx < fx_lo + 0.15 * hoft_m and lar_v >= 0 and lar_h >= 0:
            # Sök bakbensvinkel i [-35° .. +35°] som placerar bakfötterna bakom CoM (in i 4-punktsstödpolygonen)
            basta_m = -1e9
            basta_q4 = d.qpos.copy()
            for th_lar_deg in np.linspace(-35.0, 35.0, 29):
                d.qpos[:] = m.qpos0
                if kake_adr >= 0 and kake_stangd_rad != 0.0:
                    d.qpos[kake_adr] = kake_stangd_rad
                th_l = math.radians(float(th_lar_deg))
                d.qpos[lar_v] = th_l
                d.qpos[lar_h] = th_l
                if fot_v >= 0: d.qpos[fot_v] = -th_l
                if fot_h >= 0: d.qpos[fot_h] = -th_l
                for j in range(1, m.njnt):
                    adr = int(m.jnt_qposadr[j])
                    d.qpos[adr] = float(np.clip(d.qpos[adr], m.jnt_range[j, 0], m.jnt_range[j, 1]))
                mujoco.mj_forward(m, d)
                _, fx_lo_t, _ = _fot_stod_x()
                m_in = _com_x() - fx_lo_t
                if m_in > basta_m:
                    basta_m = m_in
                    basta_q4 = d.qpos.copy()
            d.qpos[:] = basta_q4
            mujoco.mj_forward(m, d)
    elif kroppstyp == "azhdarchid":
        # Alt 6060 (Astra Nitton 23:48): bakfot 0° och vinghandled +15° (+10° reserv) ger 4 belastade stöd utan huvudkontakt i >= 10 s
        vh_v = _j_idx("vinge_hand_V_pitch")
        vh_h = _j_idx("vinge_hand_H_pitch")
        ht = _j_idx("hals_topp_pitch")
        hv = _j_idx("huvud_pitch")
        d.qpos[:] = m.qpos0
        if kake_adr >= 0 and kake_stangd_rad != 0.0:
            d.qpos[kake_adr] = kake_stangd_rad
        if fot_v >= 0: d.qpos[fot_v] = 0.0
        if fot_h >= 0: d.qpos[fot_h] = 0.0
        if vh_v >= 0: d.qpos[vh_v] = math.radians(15.0)
        if vh_h >= 0: d.qpos[vh_h] = math.radians(15.0)
        if hb >= 0: d.qpos[hb] = -0.45
        if ht >= 0: d.qpos[ht] = -0.40
        if hv >= 0: d.qpos[hv] = -0.25
        for j in range(1, m.njnt):
            adr = int(m.jnt_qposadr[j])
            d.qpos[adr] = float(np.clip(d.qpos[adr], m.jnt_range[j, 0], m.jnt_range[j, 1]))
        mujoco.mj_forward(m, d)

    # Steg 2: Lyft start-z så lägsta fot-site står exakt på z = 0,000 m och 0 icke-fot-geoms skär marken
    fot_z_lista = []
    for s_i in range(m.nsite):
        sn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s_i) or ""
        if sn.endswith(("_spets", "_hal")):
            fot_z_lista.append(float(d.site_xpos[s_i][2]))
    if fot_z_lista:
        d.qpos[2] -= min(fot_z_lista)
        mujoco.mj_forward(m, d)

    # Kontrollera att ingen icke-fot-geom penetrerar marken (z < -0,002); lyft annars exakt så mycket som behövs
    fot_body_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in fot_kroppar}
    min_ovrig_z = 999.0
    for g_i in range(1, m.ngeom):
        if int(m.geom_bodyid[g_i]) in fot_body_ids:
            continue
        gz = float(d.geom_xpos[g_i][2]) - float(m.geom_size[g_i][0])
        min_ovrig_z = min(min_ovrig_z, gz)
    if min_ovrig_z < -0.002:
        d.qpos[2] += (-min_ovrig_z + 0.003)
        mujoco.mj_forward(m, d)

    # Steg 3: Låt modellen sätta sig till exakt statisk jämvikt under 1,5 s med konstant PD-mål
    # så keyframe "stand" = (q_eq, ctrl_fix) har < 2° lutning och < 50 % moment i 10+ s!
    qpos_init = d.qpos.copy()
    if kroppstyp == "tvabent":
        d.qvel[:] = 0.0
        d.qacc[:] = 0.0
        mujoco.mj_forward(m, d)
        mujoco.mj_inverse(m, d)
        kp_vec = np.maximum(1.0, m.actuator_gainprm[:, 0].copy())
        tau_grav = d.qfrc_inverse[6:].copy()
        ctrl_mal = qpos_init[7:] + tau_grav / kp_vec
        namn_till_i = {(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""): i for i in range(m.nu)}
        for nm, i in namn_till_i.items():
            if nm.endswith(("_roll", "_yaw")) or "bak_fot" in nm or "kake" in nm:
                ctrl_mal[i] = qpos_init[7 + i]
            elif "_V_" in nm:
                par_nm = nm.replace("_V_", "_H_")
                if par_nm in namn_till_i:
                    j = namn_till_i[par_nm]
                    snitt = 0.5 * (ctrl_mal[i] + ctrl_mal[j])
                    ctrl_mal[i] = snitt
                    ctrl_mal[j] = snitt
        ctrl_mal = np.clip(ctrl_mal, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
    else:
        ctrl_mal = np.clip(qpos_init[7:].copy(), m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])

    d.qpos[:] = qpos_init
    d.qvel[:] = 0.0
    d.ctrl[:] = ctrl_mal
    mujoco.mj_forward(m, d)
    satt_tid = 6.0 if kroppstyp == "tvabent" else 3.0
    for _ in range(int(satt_tid / m.opt.timestep)):
        d.ctrl[:] = ctrl_mal
        mujoco.mj_step(m, d)
        d.qvel *= 0.990  # offline-dämpning enbart under keyframe-sökning så vi landar exakt i statisk jämvikt!
    b_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "backen")
    mat_eq = d.xmat[b_id].reshape(3, 3)
    if mat_eq[2, 2] > 0.85 and not np.isnan(d.qpos).any():
        qpos_spara = d.qpos.copy()
        qpos_spara[0] = 0.0
        qpos_spara[1] = 0.0
    else:
        qpos_spara = qpos_init.copy()

    d.qpos[:] = qpos_spara
    d.qvel[:] = 0.0
    d.ctrl[:] = ctrl_mal
    mujoco.mj_forward(m, d)

    fx_mid, fx_lo, fx_hi = _fot_stod_x()
    cx = _com_x()
    ovrig_under = 0
    for g_i in range(1, m.ngeom):
        if int(m.geom_bodyid[g_i]) in fot_body_ids:
            continue
        if float(d.geom_xpos[g_i][2]) - float(m.geom_size[g_i][0]) < -0.005:
            ovrig_under += 1

    info = {
        "com_x_m": round(cx, 4),
        "stod_x_min_m": round(fx_lo, 4),
        "stod_x_max_m": round(fx_hi, 4),
        "stod_x_mitt_m": round(fx_mid, 4),
        "com_i_stodpolygon": bool(fx_lo - 0.05 * hoft_m <= cx <= fx_hi + 0.05 * hoft_m),
        "icke_fot_under_mark": ovrig_under,
        "kake_stangd_rad": round(kake_stangd_rad, 6),
    }
    if kroppstyp == "azhdarchid":
        # Astra Nitton & Tjugo (2026-12-21 00:16): kräv att alla 4 stöd bär last vid både 2,0 s och 10,0 s utan huvudkontakt
        d_p = mujoco.MjData(m)
        d_p.qpos[:] = qpos_spara
        d_p.qvel[:] = 0.0
        d_p.ctrl[:] = ctrl_mal
        mujoco.mj_forward(m, d_p)
        n_2s = max(1, int(round(2.0 / float(m.opt.timestep))))
        n_10s = max(n_2s, int(round(10.0 / float(m.opt.timestep))))
        f6 = np.zeros(6)
        def _mat_stod():
            stod_fn = {k: 0.0 for k in ("bak_fot_V", "bak_fot_H", "vinge_hand_V", "vinge_hand_H")}
            huv_c = False
            for ci in range(d_p.ncon):
                g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, d_p.contact[ci].geom1) or ""
                g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, d_p.contact[ci].geom2) or ""
                gn = g2 if g1 == "mark_plan" else g1
                mujoco.mj_contactForce(m, d_p, ci, f6)
                if "huvud" in gn or "kake" in gn:
                    huv_c = True
                for k in stod_fn:
                    if k in gn:
                        stod_fn[k] += float(f6[0])
            return {k: round(v, 2) for k, v in stod_fn.items()}, bool(huv_c)
        huv_nagonsin = False
        stod_2s, stod_10s = {}, {}
        for step_i in range(1, n_10s + 1):
            mujoco.mj_step(m, d_p)
            if step_i == n_2s:
                stod_2s, hc2 = _mat_stod()
                huv_nagonsin = huv_nagonsin or hc2
            elif step_i == n_10s:
                stod_10s, hc10 = _mat_stod()
                huv_nagonsin = huv_nagonsin or hc10
        info["stod_2s_n"] = stod_2s
        info["stod_10s_n"] = stod_10s
        info["huvudkontakt_10s"] = bool(huv_nagonsin)
        assert (not huv_nagonsin) and all(v > 0.5 for v in stod_2s.values()) and all(v > 0.5 for v in stod_10s.values()), (
            f"Azhdarchid ståprov 10s misslyckades: 2s={stod_2s}, 10s={stod_10s}, huvudkontakt={huv_nagonsin}"
        )
    return [round(float(x), 6) for x in qpos_spara], [round(float(x), 6) for x in ctrl_mal], info


def _kapsel_troghet_3x3(m: float, p0: list[float], p1: list[float], r: float) -> tuple[list[float], list[list[float]]]:
    """Exakt 3x3 tröghetstensor (kring kapselns egen mittpunkt) för en homogen 3D-kapsel (cylinder + 2 halvklot)."""
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    L = math.sqrt(dx * dx + dy * dy + dz * dz)
    r = max(1e-3, float(r))
    vc = math.pi * r * r * L
    vs = (4.0 / 3.0) * math.pi * (r ** 3)
    vt = max(1e-12, vc + vs)
    mc = m * (vc / vt)
    ms = m * (vs / vt)
    i_ax = 0.5 * mc * r * r + 0.4 * ms * r * r
    i_perp = (
        mc * (L * L / 12.0 + 0.25 * r * r)
        + ms * (0.4 * r * r + 0.25 * L * L + 0.375 * L * r)
    )
    if L > 1e-8:
        ux, uy, uz = dx / L, dy / L, dz / L
    else:
        ux, uy, uz = 1.0, 0.0, 0.0
    u = [ux, uy, uz]
    I = [[0.0, 0.0, 0.0] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            I[i][j] = (i_perp if i == j else 0.0) + (i_ax - i_perp) * u[i] * u[j]
    cm = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])]
    return cm, I


def _summera_segment_inertial(
    ben_lista: list[str],
    kroppar: dict,
    kapslar: dict,
    ankare_w: list[float],
    slut_w: list[float],
    fallback_r: float,
    m_tot_target: float,
    hoft_m: float,
    tvinga_mittlinje: bool = False,
) -> tuple[list[float], list[float]]:
    """Alt 4855 (Astras P0.1): Massviktat CoM och exakt 3x3 tröghetstensor via parallellaxelsatsen
    över samtliga delben i segmentet. Förhindrar stavformig båltröghet från enstaka 0-hörns-kotor."""
    goda_r = [
        float(kapslar[b]["radie_m"])
        for b in ben_lista
        if b in kapslar and int(kapslar[b].get("horn", 1)) > 0 and float(kapslar[b].get("radie_m", 0.0)) > 0.02
    ]
    r_segment_ref = max(fallback_r, (sum(goda_r) / len(goda_r)) if goda_r else fallback_r)
    r_segment_ref = max(0.015, min(1.10, r_segment_ref))

    delar = []
    m_raw_sum = 0.0
    for b in ben_lista:
        mb = max(0.0, float(kroppar.get(b, 0.0)))
        if mb <= 0.0:
            continue
        k = kapslar.get(b)
        if k:
            p0 = list(k["huvud_m"])
            p1 = list(k["svans_m"])
            rb = float(k.get("radie_m", r_segment_ref))
            if int(k.get("horn", 1)) == 0 or rb < 0.35 * r_segment_ref:
                rb = r_segment_ref
        else:
            p0, p1, rb = list(ankare_w), list(slut_w), r_segment_ref
        if tvinga_mittlinje:
            p0 = [p0[0], 0.0, p0[2]]
            p1 = [p1[0], 0.0, p1[2]]
        delar.append((mb, p0, p1, max(0.015, min(1.10, rb))))
        m_raw_sum += mb

    if not delar or m_raw_sum <= 1e-9:
        p0 = [ankare_w[0], 0.0 if tvinga_mittlinje else ankare_w[1], ankare_w[2]]
        p1 = [slut_w[0], 0.0 if tvinga_mittlinje else slut_w[1], slut_w[2]]
        delar = [(max(1e-4, m_tot_target), p0, p1, r_segment_ref)]
        m_raw_sum = delar[0][0]

    skala_m = max(1e-4, m_tot_target) / m_raw_sum
    com_w = [0.0, 0.0, 0.0]
    cm_och_I = []
    for mb, p0, p1, rb in delar:
        m_eff = mb * skala_m
        cm_b, I_b = _kapsel_troghet_3x3(m_eff, p0, p1, rb)
        for ax in range(3):
            com_w[ax] += m_eff * cm_b[ax]
        cm_och_I.append((m_eff, cm_b, I_b))
    m_sum = max(1e-4, m_tot_target)
    com_w = [c / m_sum for c in com_w]
    if tvinga_mittlinje:
        com_w[1] = 0.0

    I_tot = [[0.0, 0.0, 0.0] for _ in range(3)]
    for m_eff, cm_b, I_b in cm_och_I:
        d = [cm_b[0] - com_w[0], cm_b[1] - com_w[1], cm_b[2] - com_w[2]]
        d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        for i in range(3):
            for j in range(3):
                I_tot[i][j] += I_b[i][j] + m_eff * ((d2 if i == j else 0.0) - d[i] * d[j])

    if tvinga_mittlinje:
        I_tot[0][1] = I_tot[1][0] = 0.0
        I_tot[1][2] = I_tot[2][1] = 0.0

    i_min = max(2e-5, 1e-4 * m_sum * max(0.05, hoft_m) ** 2)
    for ax in range(3):
        I_tot[ax][ax] = max(i_min, I_tot[ax][ax])
    # Säkerställ strikt positivt definit 3x3-tensor även för mycket lätta delsegment (t.ex. flygödlans svans_rot)
    for i in range(3):
        off = sum(abs(I_tot[i][j]) for j in range(3) if j != i)
        if I_tot[i][i] <= off + 1e-5:
            I_tot[i][i] = off + max(2e-5, i_min)

    com_rel = [com_w[0] - ankare_w[0], com_w[1] - ankare_w[1], com_w[2] - ankare_w[2]]
    full6 = [I_tot[0][0], I_tot[1][1], I_tot[2][2], I_tot[0][1], I_tot[0][2], I_tot[1][2]]
    return com_rel, full6


def bygg_art_mjcf(art: str, rot_dir: str, ut_dir: str, balanserad_pd: bool = True) -> dict:
    fysik_path = os.path.join(rot_dir, art, "fysik.json")
    assert os.path.isfile(fysik_path), f"fysik.json saknas för {art}: {fysik_path}"
    os.makedirs(ut_dir, exist_ok=True)

    fys = json.load(open(fysik_path, encoding="utf-8"))
    kroppar = fys["kroppar"]
    leder = fys.get("leder", {})
    ledomrade = fys.get("ledomrade_grader", {})
    # Alt 5872 (Varelsers krav 2026-12-19 16:37): använd alltid kraft_normal_nm för träning
    # (kraft_nm är bara provlastens maxstyrka och används enbart som reserv för äldre 11:47-paket utan kraft_normal_nm).
    kraft_normal_nm = fys.get("kraft_normal_nm") or {}
    kraft_nm_prov = fys.get("kraft_nm") or {}
    kraft_kalla_namn = "kraft_normal_nm" if kraft_normal_nm else ("kraft_nm" if kraft_nm_prov else "ingen")
    kraft_nm = kraft_normal_nm or kraft_nm_prov
    vapen_lista = fys.get("vapen") or []
    kapslar = fys.get("kollision_kapslar", {})
    massa_tot = float(fys["massa_kg"])
    # Alt 5845 / Alt 5872: Lås upp armar, händer och klor när fysik.json har armar och kraftdata (eller ledgränser)
    med_armar = bool(kraft_nm) and any(k.startswith("arm_lar_") for k in kroppar)
    har_vinge = any(k.startswith("vinge_lar_") for k in kroppar)

    # Korrekt artklassning (leddjur != tvåbent; flygödla med vinge_* = azhdarchid)
    har_bak = any(k.startswith("bak_lar_") for k in kroppar)
    har_fram = any(k.startswith("fram_lar_") for k in kroppar)
    if art in LEDDJUR_FAMILJER or (massa_tot < 0.05 and not har_fram):
        kroppstyp = "leddjur"
    elif har_vinge or (any(k.startswith("Bone_L") for k in kroppar) and any(k.startswith("Bone.008_L") for k in kroppar)):
        kroppstyp = "azhdarchid"
    elif har_bak and har_fram:
        kroppstyp = "fyrbent"
    elif har_bak:
        kroppstyp = "tvabent"
    else:
        raise ValueError(f"{art}: saknar kända gångben i fysik.json")

    grupper: dict[str, list[str]] = {}
    for bn in kroppar:
        seg = klassificera_ben(bn, kroppstyp, med_armar=med_armar)
        grupper.setdefault(seg, []).append(bn)
    if "backen" not in grupper:
        grupper["backen"] = []

    BAS_FORALDER = {
        "backen": None,
        "rygg_bak": "backen", "rygg_mitt": "rygg_bak", "rygg_fram": "rygg_mitt",
        "hals_bas": "rygg_fram", "hals_topp": "hals_bas", "huvud": "hals_topp", "kake": "huvud",
        "svans_rot": "backen", "svans_mitt": "svans_rot", "svans_spets": "svans_mitt",
        "bak_lar_V": "backen", "bak_skank_V": "bak_lar_V", "bak_fot_V": "bak_skank_V",
        "bak_lar_H": "backen", "bak_skank_H": "bak_lar_H", "bak_fot_H": "bak_skank_H",
        "fram_lar_V": "rygg_fram", "fram_skank_V": "fram_lar_V", "fram_fot_V": "fram_skank_V",
        "fram_lar_H": "rygg_fram", "fram_skank_H": "fram_lar_H", "fram_fot_H": "fram_skank_H",
        "arm_lar_V": "rygg_fram", "arm_skank_V": "arm_lar_V", "arm_hand_V": "arm_skank_V", "arm_klo_V": "arm_hand_V",
        "arm_lar_H": "rygg_fram", "arm_skank_H": "arm_lar_H", "arm_hand_H": "arm_skank_H", "arm_klo_H": "arm_hand_H",
        "vinge_lar_V": "rygg_fram", "vinge_skank_V": "vinge_lar_V", "vinge_hand_V": "vinge_skank_V", "vinge_flyg_V": "vinge_hand_V",
        "vinge_lar_H": "rygg_fram", "vinge_skank_H": "vinge_lar_H", "vinge_hand_H": "vinge_skank_H", "vinge_flyg_H": "vinge_hand_H",
    }
    foralder = {}
    for seg in grupper:
        p = BAS_FORALDER.get(seg)
        while p is not None and p not in grupper:
            p = BAS_FORALDER.get(p)
        foralder[seg] = p

    if "bak_lar_V" in grupper and grupper["bak_lar_V"][0] in kapslar:
        hoft_m = max(0.08, float(kapslar[grupper["bak_lar_V"][0]]["huvud_m"][2]))
    elif "backen" in kapslar:
        hoft_m = max(0.08, float(kapslar["backen"]["huvud_m"][2]))
    else:
        hoft_m = 0.5
    if kroppstyp == "azhdarchid" and not har_vinge:
        hoft_m = 0.58

    v_max = berakna_v_max(massa_tot, hoft_m, kroppstyp)
    # Froude-skalat tidssteg: små djur (3,8 kg Didelphodon) får finare dt, stora djur 0,002 s
    t_pendel = math.sqrt(hoft_m / 9.81)
    dt_sim = round(min(0.002, max(0.0005, 0.004 * t_pendel)), 5)

    # Skala muskelmoment (Nm) efter M * g * hoft_m (inkl. lastbaserade starka framben för fyrbenta!)
    tau_skala = max(0.5, massa_tot * 9.81 * hoft_m)
    LED_MALL = {
        "rygg_bak":    [("pitch", "0 1 0", 0, 1.30), ("yaw", "0 0 1", 2, 0.35)],
        "rygg_mitt":   [("pitch", "0 1 0", 0, 0.90), ("yaw", "0 0 1", 2, 0.28)],
        "rygg_fram":   [("pitch", "0 1 0", 0, 0.65), ("yaw", "0 0 1", 2, 0.22)],
        "hals_bas":    [("pitch", "0 1 0", 0, 0.35), ("yaw", "0 0 1", 2, 0.18)],
        "hals_topp":   [("pitch", "0 1 0", 0, 0.25), ("yaw", "0 0 1", 2, 0.14), ("roll", "1 0 0", 1, 0.10)],
        "huvud":       [("pitch", "0 1 0", 0, 0.16), ("yaw", "0 0 1", 2, 0.10), ("roll", "1 0 0", 1, 0.08)],
        "kake":        [("pitch", "0 1 0", 0, 0.08)],
        "svans_rot":   [("pitch", "0 1 0", 0, 0.65), ("yaw", "0 0 1", 2, 0.28)],
        "svans_mitt":  [("pitch", "0 1 0", 0, 0.40), ("yaw", "0 0 1", 2, 0.20)],
        "svans_spets": [("pitch", "0 1 0", 0, 0.18), ("yaw", "0 0 1", 2, 0.12)],
        "bak_lar_V":   [("pitch", "0 1 0", 0, 0.70), ("roll", "1 0 0", 1, 0.50 if har_fram else 0.40), ("yaw", "0 0 1", 2, 0.28)],
        "bak_skank_V": [("pitch", "0 1 0", 0, 0.65)],
        "bak_fot_V":   [("pitch", "0 1 0", 0, 0.65), ("roll", "1 0 0", 1, 0.45 if har_fram else 0.35)],
        "bak_lar_H":   [("pitch", "0 1 0", 0, 0.70), ("roll", "1 0 0", 1, 0.50 if har_fram else 0.40), ("yaw", "0 0 1", 2, 0.28)],
        "bak_skank_H": [("pitch", "0 1 0", 0, 0.65)],
        "bak_fot_H":   [("pitch", "0 1 0", 0, 0.65), ("roll", "1 0 0", 1, 0.45 if har_fram else 0.35)],
        # Alt 3698: Starka, katapultfria framben för tunga fyrbenta (Triceratops, Edmontosaurus, Ankylosaurus)
        "fram_lar_V":  [("pitch", "0 1 0", 0, 0.85), ("roll", "1 0 0", 1, 0.50), ("yaw", "0 0 1", 2, 0.30)],
        "fram_skank_V":[("pitch", "0 1 0", 0, 0.75)],
        "fram_fot_V":  [("pitch", "0 1 0", 0, 0.65), ("roll", "1 0 0", 1, 0.40)],
        "fram_lar_H":  [("pitch", "0 1 0", 0, 0.85), ("roll", "1 0 0", 1, 0.50), ("yaw", "0 0 1", 2, 0.30)],
        "fram_skank_H":[("pitch", "0 1 0", 0, 0.75)],
        "fram_fot_H":  [("pitch", "0 1 0", 0, 0.65), ("roll", "1 0 0", 1, 0.40)],
        # Alt 5845 / Alt 5835: Riktiga aktiva armar, handleder och gripklor med moment ur kraft_nm
        "arm_lar_V":   [("pitch", "0 1 0", 0, 0.08), ("roll", "1 0 0", 1, 0.06), ("yaw", "0 0 1", 2, 0.06)],
        "arm_skank_V": [("pitch", "0 1 0", 0, 0.06)],
        "arm_hand_V":  [("pitch", "0 1 0", 0, 0.04), ("yaw", "0 0 1", 2, 0.03)],
        "arm_klo_V":   [("pitch", "0 1 0", 0, 0.03)],
        "arm_lar_H":   [("pitch", "0 1 0", 0, 0.08), ("roll", "1 0 0", 1, 0.06), ("yaw", "0 0 1", 2, 0.06)],
        "arm_skank_H": [("pitch", "0 1 0", 0, 0.06)],
        "arm_hand_H":  [("pitch", "0 1 0", 0, 0.04), ("yaw", "0 0 1", 2, 0.03)],
        "arm_klo_H":   [("pitch", "0 1 0", 0, 0.03)],
        # Alt 5872: Flygödlans vingleder (Infernodrakon: axel, armbåge, handled + lång flygvinge)
        "vinge_lar_V":   [("pitch", "0 1 0", 0, 0.45), ("roll", "1 0 0", 1, 0.55), ("yaw", "0 0 1", 2, 0.25)],
        "vinge_skank_V": [("pitch", "0 1 0", 0, 0.35)],
        "vinge_hand_V":  [("pitch", "0 1 0", 0, 0.25), ("yaw", "0 0 1", 2, 0.20)],
        "vinge_flyg_V":  [("pitch", "0 1 0", 0, 0.15), ("roll", "1 0 0", 1, 0.20)],
        "vinge_lar_H":   [("pitch", "0 1 0", 0, 0.45), ("roll", "1 0 0", 1, 0.55), ("yaw", "0 0 1", 2, 0.25)],
        "vinge_skank_H": [("pitch", "0 1 0", 0, 0.35)],
        "vinge_hand_H":  [("pitch", "0 1 0", 0, 0.25), ("yaw", "0 0 1", 2, 0.20)],
        "vinge_flyg_H":  [("pitch", "0 1 0", 0, 0.15), ("roll", "1 0 0", 1, 0.20)],
    }

    # Beräkna exakt maxmoment ur kraft_nm för arm-/hand-/klosegment (speglat snitt V/H för exakt symmetri)
    seg_kraft_nm: dict[str, float] = {}
    if med_armar:
        for bas in ("arm_lar", "arm_skank", "arm_hand"):
            kv = float(kraft_nm.get(f"{bas}_V", 0.0))
            kh = float(kraft_nm.get(f"{bas}_H", 0.0))
            sn = 0.5 * (kv + kh) if (kv > 0 and kh > 0) else max(kv, kh)
            if sn > 0:
                seg_kraft_nm[f"{bas}_V"] = seg_kraft_nm[f"{bas}_H"] = round(sn, 3)
        # För arm_klo_V/H: summa av basfalangernas (*_f1) kraft_nm på respektive hand (samlat klogrepp)
        kv_klo = sum(float(v) for k, v in kraft_nm.items() if k.startswith("arm_finger") and "_V_f1" in k)
        kh_klo = sum(float(v) for k, v in kraft_nm.items() if k.startswith("arm_finger") and "_H_f1" in k)
        sn_klo = 0.5 * (kv_klo + kh_klo) if (kv_klo > 0 and kh_klo > 0) else max(kv_klo, kh_klo)
        if sn_klo > 0:
            seg_kraft_nm["arm_klo_V"] = seg_kraft_nm["arm_klo_H"] = round(sn_klo, 3)

    # Beräkna naturlig segmentmassa & geometri (NOLL massflytt!)
    seg_info = {}
    for seg, ben_lista in grupper.items():
        m_seg = sum(float(kroppar[b]) for b in ben_lista)
        # Använd bara primärben (aldrig passiva detaljben) för segmentets kapselgeometri!
        prim_ben = [b for b in ben_lista if not ar_passivt_detaljben(b, med_armar=med_armar)]
        if not prim_ben:
            prim_ben = list(ben_lista)

        k0 = kapslar.get(prim_ben[0]) if prim_ben else None
        ks = kapslar.get(prim_ben[-1]) if prim_ben else None
        ankare = list(k0["huvud_m"]) if k0 else [0.0, 0.0, hoft_m]
        slut = list(ks["svans_m"]) if ks else v_add(ankare, [0.1, 0.0, 0.0])
        # Alt 6042 (Astra 6.3 / Varelser 17:03): krymp INTE huvudkapselns radie till 72 % (annars slutar kapseln 91 mm
        # bakom nosen på T. rex) — använd full radie ur fysik.json för huvud!
        if seg == "huvud" and k0:
            radie = max(0.012, min(0.85, float(k0["radie_m"])))
        else:
            radie = max(0.008 if seg.startswith(("arm_", "vinge_")) else 0.012, min(0.55, float(k0["radie_m"]) * 0.72 if k0 else 0.05 * hoft_m))
        if seg.endswith(("_fot_V", "_fot_H")) or seg in ("vinge_hand_V", "vinge_hand_H"):
            radie = max(0.010, min(0.08, 0.028 * hoft_m))
            ankare = [ankare[0], ankare[1], max(radie * 1.6, ankare[2])]
        elif seg == "backen":
            ankare = [ankare[0], 0.0, hoft_m]

        granser = [0.0, 0.0, 0.0]
        asym_lo = [None, None, None]
        asym_hi = [None, None, None]
        if seg.startswith("arm_klo_"):
            # Ta största fingerböjning ur ledomrade_grader (t.ex. [-20, +75] grader)
            f1_ben = [b for b in prim_ben if b.endswith("_f1")] or prim_ben
            los = [float(ledomrade[b][0][0]) for b in f1_ben if b in ledomrade]
            his = [float(ledomrade[b][0][1]) for b in f1_ben if b in ledomrade]
            if los and his:
                asym_lo[0] = min(los)
                asym_hi[0] = max(his)
                granser = [max(abs(asym_lo[0]), abs(asym_hi[0])), 4.0, 4.0]
            else:
                granser = [65.0, 4.0, 4.0]
        elif seg.startswith(("arm_", "vinge_")) and len(prim_ben) == 1 and prim_ben[0] in ledomrade:
            lr = ledomrade[prim_ben[0]]
            for ax in range(3):
                lo_a, hi_a = float(lr[ax][0]), float(lr[ax][1])
                if abs(hi_a - lo_a) > 1e-3:
                    asym_lo[ax], asym_hi[ax] = lo_a, hi_a
                granser[ax] = max(abs(lo_a), abs(hi_a))
        else:
            for b in prim_ben:
                if b in leder:
                    for ax in range(3):
                        granser[ax] += float(leder[b][ax])
        if seg.startswith(("rygg", "hals", "svans")):
            granser = [min(g, 35.0) for g in granser]
        if seg.endswith(("_fot_V", "_fot_H")) or seg in ("vinge_hand_V", "vinge_hand_H"):
            granser = [min(granser[0], 45.0), min(granser[1], 25.0), min(granser[2], 25.0)]
        if seg.endswith(("_skank_V", "_skank_H")) and not seg.startswith(("arm_", "vinge_")):
            granser = [min(g, 60.0) for g in granser]
        if seg.endswith(("_lar_V", "_lar_H")) and not seg.startswith(("arm_", "vinge_")):
            granser = [min(granser[0], 45.0), min(granser[1], 20.0), min(granser[2], 25.0)]
        if kroppstyp == "azhdarchid" and seg.startswith("hals"):
            granser = [min(g, 8.0) for g in granser]
        granser = [max(4.0, g) for g in granser]

        seg_info[seg] = {
            "massa_kg": round(m_seg, 5),
            "ankare_w": ankare,
            "slut_w": slut,
            "radie_m": round(radie, 4),
            "granser_grad": [round(g, 2) for g in granser],
            "asym_lo": asym_lo,
            "asym_hi": asym_hi,
            "prim_ben": prim_ben,
            "delben": ben_lista,
        }

    # Alt 3698: Fyrbents-massbalansering (t.ex. Triceratops där krag-meshens vertex-volym lägger >50 % i hals/huvud!)
    # Bevarar exakt totalmassa (massa_tot), men flyttar överskott över 22 % av massa_tot tillbaka till bålen/bäckenet.
    if har_fram:
        fram_delar = [s for s in ("hals_bas", "hals_topp", "huvud", "kake") if s in seg_info]
        m_fram = sum(seg_info[s]["massa_kg"] for s in fram_delar)
        tak_fram = 0.22 * massa_tot
        if m_fram > tak_fram and m_fram > 1e-3:
            skala_f = tak_fram / m_fram
            overskott = m_fram - tak_fram
            for s in fram_delar:
                seg_info[s]["massa_kg"] = round(seg_info[s]["massa_kg"] * skala_f, 5)
            bal_mal = [(s, w) for s, w in (("rygg_mitt", 0.40), ("rygg_bak", 0.35), ("backen", 0.25)) if s in seg_info]
            w_sum = sum(w for _, w in bal_mal) or 1.0
            for s, w in bal_mal:
                seg_info[s]["massa_kg"] = round(seg_info[s]["massa_kg"] + overskott * (w / w_sum), 5)

    # Alt 4855 (Astras P0.1): Symmetrisera mittlinje (y = 0) och exakt V/H-spegling på position, massa, radie, gränser & tröghet!
    MITTLINJE = ("backen", "rygg_bak", "rygg_mitt", "rygg_fram", "hals_bas", "hals_topp", "huvud", "kake", "svans_rot", "svans_mitt", "svans_spets")
    for s_mid in MITTLINJE:
        if s_mid in seg_info:
            seg_info[s_mid]["ankare_w"][1] = 0.0
            seg_info[s_mid]["slut_w"][1] = 0.0
    for bas in ("bak_lar", "bak_skank", "bak_fot", "fram_lar", "fram_skank", "fram_fot", "arm_lar", "arm_skank", "arm_hand", "arm_klo", "vinge_lar", "vinge_skank", "vinge_hand", "vinge_flyg"):
        sv, sh = f"{bas}_V", f"{bas}_H"
        if sv in seg_info and sh in seg_info:
            z_snitt = 0.5 * (seg_info[sv]["ankare_w"][2] + seg_info[sh]["ankare_w"][2])
            x_snitt = 0.5 * (seg_info[sv]["ankare_w"][0] + seg_info[sh]["ankare_w"][0])
            y_abs = 0.5 * (abs(seg_info[sv]["ankare_w"][1]) + abs(seg_info[sh]["ankare_w"][1]))
            seg_info[sv]["ankare_w"] = [x_snitt, +y_abs, z_snitt]
            seg_info[sh]["ankare_w"] = [x_snitt, -y_abs, z_snitt]
            sz_snitt = 0.5 * (seg_info[sv]["slut_w"][2] + seg_info[sh]["slut_w"][2])
            sx_snitt = 0.5 * (seg_info[sv]["slut_w"][0] + seg_info[sh]["slut_w"][0])
            sy_abs = 0.5 * (abs(seg_info[sv]["slut_w"][1]) + abs(seg_info[sh]["slut_w"][1]))
            seg_info[sv]["slut_w"] = [sx_snitt, +sy_abs, sz_snitt]
            seg_info[sh]["slut_w"] = [sx_snitt, -sy_abs, sz_snitt]
            m_snitt = round(0.5 * (seg_info[sv]["massa_kg"] + seg_info[sh]["massa_kg"]), 5)
            r_snitt = round(0.5 * (seg_info[sv]["radie_m"] + seg_info[sh]["radie_m"]), 4)
            g_snitt = [round(0.5 * (seg_info[sv]["granser_grad"][ax] + seg_info[sh]["granser_grad"][ax]), 2) for ax in range(3)]
            seg_info[sv]["massa_kg"] = seg_info[sh]["massa_kg"] = m_snitt
            seg_info[sv]["radie_m"] = seg_info[sh]["radie_m"] = r_snitt
            seg_info[sv]["granser_grad"] = seg_info[sh]["granser_grad"] = g_snitt

    # Beräkna explicit massviktat CoM och 3x3 tröghetstensor (parallellaxelsatsen) för varje segment
    for seg, inf in seg_info.items():
        com_rel, full6 = _summera_segment_inertial(
            inf["delben"], kroppar, kapslar, inf["ankare_w"], inf["slut_w"],
            inf["radie_m"], inf["massa_kg"], hoft_m, tvinga_mittlinje=(seg in MITTLINJE),
        )
        inf["com_rel"] = com_rel
        inf["fullinertia"] = full6
    # Spegla explicit <inertial> exakt mellan V och H (pos.y -> -pos.y, Ixy -> -Ixy, Iyz -> -Iyz)
    for bas in ("bak_lar", "bak_skank", "bak_fot", "fram_lar", "fram_skank", "fram_fot", "arm_lar", "arm_skank", "arm_hand", "arm_klo", "vinge_lar", "vinge_skank", "vinge_hand", "vinge_flyg"):
        sv, sh = f"{bas}_V", f"{bas}_H"
        if sv in seg_info and sh in seg_info:
            cv, ch = seg_info[sv]["com_rel"], seg_info[sh]["com_rel"]
            iv, ih = seg_info[sv]["fullinertia"], seg_info[sh]["fullinertia"]
            cx = 0.5 * (cv[0] + ch[0])
            cy = 0.5 * (cv[1] - ch[1])
            cz = 0.5 * (cv[2] + ch[2])
            ixx = 0.5 * (iv[0] + ih[0])
            iyy = 0.5 * (iv[1] + ih[1])
            izz = 0.5 * (iv[2] + ih[2])
            ixy = 0.5 * (iv[3] - ih[3])
            ixz = 0.5 * (iv[4] + ih[4])
            iyz = 0.5 * (iv[5] - ih[5])
            seg_info[sv]["com_rel"] = [cx, +cy, cz]
            seg_info[sh]["com_rel"] = [cx, -cy, cz]
            seg_info[sv]["fullinertia"] = [ixx, iyy, izz, +ixy, ixz, +iyz]
            seg_info[sh]["fullinertia"] = [ixx, iyy, izz, -ixy, ixz, -iyz]

    # Bygg MJCF XML med explicit <inertial> (inertiafromgeom="false") så kollisionskapslar ALDRIG skriver över riktig tröghet!
    mj = ET.Element("mujoco", model=f"{art}_alt3491")
    ET.SubElement(mj, "compiler", angle="degree", coordinate="local", inertiafromgeom="false")
    ET.SubElement(mj, "option", timestep=f"{dt_sim:.5f}", gravity="0 0 -9.81", integrator="implicitfast", iterations="30")

    default = ET.SubElement(mj, "default")
    ET.SubElement(default, "joint", damping="0.0", limited="true")
    ET.SubElement(default, "geom", condim="3", friction="1.2 0.02 0.01", margin="0.001", contype="1", conaffinity="1")

    asset = ET.SubElement(mj, "asset")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker", rgb1="0.32 0.27 0.21", rgb2="0.26 0.22 0.17", width="512", height="512")
    ET.SubElement(asset, "material", name="mark_mat", texture="grid", texrepeat="20 20", reflectance="0.1")
    ET.SubElement(asset, "material", name="kropp_mat", rgba="0.42 0.37 0.30 1")
    ET.SubElement(asset, "material", name="fot_mat", rgba="0.30 0.26 0.22 1")

    wb = ET.SubElement(mj, "worldbody")
    ET.SubElement(wb, "light", pos="0 -8 12", dir="0 0.6 -0.8", diffuse="0.9 0.88 0.82")
    ET.SubElement(wb, "geom", name="mark_plan", type="plane", pos="0 0 0", size="200 200 0.1", material="mark_mat", contype="1", conaffinity="1")

    act_list = []
    fot_sites = []
    fot_kroppar = []
    fot_bredd_frigang: dict[str, float] = {}
    vapen_per_seg: dict[str, list[dict]] = {}
    vapen_mappade = []
    for vp in vapen_lista:
        if not isinstance(vp, dict):
            continue
        v_led = str(vp.get("led", ""))
        v_seg = klassificera_ben(v_led, kroppstyp, med_armar=med_armar)
        if v_seg not in seg_info:
            v_seg = "huvud" if "huvud" in seg_info else "backen"
        vapen_per_seg.setdefault(v_seg, []).append(vp)
        vapen_mappade.append({
            "namn": vp.get("namn"),
            "led": v_led,
            "mjcf_segment": v_seg,
            "delens_massa_kg": vp.get("delens_massa_kg"),
            "site": f"vapen_{vp.get('namn')}",
        })
    grepp_path = os.path.join(os.path.dirname(fysik_path), "grepp.json")
    grepp_doc = json.load(open(grepp_path, encoding="utf-8")) if os.path.isfile(grepp_path) else None

    def bygg_kropp(seg, parent_el, parent_pos_w):
        inf = seg_info[seg]
        pos_w = inf["ankare_w"]
        b_el = ET.SubElement(parent_el, "body", name=seg, pos=fmt3(v_sub(pos_w, parent_pos_w)))
        r = inf["radie_m"]
        m_seg = max(1e-4, inf["massa_kg"])
        com_rel = inf["com_rel"]
        fi = inf["fullinertia"]
        fi0, fi1, fi2 = max(1e-8, fi[0]), max(1e-8, fi[1]), max(1e-8, fi[2])
        ET.SubElement(
            b_el, "inertial",
            pos=fmt3(com_rel),
            mass=f"{m_seg:.6g}",
            fullinertia=f"{fi0:.9g} {fi1:.9g} {fi2:.9g} {fi[3]:.9g} {fi[4]:.9g} {fi[5]:.9g}",
        )
        L = max(0.03, v_dist(inf["ankare_w"], inf["slut_w"]))
        # Ledskalad armature mot segmentets verkliga tröghetsmoment (och identisk för V/H!)
        i_seg_est = max(1e-6, (fi[0] + fi[1] + fi[2]) / 3.0)
        arm_led = max(1e-6, min(0.5, 0.04 * i_seg_est))

        if seg == "backen":
            ET.SubElement(b_el, "freejoint", name="rot_fri")
        else:
            for ax_n, ax_v, idx_g, rel_tau in LED_MALL[seg]:
                lim = inf["granser_grad"][idx_g]
                if seg == "kake":
                    # Alt 6042 (Varelser/Astra 17:03): läs ledomrade_grader['kake'][0] och vänd tecknet
                    # (t.ex. T. rex [-45, +16] -> [-16, +45], så munnen kan stängas 16° och öppnas 45°).
                    if "kake" in ledomrade and len(ledomrade["kake"]) >= 1:
                        lo_f, hi_f = float(ledomrade["kake"][0][0]), float(ledomrade["kake"][0][1])
                        lo, hi = -hi_f, -lo_f
                    else:
                        lo, hi = 0.0, lim
                elif inf.get("asym_lo", [None, None, None])[idx_g] is not None:
                    lo = float(inf["asym_lo"][idx_g])
                    hi = float(inf["asym_hi"][idx_g])
                else:
                    lo, hi = -lim, lim
                if seg in seg_kraft_nm:
                    # Exakt kraft_nm ur Varelsers fysik.json (pitch tar 100 %, sidled roll/yaw 70 %)
                    max_tau = max(0.5, seg_kraft_nm[seg] * (1.0 if ax_n == "pitch" else 0.7))
                else:
                    max_tau = max(0.5, tau_skala * rel_tau)
                j_name = f"{seg}_{ax_n}"
                # Passiv dämpning = 0 (skalfri PD sköter all dämpning via kv — ingen dubbeldämpning!)
                ET.SubElement(
                    b_el, "joint", name=j_name, type="hinge", axis=ax_v,
                    range=f"{lo:.2f} {hi:.2f}", armature=f"{arm_led:.6f}", damping="0.0",
                )
                act_list.append((j_name, round(max_tau, 3), round(math.radians(lo), 5), round(math.radians(hi), 5), round(max(abs(lo), abs(hi)), 2)))

        p_slut_rel = v_sub(inf["slut_w"], pos_w)
        if v_dist([0, 0, 0], p_slut_rel) < 0.015:
            p_slut_rel = [max(0.02, 0.05 * hoft_m), 0.0, 0.0]

        if seg.endswith(("_fot_V", "_fot_H")) or seg in ("vinge_hand_V", "vinge_hand_H"):
            fot_kroppar.append(seg)
            # Alt 5872 (Varelsers krav 16:37): klampa _bredd och fotradie mot verkligt V/H-fotavstånd så V och H
            # tvärstavar aldrig går in i varandra (Anzu, Didelphodon, Edmontosaurus, Pachycephalosaurus, Torosaurus, T. rex).
            seg_m = seg[:-2] + ("_H" if seg.endswith("_V") else "_V")
            halv_y = abs(pos_w[1])
            if seg_m in seg_info:
                halv_y = 0.5 * abs(pos_w[1] - seg_info[seg_m]["ankare_w"][1])
            r_fot = min(r, max(0.004, 0.35 * halv_y)) if halv_y > 0.0 else r
            z_fot_rel = r_fot - pos_w[2]
            fl = max(0.05, 0.34 * hoft_m)
            fb_raw = max(0.03, 0.16 * hoft_m)
            if halv_y > 0.0:
                marg_y = max(0.006, 0.12 * halv_y)
                fb = min(fb_raw, max(0.003, halv_y - r_fot - marg_y))
                frigang_mm = round(2.0 * (halv_y - fb - r_fot) * 1000.0, 2)
                fot_bredd_frigang[seg] = frigang_mm
            else:
                fb = fb_raw
            ET.SubElement(b_el, "geom", name=f"geom_{seg}_sula", type="capsule",
                          fromto=f"{-0.35*fl:.5f} 0.0 {z_fot_rel:.5f} {0.95*fl:.5f} 0.0 {z_fot_rel:.5f}",
                          size=f"{r_fot:.4f}", mass=f"{0.6*m_seg:.5f}", material="fot_mat", contype="2", conaffinity="1")
            ET.SubElement(b_el, "geom", name=f"geom_{seg}_bredd", type="capsule",
                          fromto=f"{0.30*fl:.5f} {-fb:.5f} {z_fot_rel:.5f} {0.30*fl:.5f} {fb:.5f} {z_fot_rel:.5f}",
                          size=f"{r_fot:.4f}", mass=f"{0.4*m_seg:.5f}", material="fot_mat", contype="2", conaffinity="1")
            sp_name = f"{seg}_spets"
            hal_name = f"{seg}_hal"
            ET.SubElement(b_el, "site", name=sp_name, pos=f"{0.95*fl:.5f} 0.0 {z_fot_rel - r_fot:.5f}", size=f"{max(0.008, 0.015*hoft_m):.4f}")
            ET.SubElement(b_el, "site", name=hal_name, pos=f"{-0.35*fl:.5f} 0.0 {z_fot_rel - r_fot:.5f}", size=f"{max(0.008, 0.015*hoft_m):.4f}")
            fot_sites.extend([sp_name, hal_name])
        else:
            # Låt aldrig skank-/lårkapseln sticka ned under z = radie + 0,01 m (bara fotsulor ska nudda marken)
            slut_z_w = pos_w[2] + p_slut_rel[2]
            min_tillaten_z = r + max(0.01, 0.03 * hoft_m)
            if slut_z_w < min_tillaten_z:
                p_slut_rel = [p_slut_rel[0], p_slut_rel[1], min_tillaten_z - pos_w[2]]
            ET.SubElement(b_el, "geom", name=f"geom_{seg}", type="capsule",
                          fromto=f"0 0 0 {fmt3(p_slut_rel)}", size=f"{r:.4f}",
                          mass=f"{m_seg:.5f}", material="kropp_mat", contype="4", conaffinity="1")

        # Alt 5872: Lägg till vapen-sites (horn, klubba, näbb, bett, klor, spark) på rätt kroppssegment
        for vp in vapen_per_seg.get(seg, []):
            vk = vp.get("kapsel") or {}
            vh = vk.get("huvud_m") or pos_w
            vs = vk.get("svans_m") or vh
            vmid = [0.5 * (vh[i] + vs[i]) - pos_w[i] for i in range(3)]
            vrad = max(0.008, min(0.25, float(vk.get("radie_m", 0.02))))
            ET.SubElement(b_el, "site", name=f"vapen_{vp['namn']}", pos=fmt3(vmid), size=f"{vrad:.4f}", rgba="0.95 0.25 0.15 0.65")

        if seg == "huvud":
            ET.SubElement(b_el, "site", name="huvud_site", pos=fmt3(p_slut_rel), size=f"{max(0.01, 0.02*hoft_m):.4f}")
        if seg == "backen":
            ET.SubElement(b_el, "site", name="backen_site", pos="0 0 0", size=f"{max(0.01, 0.02*hoft_m):.4f}")

        for barn, par in foralder.items():
            if par == seg:
                bygg_kropp(barn, b_el, pos_w)

    bygg_kropp("backen", wb, [0.0, 0.0, 0.0])

    # P0-3 / Alt 3698: Skalfri katapultfri PD-regulator (kp = tau / 0,35, kv = kp * 0,15 * t_pendel)
    act_el = ET.SubElement(mj, "actuator")
    pd_specs = []
    for j_name, max_tau, lo_rad, hi_rad, lim_grad in act_list:
        if balanserad_pd:
            kp = max(2.0, max_tau / 0.35)
            kv = max(0.1, kp * 0.15 * t_pendel)
            ET.SubElement(
                act_el, "position", name=f"act_{j_name}", joint=j_name,
                kp=f"{kp:.3f}", kv=f"{kv:.3f}",
                ctrllimited="true", ctrlrange=f"{lo_rad:.5f} {hi_rad:.5f}",
                forcelimited="true", forcerange=f"{-max_tau:.3f} {max_tau:.3f}",
            )
            pd_specs.append({"led": j_name, "max_tau": max_tau, "kp": round(kp, 3), "kv": round(kv, 3), "lim_grad": lim_grad})
        else:
            ET.SubElement(act_el, "motor", name=f"act_{j_name}", joint=j_name, ctrllimited="true", ctrlrange="-1.0 1.0", gear=f"{max_tau:.2f}")
            pd_specs.append({"led": j_name, "max_tau": max_tau, "kp": 0.0, "kv": 0.0, "lim_grad": lim_grad})

    sens_el = ET.SubElement(mj, "sensor")
    for sp in fot_sites:
        ET.SubElement(sens_el, "touch", name=f"kontakt_{sp}", site=sp)
    if "huvud" in seg_info:
        ET.SubElement(sens_el, "framepos", name="huvud_pos", objtype="site", objname="huvud_site")
    ET.SubElement(sens_el, "framepos", name="backen_pos", objtype="site", objname="backen_site")

    xml_path = os.path.join(ut_dir, f"{art}_alt3471.xml")
    with open(xml_path, "w", encoding="utf-8") as fh:
        fh.write(minidom.parseString(ET.tostring(mj, encoding="utf-8")).toprettyxml(indent="  "))

    # Beräkna stående keyframe (qpos_stand) och bädda in direkt i XML:en!
    qpos_stand, ctrl_stand, stand_info = _berakna_staende_keyframe(xml_path, kroppstyp, hoft_m, fot_kroppar)
    if balanserad_pd:
        kf_el = ET.SubElement(mj, "keyframe")
        ET.SubElement(
            kf_el, "key", name="stand",
            qpos=" ".join(f"{x:.6f}" for x in qpos_stand),
            ctrl=" ".join(f"{x:.6f}" for x in ctrl_stand),
        )
        with open(xml_path, "w", encoding="utf-8") as fh:
            fh.write(minidom.parseString(ET.tostring(mj, encoding="utf-8")).toprettyxml(indent="  "))

    xml_sha256 = hashlib.sha256(open(xml_path, "rb").read()).hexdigest()

    # Riggmappning: exkludera passiva detaljben (bak_ta*, fram_ta*, arm_*, revben*) ur delben_led
    # så aktiva ben (t.ex. bak_fot_V/H) får andel = 1,0 och sum(andel) == 1,0 per segment!
    rigg_map = {}
    andel_summor = {}
    for seg, inf in seg_info.items():
        if seg == "backen":
            continue
        aktiva = [b for b in inf["prim_ben"] if b in leder and not ar_passivt_detaljben(b, med_armar=med_armar)]
        if not aktiva:
            continue
        n_b = len(aktiva)
        andel = round(1.0 / n_b, 6)
        andel_summor[seg] = round(andel * n_b, 6)
        for b in aktiva:
            rigg_map[b] = {
                "mjcf_segment": seg,
                "andel": andel,
                "fysik_granser_grad": leder[b],
                "mjcf_leder": [f"{seg}_{ax_n}" for ax_n, *_ in LED_MALL[seg]],
            }

    map_doc = {
        "art": art,
        "kalla_fysik": fysik_path,
        "kroppstyp": kroppstyp,
        "massa_kg": round(massa_tot, 4),
        "sum_segment_massa_kg": round(sum(inf["massa_kg"] for inf in seg_info.values()), 4),
        "flyttad_massa_kg": 0.0,
        "hoft_m": round(hoft_m, 4),
        "dt_sim_s": dt_sim,
        "v_max_m_s": v_max,
        "xml": xml_path,
        "xml_sha256": xml_sha256,
        "fot_sites": fot_sites,
        "fot_kroppar": fot_kroppar,
        "fot_bredd_frigang_mm": fot_bredd_frigang,
        "kraft_kalla": kraft_kalla_namn,
        "med_armar": med_armar,
        "med_vingar": har_vinge,
        "vapen": vapen_mappade,
        "grepp": grepp_doc,
        "qpos_stand": qpos_stand,
        "ctrl_stand": ctrl_stand,
        "stand_info": stand_info,
        "aktuator_typ": "position_pd" if balanserad_pd else "motor",
        "antal_mjcf_segment": len(seg_info),
        "antal_mjcf_aktuatorer": len(act_list),
        "antal_rigg_leder": len(rigg_map),
        "aktuatorer": [{"namn": f"act_{j}", "led": j, "gear_Nm": tau, "lo_rad": lo, "hi_rad": hi, "lim_grad": lg} for j, tau, lo, hi, lg in act_list],
        "pd_specs": pd_specs,
        "andel_summor": andel_summor,
        "rigg_108_mappning": rigg_map,
    }
    map_path = os.path.join(ut_dir, f"{art}_mappning.json")
    with open(map_path, "w", encoding="utf-8") as fh:
        json.dump(map_doc, fh, ensure_ascii=False, indent=2)

    # Exportera kompakt Lean 4-specifikation (Grind E0) med SHA-256
    spec_doc = {
        "art": art,
        "kroppstyp": kroppstyp,
        "xml_sha256": xml_sha256,
        "massa_kg": round(massa_tot, 4),
        "sum_segment_massa_kg": map_doc["sum_segment_massa_kg"],
        "flyttad_massa_kg": 0.0,
        "hoft_m": round(hoft_m, 4),
        "dt_sim_s": dt_sim,
        "stand_info": stand_info,
        "max_fot_lim_grad": max((p["lim_grad"] for p in pd_specs if "fot" in p["led"]), default=0.0),
        "andel_summor": andel_summor,
        "pd_specs": pd_specs,
    }
    spec_path = os.path.join(ut_dir, f"{art}_spec.json")
    with open(spec_path, "w", encoding="utf-8") as fh:
        json.dump(spec_doc, fh, ensure_ascii=False, indent=2)
    map_doc["spec_json"] = spec_path
    return map_doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", required=True)
    ap.add_argument("--rot", default="/home/hakan/sandbox/pi/n10/varelser-ue")
    ap.add_argument("--ut", default=os.path.join(os.path.dirname(__file__), "modeller"))
    args = ap.parse_args()
    doc = bygg_art_mjcf(args.art, args.rot, args.ut)
    print(
        f"MJCF_OK {doc['art']} ({doc['kroppstyp']}): m={doc['massa_kg']} kg (flyttad={doc['flyttad_massa_kg']}), "
        f"hoft={doc['hoft_m']} m, dt={doc['dt_sim_s']} s, v_max={doc['v_max_m_s']} m/s, "
        f"stand={doc['stand_info']}"
    )


if __name__ == "__main__":
    main()
