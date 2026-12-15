#!/usr/bin/env python3
"""Alt 3491 / Alt 3528 (Rorelser): Delad observations-, kommando-, gångklocke- och belöningsmodul
för BÅDE MJX GPU-träning (JAX) och MuJoCo CPU-utvärdering (NumPy).

Alt 3528 gånguppgradering (med fuskfri belöningsordning bevarad för Lean 4 Sats E1):
- Alternerande gångklocka för vänster/höger fotlyft (sin(fas) > 0 -> vänster lyfter, < 0 -> höger lyfter).
- Bredare fartkärna sigma_v = max(0,6, 0,5 * v_mal) + stark linjär fartlutning 0,45 * clip(v / v_mal) vid v = 0.
- Delad mjuk CPG-gångbas (0 vid v_mal = 0) för snabb upptäckt av alternerande steg.
"""
from __future__ import annotations

import math


ALPHA_LP = 0.45  # Alt 3627: Lågpassfilter på styrningen vid 50 Hz (tar bort skakningar, behåller snabb balansreaktion)
GRAV_FF_MAX_RAD = 0.45  # Alt 4255: max statiskt gravitationsstöd per överkroppsled (rad)


def berakna_q_grav_ff(m, q0):
    """Alt 4255 (Rorelser): Motoroberoende statisk gravitationskompensation (identisk i MuJoCo, Rapier och Hektar).

    Beräknas en gång i neutral stående pose q0 enbart ur stel kroppsstatik (underträdets tyngd):
        tau_grav[i] = -sum_{b in subtree(i)} axis_i . ((p_com_b - p_jnt_i) x (m_b * g))
        q_grav_ff[i] = clip(tau_grav[i] / kp[i], -0.45, +0.45)  för icke-benleder (rygg/hals/huvud/käke/svans)
        q_grav_ff[i] = 0.0                                      för benleder (så fotlås i q_ref aldrig flyttas)

    Realtidsformel (exakt lika i träning, B2-MuJoCo, B2-Rapier och Hektar):
        ctrl[i] = clip(q_base[i] + q_grav_ff[i] + act_filt[i] * act_scale[i], lo[i], hi[i])
    """
    import numpy as np
    import mujoco

    d = mujoco.MjData(m)
    d.qpos[:] = np.asarray(q0, dtype=np.float64)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    g_vec = np.asarray(m.opt.gravity, dtype=np.float64)
    barn = [[] for _ in range(m.nbody)]
    for b in range(1, m.nbody):
        barn[int(m.body_parentid[b])].append(b)

    def _undertrad(rot_b: int) -> list[int]:
        ut = [rot_b]
        for c in barn[rot_b]:
            ut.extend(_undertrad(c))
        return ut

    q_ff = np.zeros(m.nu, dtype=np.float64)
    for i in range(m.nu):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
        if nm.startswith(("act_bak_", "act_fram_")):
            continue
        jid = int(m.actuator_trnid[i, 0])
        bid = int(m.jnt_bodyid[jid])
        axis = d.xaxis[jid]
        anchor = d.xanchor[jid]
        tau = 0.0
        for sb in _undertrad(bid):
            r = d.xipos[sb] - anchor
            tau -= float(np.dot(axis, np.cross(r, m.body_mass[sb] * g_vec)))
        # Självkontroll: stelkroppsformeln ska matcha MuJoCos qfrc_bias utan motorberoende
        tau_mj = float(d.qfrc_bias[6 + i])
        assert abs(tau - tau_mj) < 1e-1, f"Gravitationsformel avviker från qfrc_bias på {nm}: {tau} vs {tau_mj}"
        kp = float(m.actuator_gainprm[i, 0])
        if kp > 1.0:
            q_ff[i] = float(np.clip(tau / kp, -GRAV_FF_MAX_RAD, GRAV_FF_MAX_RAD))
    return q_ff.astype(np.float32)


def berakna_fas_frekvensskala(v_mal, v_ref: float, xp):
    """Alt 4902 (Astras P0-D): Gemensam frekvensskala (linjär <= v_ref, Froude sqrt vid > v_ref).
    Används identiskt i reset(), step(), CPU-utvärdering, filmrendering och telemetri."""
    ratio = xp.abs(v_mal) / max(0.3, float(v_ref))
    return xp.where(ratio > 1.0, xp.sqrt(ratio), ratio)


def bygg_p0a_styrindex(act_namn: list[str]) -> dict:
    """Alt 4902 (Astras P0-A): Namnuppslagning av ledindex för fasberoende styrning och stängd käke."""
    idx = {nm: i for i, nm in enumerate(act_namn)}

    def _par(vn: str, hn: str):
        return (idx[vn], idx[hn]) if (vn in idx and hn in idx) else None

    return {
        "lar_yaw": _par("act_bak_lar_V_yaw", "act_bak_lar_H_yaw"),
        "lar_roll": _par("act_bak_lar_V_roll", "act_bak_lar_H_roll"),
        "fot_roll": _par("act_bak_fot_V_roll", "act_bak_fot_H_roll"),
        "lar_pitch": _par("act_bak_lar_V_pitch", "act_bak_lar_H_pitch"),
        "fram_lar_yaw": _par("act_fram_lar_V_yaw", "act_fram_lar_H_yaw"),
        "fram_lar_roll": _par("act_fram_lar_V_roll", "act_fram_lar_H_roll"),
        "kake": idx.get("act_kake_pitch", -1),
    }


def _set_idx(arr, i: int, val, xp):
    if hasattr(arr, "at"):
        return arr.at[i].set(val)
    arr[i] = val
    return arr


def _add_idx(arr, i: int, val, xp):
    if hasattr(arr, "at"):
        return arr.at[i].add(val)
    arr[i] = arr[i] + val
    return arr


def berakna_p0a_styrning(
    q_base,
    grav_ff,
    act_filt,
    act_scale,
    lo,
    hi,
    fas_01,
    wz_mal,
    yaw_err,
    grav,
    v_mal,
    p0a_idx: dict,
    xp,
    ar_fyrbent: bool = False,
):
    """Alt 4902 (Astras P0-A & P0-B): Exakt spegelsymmetrisk, fasberoende och marginalmedveten motorstyrning.

    Identisk i både JAX (MJX GPU) och NumPy (MuJoCo C CPU / filmrendering / Hektar-export):
    1. Fasberoende höftvridning vid sväng + mild rakgångsåterkoppling (kurs & roll) + fot-roll-kompensation (tvåbenta).
    2. Stängd käke i lokomotionsläget (center[kake]=0, gain[kake]=0).
    3. Fasberoende framsvingsmarginal på lår-pitch (tvåbenta).
    4. Separata linjära förstärkningar per rörelseriktning: min(act_scale, 0,98 * kvarvarande marginal).
    Returnerar (raw_ctrl, q_adapt, center_safe, gain).
    """
    q = q_base.copy() if not hasattr(q_base, "at") else q_base
    move_s = xp.where(xp.abs(v_mal) > 0.10, 1.0, 0.0)

    if not ar_fyrbent:
        b = xp.maximum(0.0, 1.0 - xp.abs(wz_mal) / 0.25) * move_s
        sin_sv = xp.sin(2.0 * math.pi * (fas_01 - 0.26))
        if p0a_idx.get("lar_yaw") is not None:
            iv, ih = p0a_idx["lar_yaw"]
            d_yaw = (
                -0.105 * (wz_mal / 0.25) * move_s
                + b * 0.15 * xp.clip(yaw_err, -0.12, 0.12)
            ) * sin_sv
            q = _add_idx(q, iv, d_yaw, xp)
            q = _add_idx(q, ih, -d_yaw, xp)
        if p0a_idx.get("lar_roll") is not None:
            iv, ih = p0a_idx["lar_roll"]
            d_roll = b * 0.15 * grav[1]
            q = _add_idx(q, iv, d_roll, xp)
            q = _add_idx(q, ih, d_roll, xp)
        if p0a_idx.get("fot_roll") is not None:
            iv, ih = p0a_idx["fot_roll"]
            r = xp.clip(wz_mal / 0.25, -1.0, 1.0) * move_s
            rp = xp.maximum(r, 0.0)
            rm = xp.maximum(-r, 0.0)
            q = _add_idx(q, iv, rp * (-0.075) + rm * (-0.04), xp)
            q = _add_idx(q, ih, rp * (+0.04) + rm * (+0.075), xp)
    else:
        # Alt 4902 (Astras 2.6 för fyrfotingar): exakt spegelsymmetrisk fördelning av svängvridning
        # mellan fram- och bakben (diagonala par FR+RL lyfter vid u~0,83, FL+RR vid u~0,33).
        b = xp.maximum(0.0, 1.0 - xp.abs(wz_mal) / 0.25) * move_s
        sin_sv = xp.sin(2.0 * math.pi * (fas_01 - 0.33))
        d_gir = (
            -0.065 * (wz_mal / 0.25) * move_s
            + b * 0.10 * xp.clip(yaw_err, -0.12, 0.12)
        ) * sin_sv
        if p0a_idx.get("lar_yaw") is not None:
            iv, ih = p0a_idx["lar_yaw"]
            q = _add_idx(q, iv, d_gir, xp)
            q = _add_idx(q, ih, -d_gir, xp)
        if p0a_idx.get("fram_lar_yaw") is not None:
            iv, ih = p0a_idx["fram_lar_yaw"]
            # Diagonalt par: fram_V har motsatt fas mot bak_V (0,5 cykler), så -d_gir på V och +d_gir på H
            q = _add_idx(q, iv, -d_gir, xp)
            q = _add_idx(q, ih, d_gir, xp)

    q_adapt = q
    center = q_adapt + grav_ff

    kake_i = int(p0a_idx.get("kake", -1))
    if kake_i >= 0:
        center = _set_idx(center, kake_i, 0.0, xp)

    if (not ar_fyrbent) and p0a_idx.get("lar_pitch") is not None:
        iv, ih = p0a_idx["lar_pitch"]
        ph_v = fas_01 % 1.0
        ph_h = (fas_01 + 0.5) % 1.0
        w_v = xp.exp(-xp.square(xp.sin(math.pi * (ph_v - 0.89)) / (math.pi * 0.075))) * move_s
        w_h = xp.exp(-xp.square(xp.sin(math.pi * (ph_h - 0.89)) / (math.pi * 0.075))) * move_s
        center = _add_idx(center, iv, -0.9 * (center[iv] - lo[iv]) * w_v, xp)
        center = _add_idx(center, ih, -0.9 * (center[ih] - lo[ih]) * w_h, xp)

    center_safe = xp.clip(center, lo, hi)
    gain = xp.where(
        act_filt < 0.0,
        xp.minimum(act_scale, 0.98 * (center_safe - lo)),
        xp.minimum(act_scale, 0.98 * (hi - center_safe)),
    )
    if kake_i >= 0:
        gain = _set_idx(gain, kake_i, 0.0, xp)

    raw_ctrl = center_safe + act_filt * gain
    return raw_ctrl, q_adapt, center_safe, gain


def gang_fas_frekv(hoft_m: float) -> float:
    """Alt 3627: Tung, autentisk gångtakt (~0,69 Hz / 1,45 s cykel för T. rex, Hutchinson 2011 / Sellers 2017)."""
    return 2.0 * math.pi / max(0.55, 2.55 * math.sqrt(max(0.08, hoft_m) / 9.81))


def interpolera_q_ref(
    fas_01,
    q_ref_tab,
    q_ref_mean,
    ctrl_stand,
    v_mal,
    v_ref: float,
    xp,
    ramp=1.0,
):
    """Alt 3636 / Alt 3680 (DeepMimic / Residual RL): Interpolera artens egna Ga-grundsteg vid fas_01 in [0, 1).

    Mjuk uppstartsramp (0..0,5 s) förhindrar katapult-stegsprång på tunga 4-benta arter vid s=0!
    """
    n = q_ref_tab.shape[0]
    f = (fas_01 % 1.0) * n
    i0 = xp.floor(f).astype(xp.int32) % n
    i1 = (i0 + 1) % n
    w = (f - xp.floor(f)).astype(xp.float32)
    q_interp = (1.0 - w) * q_ref_tab[i0] + w * q_ref_tab[i1]
    # Alt 4241: förlagan spelas absolut (q = q_interp vid gång med ramp=1,0; bara stegtakten dfas följer farten!)
    skala = xp.where(v_mal > 0.10, 1.0, 0.0) * ramp
    return ctrl_stand + skala * (q_interp - ctrl_stand)


def interpolera_root_z_rel(
    fas_01,
    root_z_rel_tab,
    v_mal,
    xp,
    ramp=1.0,
):
    """Alt 4233: Interpolera valfritt fält root_z_rel (bäckenets höjd relativt _init_q[2], meter)."""
    n = root_z_rel_tab.shape[0]
    f = (fas_01 % 1.0) * n
    i0 = xp.floor(f).astype(xp.int32) % n
    i1 = (i0 + 1) % n
    w = (f - xp.floor(f)).astype(xp.float32)
    rz = (1.0 - w) * root_z_rel_tab[i0] + w * root_z_rel_tab[i1]
    skala = xp.where(v_mal > 0.10, 1.0, 0.0) * ramp
    return skala * rz


def froude_gamma(dt_ctrl: float, hoft_m: float) -> float:
    t_p = math.sqrt(max(0.05, hoft_m) / 9.81)
    return float(math.exp(-dt_ctrl / (8.0 * t_p)))


def bygg_observation(
    qpos,
    qvel,
    xmat_backen,
    prev_act,
    touch_vec,
    fas_rad,
    v_mal,
    yaw_mal,
    v_max: float,
    hoft_m: float,
    xp,
):
    """Lokal kroppsram-observation — identisk funktion i NumPy (CPU) och JAX (MJX GPU)."""
    v_skala = math.sqrt(9.81 * max(0.08, hoft_m))
    lokal_grav = xmat_backen[2, :]
    lokal_linvel = (xmat_backen.T @ qvel[:3]) / v_skala
    lokal_angvel = (xmat_backen.T @ qvel[3:6]) * 0.2
    fot_kontakt = (touch_vec > 0.01).astype(xp.float32)
    gangfas = xp.array([xp.sin(fas_rad), xp.cos(fas_rad)], dtype=xp.float32)
    cmd_norm = xp.array([
        v_mal / max(0.5, float(v_max)),
        yaw_mal / 0.785398,
    ], dtype=xp.float32)

    obs = xp.concatenate([
        qpos[7:].astype(xp.float32),
        (qvel[6:] * 0.2).astype(xp.float32),
        lokal_grav.astype(xp.float32),
        lokal_linvel.astype(xp.float32),
        lokal_angvel.astype(xp.float32),
        prev_act.astype(xp.float32),
        fot_kontakt,
        gangfas,
        cmd_norm,
    ])
    return xp.clip(xp.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)


def cpg_gang_bias(
    fas_rad,
    v_mal,
    v_max: float,
    lar_v_mask,
    lar_h_mask,
    skank_v_mask,
    skank_h_mask,
    xp,
):
    """Mjuk faslåst CPG-referens på lår/skank (exakt 0 vid v_mal <= 0,10 m/s)."""
    skala = xp.where(v_mal > 0.10, xp.clip(v_mal / max(1.0, float(v_max)), 0.0, 1.0), 0.0)
    s = xp.sin(fas_rad)
    sving_v = xp.maximum(0.0, s)
    sving_h = xp.maximum(0.0, -s)
    # Alt 3627: Lugn, tung, symmetrisk CPG-referens (mjukare amplitud för värdig 9-tons gång)
    return skala * (
        (-0.22 * s) * lar_v_mask
        + (+0.22 * s) * lar_h_mask
        + (-0.20 * sving_v) * skank_v_mask
        + (-0.20 * sving_h) * skank_h_mask
    )


def berakna_beloning_v2(
    v_com_fram,
    v_com_sid,
    yaw_rate,
    backen_z,
    huvud_z,
    uppratt_z,
    hoft_m: float,
    v_mal,
    yaw_mal,
    fot_v_hojd,
    fot_h_hojd,
    sin_fas,
    fot_glid_m_s,
    cot_term,
    led_over,
    action_rate,
    icke_fot_i_mark,
    fallen,
    xp,
    v_com_z=0.0,
    roll_rad=0.0,
    pose_err_sq=0.0,
    cot_verklig=0.0,
    pitch_rad=0.0,
    huvud_z_ref=None,
    fas_lage: int = 2,
    fram_fot_v_hojd=None,
    fram_fot_h_hojd=None,
):
    """Alt 3680 horisontell, stolt, hoppfri gång + sprint + verklig CoT-energi (uppfyller Lean 4 Sats E1).

    fas_lage=1: Kallstartsvänlig grundträning (stark gradient så tunga 4-benta lär sig 5,20 s gång direkt).
    fas_lage=2: Full Alt 3680-skärpa (horisontell rygg, stramt fotgrepp, låg CoT-energi, 0 % hopp + sprint).
    """
    h = max(0.08, float(hoft_m))
    huv_mal = float(huvud_z_ref) if huvud_z_ref is not None else (0.95 * h)
    g_uppratt = xp.clip(uppratt_z, 0.0, 1.0) ** 4
    g_horisontell = xp.exp((-6.0 if fas_lage == 1 else -14.0) * (pitch_rad ** 2))
    g_hojd = xp.exp((-6.0 if fas_lage == 1 else -10.0) * ((backen_z / h) - 1.0) ** 2)
    g_huvud = xp.exp((-2.0 if fas_lage == 1 else -5.0) * ((huvud_z - huv_mal) / h) ** 2)
    g_mark = xp.where(icke_fot_i_mark > 0.5, 0.0, 1.0)
    g_ej_studs = xp.exp((-1.0 if fas_lage == 1 else -3.0) * (v_com_z ** 2))
    g_mjuk = xp.exp((-0.4 if fas_lage == 1 else -1.2) * action_rate)
    g_pose = xp.exp((-1.5 if fas_lage == 1 else -2.5) * pose_err_sq)
    g_energi = 1.0 if fas_lage == 1 else xp.exp(-0.35 * xp.clip(cot_verklig, 0.0, 10.0))

    # Stenhårt flygfas-förbud vid gång (v_mal <= 2,6 m/s), tillåter naturlig löpfjädring i sprint (> 2,6 m/s)
    # Alt 3698: För fyrbenta krävs minst en bakfot OCH minst en framfot i marken under gång!
    stod_grans = 0.05 * h
    flygfas_bak = (fot_v_hojd > stod_grans) & (fot_h_hojd > stod_grans)
    if fram_fot_v_hojd is not None and fram_fot_h_hojd is not None:
        flygfas_fram = (fram_fot_v_hojd > stod_grans) & (fram_fot_h_hojd > stod_grans)
        flygfas = flygfas_bak | flygfas_fram
    else:
        flygfas = flygfas_bak
    hopp_straff = xp.where(v_mal > 2.6, 0.85, 0.30 if fas_lage == 1 else 0.05)
    g_ej_hopp = xp.where(flygfas, hopp_straff, 1.0)

    uppratt_grind = (
        g_uppratt * g_horisontell * g_hojd * g_huvud * g_mark
        * g_ej_studs * g_ej_hopp * g_mjuk * g_pose * g_energi
    )

    # Alternerande gångklocka: tvåbenta V/H bak; fyrbenta (Alt 3698) diagonala par (bak_V+fram_H vs bak_H+fram_V)
    lyft_mal = max(0.02, 0.12 * h)
    v_lyft = xp.clip(fot_v_hojd / lyft_mal, 0.0, 1.0) * xp.exp(-4.0 * (xp.maximum(0.0, fot_v_hojd - 0.17 * h) / h) ** 2)
    h_lyft = xp.clip(fot_h_hojd / lyft_mal, 0.0, 1.0) * xp.exp(-4.0 * (xp.maximum(0.0, fot_h_hojd - 0.17 * h) / h) ** 2)
    v_stod = xp.where(fot_v_hojd < stod_grans, 1.0, 0.0)
    h_stod = xp.where(fot_h_hojd < stod_grans, 1.0, 0.0)
    if fram_fot_v_hojd is not None and fram_fot_h_hojd is not None:
        fv_lyft = xp.clip(fram_fot_v_hojd / lyft_mal, 0.0, 1.0) * xp.exp(-4.0 * (xp.maximum(0.0, fram_fot_v_hojd - 0.17 * h) / h) ** 2)
        fh_lyft = xp.clip(fram_fot_h_hojd / lyft_mal, 0.0, 1.0) * xp.exp(-4.0 * (xp.maximum(0.0, fram_fot_h_hojd - 0.17 * h) / h) ** 2)
        fv_stod = xp.where(fram_fot_v_hojd < stod_grans, 1.0, 0.0)
        fh_stod = xp.where(fram_fot_h_hojd < stod_grans, 1.0, 0.0)
        r_alt_lyft = xp.where(
            sin_fas >= 0.0,
            0.5 * (v_lyft * h_stod + fh_lyft * fv_stod),
            0.5 * (h_lyft * v_stod + fv_lyft * fh_stod),
        )
    else:
        r_alt_lyft = xp.where(sin_fas >= 0.0, v_lyft * h_stod, h_lyft * v_stod)

    g_grepp = xp.exp((-0.6 if fas_lage == 1 else -2.8) * (fot_glid_m_s ** 2))

    g_kurs = (
        xp.exp((-2.0 if fas_lage == 1 else -4.0) * (yaw_rate - yaw_mal) ** 2)
        * xp.exp((-1.5 if fas_lage == 1 else -4.0) * (v_com_sid ** 2))
        * xp.exp((-8.0 if fas_lage == 1 else -14.0) * (roll_rad ** 2))
    )

    if fas_lage == 1:
        sigma_v = xp.maximum(0.70, 0.50 * v_mal)
        r_fart = 0.40 * xp.exp(-((v_com_fram - v_mal) / sigma_v) ** 2)
        r_framsteg = 0.45 * xp.clip(v_com_fram / xp.maximum(0.25, v_mal), -0.5, 1.15)
        r_lyft = 0.15 * r_alt_lyft
    else:
        sigma_v = xp.maximum(0.45, 0.25 * v_mal)
        r_fart = 0.55 * xp.exp(-((v_com_fram - v_mal) / sigma_v) ** 2)
        r_framsteg = 0.23 * xp.clip(v_com_fram / xp.maximum(0.25, v_mal), -0.5, 1.05)
        r_lyft = 0.22 * r_alt_lyft
    r_gang = uppratt_grind * g_grepp * g_kurs * xp.maximum(0.0, r_fart + r_framsteg + r_lyft)

    # Stå-still-belöning vid v_mal <= 0,10 m/s
    r_still_cmd = (
        uppratt_grind
        * g_grepp
        * xp.exp(-4.0 * (v_com_fram ** 2 + v_com_sid ** 2))
        * xp.exp(-4.0 * (yaw_rate ** 2))
        * xp.exp(-8.0 * (roll_rad ** 2))
    )

    r_pos = xp.where(v_mal > 0.10, r_gang, r_still_cmd)

    straff = xp.clip(
        0.05 * (fot_glid_m_s ** 2) + 0.03 * cot_term + 0.04 * led_over + 0.05 * action_rate,
        0.0,
        0.15,
    )
    beloning = xp.where(fallen, -1.0, r_pos - straff)
    return xp.where(xp.isnan(beloning), -1.0, beloning)
