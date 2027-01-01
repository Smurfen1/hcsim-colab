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


def berakna_q_grav_ff(m, q0, fyrbent_rygg_stod: bool = False):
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
    # Alt 6504 (Astra 6.3 Alt 6501 §3.5): för fyrfotingar bär frambenen upp framkroppen mot marken.
    # Under --fyrbent-rygg-stod beräknas ryggpitchledernas statiska förspänning ur verklig 4-fotsjämvikt i MuJoCo
    # (1 000 steg med fötter i golvnivå, act=0) i stället för fritt hängande 2-bents underträd!
    if fyrbent_rygg_stod:
        d_eq = mujoco.MjData(m)
        d_eq.qpos[:] = np.asarray(q0, dtype=np.float64)
        d_eq.qvel[:] = 0.0
        d_eq.ctrl[:] = d_eq.qpos[7:]
        mujoco.mj_forward(m, d_eq)
        for _ in range(1000):
            mujoco.mj_step(m, d_eq)
        for i in range(m.nu):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
            if nm.startswith("act_rygg_") and nm.endswith("_pitch"):
                kp = float(m.actuator_gainprm[i, 0])
                if kp > 1.0:
                    jid = int(m.actuator_trnid[i, 0])
                    lim_lo, lim_hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
                    q_eq_ff = -float(d_eq.qfrc_actuator[6 + i]) / kp
                    q_ff[i] = float(np.clip(q_eq_ff, max(-GRAV_FF_MAX_RAD, 0.5 * lim_lo), min(GRAV_FF_MAX_RAD, 0.5 * lim_hi)))
    return q_ff.astype(np.float32)


def berakna_fas_frekvensskala(v_mal, v_ref: float, xp):
    """Alt 4902 (Astras P0-D): Gemensam frekvensskala (linjär <= v_ref, Froude sqrt vid > v_ref).
    Används identiskt i reset(), step(), CPU-utvärdering, filmrendering och telemetri."""
    ratio = xp.abs(v_mal) / max(0.3, float(v_ref))
    return xp.where(ratio > 1.0, xp.sqrt(ratio), ratio)


def _hermite_stodvag(fas_01, td_u: float, duty: float, lead: float, trail: float, xp):
    """Alt 5503 (Astra P0.3): C1-kontinuerlig konstant-hastighets stödvåg för världslåst fyrfotasväng.

    Konstant lutning dh/du = 2/D_eff under hela [td - lead, td + duty + trail] så PD-fördröjning vid
    nedsättning och frånskjut inte ger svingryck mot marken; kubisk Hermite-återgång under luftsvingen.
    """
    d_eff = min(0.88, float(duty) + float(lead) + float(trail))
    ph = (fas_01 - (float(td_u) - float(lead))) % 1.0
    s = max(0.05, 1.0 - d_eff)
    t = (ph - d_eff) / s
    slope = 2.0 * s / d_eff
    st = (ph - 0.5 * d_eff) / (0.5 * d_eff)
    t2 = t * t
    t3 = t2 * t
    sw = (4.0 * t3 - 6.0 * t2 + 1.0) + (2.0 * t3 - 3.0 * t2 + t) * slope
    return xp.where(ph < d_eff, st, sw)


def bygg_p0a_styrindex(
    act_namn: list[str],
    mj_model=None,
    ref_cykel_s: float = 1.38,
    duty_factor: float = 0.672,
) -> dict:
    """Alt 4902 / Alt 5503 (Astras P0-A + P0.3): Namnuppslagning av ledindex + geometriska fyrfotasvängkoefficienter."""
    idx = {nm: i for i, nm in enumerate(act_namn)}

    def _par(vn: str, hn: str):
        return (idx[vn], idx[hn]) if (vn in idx and hn in idx) else None

    out = {
        "lar_yaw": _par("act_bak_lar_V_yaw", "act_bak_lar_H_yaw"),
        "lar_roll": _par("act_bak_lar_V_roll", "act_bak_lar_H_roll"),
        "fot_roll": _par("act_bak_fot_V_roll", "act_bak_fot_H_roll"),
        "lar_pitch": _par("act_bak_lar_V_pitch", "act_bak_lar_H_pitch"),
        "fram_lar_yaw": _par("act_fram_lar_V_yaw", "act_fram_lar_H_yaw") or _par("act_vinge_lar_V_yaw", "act_vinge_lar_H_yaw"),
        "fram_lar_roll": _par("act_fram_lar_V_roll", "act_fram_lar_H_roll") or _par("act_vinge_lar_V_roll", "act_vinge_lar_H_roll"),
        "fram_fot_roll": _par("act_fram_fot_V_roll", "act_fram_fot_H_roll"),
        "fram_lar_pitch": _par("act_fram_lar_V_pitch", "act_fram_lar_H_pitch") or _par("act_vinge_lar_V_pitch", "act_vinge_lar_H_pitch"),
        "fram_skank_pitch": _par("act_fram_skank_V_pitch", "act_fram_skank_H_pitch"),
        "fram_fot_pitch": _par("act_fram_fot_V_pitch", "act_fram_fot_H_pitch"),
        "kake": idx.get("act_kake_pitch", -1),
        "kake_stangd_rad": 0.0,
        "ar_passgang": False,
        "fyrbent_svang": None,
    }
    if mj_model is not None:
        import mujoco as _mj_p
        if _mj_p.mj_name2id(mj_model, _mj_p.mjtObj.mjOBJ_BODY, "vinge_lar_H") >= 0:
            out["ar_passgang"] = True
    if mj_model is not None and out["kake"] >= 0:
        import mujoco as _mj_k
        _kjid = _mj_k.mj_name2id(mj_model, _mj_k.mjtObj.mjOBJ_JOINT, "kake_pitch")
        if _kjid >= 0 and float(mj_model.jnt_range[_kjid, 0]) < -1e-4:
            out["kake_stangd_rad"] = float(mj_model.jnt_range[_kjid, 0])
    if mj_model is not None and out["fram_lar_roll"] is not None and out["lar_yaw"] is not None:
        import numpy as np
        import mujoco

        d = mujoco.MjData(mj_model)
        d.qpos[:] = mj_model.qpos0
        mujoco.mj_forward(mj_model, d)
        com = d.subtree_com[1].copy()

        def _mat_ben(prefix: str, site_namn: str):
            sid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, site_namn)
            if sid < 0:
                return None, None
            d.qpos[:] = mj_model.qpos0
            mujoco.mj_forward(mj_model, d)
            p0 = d.site_xpos[sid].copy()
            rel = p0 - com
            jac = {}
            for ax in ("pitch", "roll", "yaw"):
                jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_{ax}")
                if jid < 0:
                    return None, None
                d.qpos[:] = mj_model.qpos0
                d.qpos[mj_model.jnt_qposadr[jid]] += 0.05
                mujoco.mj_forward(mj_model, d)
                jac[ax] = (d.site_xpos[sid] - p0) / 0.05
            return rel, jac

        rel_fr, jac_fr = _mat_ben("fram_lar_H", "fram_fot_H_spets") if mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "fram_lar_H") >= 0 else _mat_ben("vinge_lar_H", "vinge_hand_H_spets")
        rel_rr, jac_rr = _mat_ben("bak_lar_H", "bak_fot_H_spets")
        if rel_fr is not None and rel_rr is not None and abs(float(jac_fr["roll"][1])) > 0.2:
            lead = 0.03
            trail = 0.05
            d_eff = min(0.88, float(duty_factor) + lead + trail)
            half_t = 0.5 * d_eff * float(ref_cykel_s)
            out["fyrbent_svang"] = {
                "td_A": 0.992,
                "td_B": 0.492,
                "duty": float(duty_factor),
                "lead": lead,
                "trail": trail,
                "g_all": 0.78,
                "g_pitch": 0.95,
                "c_fot": 0.95,
                "k_yaw_f": float(-half_t),
                "k_yaw_r": float(-half_t),
                "k_roll_f": float(half_t * (-rel_fr[0] + jac_fr["yaw"][1]) / jac_fr["roll"][1]),
                "k_pitch_f_H": float(half_t * (rel_fr[1] / jac_fr["pitch"][0])),
                "k_pitch_r_H": float(half_t * (rel_rr[1] / jac_rr["pitch"][0])),
            }
    return out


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
    angvel_z=0.0,
    yaw_lar_kp: float = 0.0,
    yaw_lar_kd: float = 0.0,
    yaw_lar_cos: float = 0.0,
    kake_marginal_rad: float = 0.0,
):
    """Alt 4902 (Astras P0-A & P0-B): Exakt spegelsymmetrisk, fasberoende och marginalmedveten motorstyrning.

    Identisk i både JAX (MJX GPU) och NumPy (MuJoCo C CPU / filmrendering / Hektar-export):
    1. Fasberoende höftvridning vid sväng + mild rakgångsåterkoppling (kurs & roll) + fot-roll-kompensation (tvåbenta).
    2. Stängd käke i lokomotionsläget (center[kake]=0, gain[kake]=0).
    3. Fasberoende framsvingsmarginal på lår-pitch (tvåbenta).
    4. Separata linjära förstärkningar per rörelseriktning: min(act_scale, 0,98 * kvarvarande marginal).
    Returnerar (raw_ctrl, q_adapt, center_safe, gain).
    """
    if "edmo5684" in p0a_idx:
        return control(p0a_idx["edmo5684"],fas_01,v_mal,wz_mal,
            yaw_err,grav,act_filt,act_scale,lo,hi,xp,q_base,grav_ff)
    q = q_base.copy() if not hasattr(q_base, "at") else q_base
    # Alt 7408 (Steg 1 forsta avvikelse): mjuk C1-stoppramp (0,02->0,28 m/s) i stallet for binart 0/1-hopp vid 0,10 m/s
    _u_mv = xp.clip((xp.abs(v_mal) - 0.02) / 0.26, 0.0, 1.0)
    move_s = _u_mv * _u_mv * (3.0 - 2.0 * _u_mv)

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
        # Alt 5503 (Astra P0.3): Världslåst C1-Hermite fyrfotasväng med exakt 0,00e+00 spegelsymmetri!
        # Diagonalt par A (FR+RL) sätter ner vid td_A, par B (FL+RR) vid td_B = (td_A + 0,5) % 1.
        sv = p0a_idx.get("fyrbent_svang")
        b = xp.maximum(0.0, 1.0 - xp.abs(wz_mal) / 0.25) * move_s
        if sv is not None:
            # Negativ kursåterkoppling (yaw_err = yaw - target_yaw > 0 => styr höger, negativt w_eff)
            w_eff = (wz_mal - b * 0.25 * xp.clip(yaw_err, -0.12, 0.12)) * move_s
            h_a = _hermite_stodvag(fas_01, sv["td_A"], sv["duty"], sv["lead"], sv["trail"], xp)
            h_b = _hermite_stodvag(fas_01, sv["td_B"], sv["duty"], sv["lead"], sv["trail"], xp)
            g_all = sv["g_all"]
            g_pitch = sv["g_pitch"]
            c_fot = sv["c_fot"]
            if p0a_idx.get("fram_lar_yaw") is not None:
                iv, ih = p0a_idx["fram_lar_yaw"]
                q = _add_idx(q, iv, g_all * sv["k_yaw_f"] * w_eff * h_b, xp)
                q = _add_idx(q, ih, g_all * sv["k_yaw_f"] * w_eff * h_a, xp)
            if p0a_idx.get("lar_yaw") is not None:
                iv, ih = p0a_idx["lar_yaw"]
                if p0a_idx.get("ar_passgang", False):
                    q = _add_idx(q, iv, g_all * sv["k_yaw_r"] * w_eff * h_b, xp)
                    q = _add_idx(q, ih, g_all * sv["k_yaw_r"] * w_eff * h_a, xp)
                else:
                    q = _add_idx(q, iv, g_all * sv["k_yaw_r"] * w_eff * h_a, xp)
                    q = _add_idx(q, ih, g_all * sv["k_yaw_r"] * w_eff * h_b, xp)
            if p0a_idx.get("fram_lar_roll") is not None:
                iv, ih = p0a_idx["fram_lar_roll"]
                dr_v = g_all * sv["k_roll_f"] * w_eff * h_b
                dr_h = g_all * sv["k_roll_f"] * w_eff * h_a
                q = _add_idx(q, iv, dr_v, xp)
                q = _add_idx(q, ih, dr_h, xp)
                if p0a_idx.get("fram_fot_roll") is not None:
                    fv, fh = p0a_idx["fram_fot_roll"]
                    q = _add_idx(q, fv, -c_fot * dr_v, xp)
                    q = _add_idx(q, fh, -c_fot * dr_h, xp)
            if p0a_idx.get("fram_lar_pitch") is not None:
                iv, ih = p0a_idx["fram_lar_pitch"]
                q = _add_idx(q, iv, -g_pitch * sv["k_pitch_f_H"] * w_eff * h_b, xp)
                q = _add_idx(q, ih, +g_pitch * sv["k_pitch_f_H"] * w_eff * h_a, xp)
            if p0a_idx.get("lar_pitch") is not None:
                iv, ih = p0a_idx["lar_pitch"]
                if p0a_idx.get("ar_passgang", False):
                    q = _add_idx(q, iv, -g_pitch * sv["k_pitch_r_H"] * w_eff * h_b, xp)
                    q = _add_idx(q, ih, +g_pitch * sv["k_pitch_r_H"] * w_eff * h_a, xp)
                else:
                    q = _add_idx(q, iv, -g_pitch * sv["k_pitch_r_H"] * w_eff * h_a, xp)
                    q = _add_idx(q, ih, +g_pitch * sv["k_pitch_r_H"] * w_eff * h_b, xp)
        else:
            # Reservväg (bakåtkompatibel när mj_model inte angavs)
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
                q = _add_idx(q, iv, -d_gir, xp)
                q = _add_idx(q, ih, d_gir, xp)

    q_adapt = q
    center = q_adapt + grav_ff

    kake_i = int(p0a_idx.get("kake", -1))
    if kake_i >= 0:
        center = _set_idx(center, kake_i, float(p0a_idx.get("kake_stangd_rad", 0.0)) + float(kake_marginal_rad) + grav_ff[kake_i], xp)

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
    # Alt 6291 + Astra Omg4 §4: verifierad differentiell lårpitch-giråterkoppling + periodisk cos(2*pi*fas_01)-term
    # (sänkte T. rex gir-RMS 11,35° -> 6,26° -> 5,79°, fotmitt p90 -> 0,270 och huvudhöjd -> 89,3 % i 10/10 starter!).
    if (not ar_fyrbent) and (yaw_lar_kp > 0.0 or yaw_lar_kd > 0.0 or abs(yaw_lar_cos) > 1e-9) and p0a_idx.get("lar_pitch") is not None:
        iv, ih = p0a_idx["lar_pitch"]
        b_lp = xp.maximum(0.0, 1.0 - xp.abs(wz_mal) / 0.25) * move_s
        d_lp = b_lp * (
            float(yaw_lar_kp) * xp.clip(yaw_err, -0.25, 0.25)
            + float(yaw_lar_kd) * angvel_z
            + float(yaw_lar_cos) * xp.cos(2.0 * math.pi * fas_01)
        )
        raw_ctrl = _add_idx(raw_ctrl, iv, d_lp, xp)
        raw_ctrl = _add_idx(raw_ctrl, ih, -d_lp, xp)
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
    fart_steglangd: bool = False,
):
    """Alt 3636 / Alt 3680 / Alt 6999 (DeepMimic / Residual RL): Interpolera artens egna Ga-grundsteg vid fas_01 in [0, 1).

    Mjuk uppstartsramp (0..0,5 s) förhindrar katapult-stegsprång på tunga 4-benta arter vid s=0!
    Vid fart_steglangd=True (Alt 6999): skala stegamplituden (q_interp - q_ref_mean) med Froude/Alexander
    sqrt(v_mal / v_ref) ovanför v_ref (upp till 1,52x; exakt 1,00x för v_mal <= v_ref!) så tunga
    fyrfotingar kan ta längre kliv i snabb lunk (2,0–2,6 m/s) utan att ändra lugn skritt!
    """
    n = q_ref_tab.shape[0]
    f = (fas_01 % 1.0) * n
    i0 = xp.floor(f).astype(xp.int32) % n
    i1 = (i0 + 1) % n
    w = (f - xp.floor(f)).astype(xp.float32)
    q_interp = (1.0 - w) * q_ref_tab[i0] + w * q_ref_tab[i1]
    if fart_steglangd:
        ratio_hi = xp.maximum(1.0, xp.abs(v_mal) / max(0.3, float(v_ref)))
        amp_hi = xp.clip(1.0 + 0.85 * (xp.sqrt(ratio_hi) - 1.0), 1.0, 1.52)
        q_interp = q_ref_mean + amp_hi * (q_interp - q_ref_mean)
    # Alt 4241 + Alt 7408: förlagan spelas absolut (skala=1,0 för v_mal >= 0,28 m/s), med mjuk C1-stoppramp
    # över 0,02->0,28 m/s så fotledsmålet aldrig hoppar +30° i ett enstaka 0,02 s-steg vid inbromsning!
    _u_v = xp.clip((v_mal - 0.02) / 0.26, 0.0, 1.0)
    skala = (_u_v * _u_v * (3.0 - 2.0 * _u_v)) * ramp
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
    _u_rz = xp.clip((v_mal - 0.02) / 0.26, 0.0, 1.0)
    skala = (_u_rz * _u_rz * (3.0 - 2.0 * _u_rz)) * ramp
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

# Alt 5684. Endast aktiverad för Edmontosaurus.
import numpy as np

# Rak, sväng och rask.
# Parametrar 0..12 avser ledreferens och framkoppling.
# Parametrar 13..24 avser återkoppling och sväng.
A=np.array([
 .0899573,.0848129,.1238226,.0099829,-.0120496,
 .0543357,-.0553252,.9627385,.8159402,
 .0017142,-.0014272,.0067805,-.0343994,
 .4667432,0.,1.15,.104,-.307,0.,
 .0204875,-.0083551,.441285,.441285,.95,.95])

B=np.array([
 .0539466,.0761552,.23,.0149165,-.0181421,
 .0685362,-.0341289,.9439002,.9310612,
 .0007286,.0000874,.011414,-.0161776,
 .5995009,-.0916487,.84,.0804515,-.2159222,
 .2829087,-.0045224,.0026958,.3884102,
 .4877264,.9470744,.6251527])

C=np.array([
 .1419758,.1162954,-.4920482,-.0505864,.0041777,
 .0060075,-.0240194,1.1898285,1.0353026,
 .0010125,.0050033,.0160571,-.0027716,
 .5271521,0.,1.15,.104,-.307,0.,
 0.,0.,.441285,.441285,.95,.95])

def prepare(env):
    q=np.asarray(env._q_ref_tab,dtype=float)
    assert q.shape[1]==45
    dt=env._ref_cykel_s/len(q)

    def diff(a):
        return (np.roll(a,-1,0)-np.roll(a,1,0))/(2*dt)

    dq=diff(q)
    dd=diff(dq)

    def table(x):
        k,l,f,a,b,h,g,u,v,s,t,y,z=x[:13]
        r=q+env._q_grav_ff_np
        r[:,[0,2,4]]*=f

        for j,K,O,H,U,S,Y in [
            (15,k,a,h,u,s,y),(33,l,b,g,v,t,z)
        ]:
            sl=slice(j,j+12)
            r[:,sl]=(1-U)*q[:,sl].mean(0)+U*(
                q[:,sl]+K*dq[:,sl]+S*dd[:,sl])
            for i,sign in [(j,1),(j+6,-1)]:
                r[:,i]+=O-.4*H
                r[:,i+3]+=H
                r[:,i+4]-=O+.6*H
                r[:,i+1]+=sign*Y
                r[:,i+5]-=sign*Y

        r[:,14]=0.
        return r

    return (
        np.stack([table(x) for x in (A,B,C)]),
        np.array([A,B,C])[:,13:]
    )

def control(pair,p,v,w,err,grav,act,scale,lo,hi,xp,q,ff):
    tab,params=pair
    turn=xp.minimum(1.,xp.abs(w)*4)
    fast=xp.clip((v-1.3149)/.8351,0.,1.)*(1-turn)
    weights=xp.stack([1-turn-fast,turn,fast])

    i=p*tab.shape[1]
    j=xp.floor(i).astype(xp.int32)
    table=xp.asarray(tab)
    pos=weights@(
        (1-i%1)*table[:,j%tab.shape[1]]
        +(i%1)*table[:,(j+1)%tab.shape[1]]
    )

    roll,ryaw,gain,pt,rf,rr,rc,rs,y1,y2,c1,c2=(
        weights@xp.asarray(params)
    )

    we=w*gain-.55*xp.clip(err,-.14,.14)*(1-.7*turn)
    ha=_hermite_stodvag(p,.992,.65,.03,.05,xp)*we
    hb=_hermite_stodvag(p,.492,.65,.03,.05,xp)*we

    for i in [1,3,5]:
        pos=_add_idx(pos,i,ryaw*w,xp)

    side=(
        roll*grav[1]+rc*xp.cos(2*np.pi*p)
        +rs*xp.sin(2*np.pi*p)
    )

    for i,h,sign in [
        (15,hb,1),(21,ha,-1),
        (33,ha,1),(39,hb,-1)
    ]:
        r=side+(rf if i<30 else rr)*h
        for k,d in [
            (2,-(y1 if i<30 else y2)*h),
            (1,r),
            (5,-(c1 if i<30 else c2)*r),
            (0,-sign*pt*h)
        ]:
            pos=_add_idx(pos,i+k,d,xp)

    # Återhämtning när bäckenet tippar framåt.
    t=weights[0]*xp.clip(24*(.029-grav[0]),0,1.3)
    for i,k in [
        (0,.07164),(2,.05216),(4,.03442),
        (15,.08),(21,.08),(33,.1),(39,.1),
        (19,-.08),(25,-.08),(37,-.1),(43,-.1)
    ]:
        pos=_add_idx(pos,i,k*t,xp)

    center=xp.clip(xp.where(v>.1,pos,q+ff),lo,hi)
    center=_set_idx(center,14,0.,xp)

    # P0 är redan stabilt. PPO tillåts finjustera.
    gain=xp.minimum(
        scale*.005,
        .98*xp.where(act<0,center-lo,hi-center)
    )
    gain=_set_idx(gain,14,0.,xp)
    return center+act*gain,q,center,gain
