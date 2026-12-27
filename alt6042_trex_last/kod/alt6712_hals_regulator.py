#!/usr/bin/env python3
"""Gemensam 50 Hz kopplad hals-/huvud-PD-regulator med fördelad korrigering över halskedjan (Alt 6712 / Alt 6723).

Arbetar identiskt i JAX/Warp (xp=jax.numpy), CPU C-MuJoCo-utvärdering (xp=numpy) och fristående
filmprov: uppdaterar ställdonens målvinklar vid 50 Hz (hålls över 10 st 500 Hz MuJoCo-delsteg)
fördelat 40 % / 35 % / 25 % över hals_bas_yaw, hals_topp_yaw och huvud_yaw samt mild roll-dämpning
55 % / 45 % över hals_bas_roll och hals_topp_roll, med noll direkt ingrepp på rygglederna.
"""
from __future__ import annotations

import numpy as np


def wrap_ang(a, xp):
    return xp.arctan2(xp.sin(a), xp.cos(a))


def blick_puls(t_s, t0, amp, dur=4.0, ramp=0.6, xp=np):
    """Mjuk kosinusrampad ihållande avsiktlig blick (flera steg på konstant mål mellan ramperna)."""
    dt_in = t_s - t0
    u_up = xp.clip(dt_in / ramp, 0.0, 1.0)
    u_dn = xp.clip((dur - dt_in) / ramp, 0.0, 1.0)
    env_up = 0.5 * (1.0 - xp.cos(xp.pi * u_up))
    env_dn = 0.5 * (1.0 - xp.cos(xp.pi * u_dn))
    aktiv = (dt_in > 0.0) & (dt_in < dur)
    return xp.where(aktiv, amp * env_up * env_dn, xp.float32(0.0) if xp is not np else 0.0)


def bygg_hals_meta(mj_model) -> dict:
    """Hämtar exakta kropps- och ställdonsindex för 50 Hz hals-/huvudregulatorn (alla arter: 1–4 hals-/huvudleder)."""
    import mujoco
    act_namn = [mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(mj_model.nu)]
    idx = {nm: i for i, nm in enumerate(act_namn)}
    brost_id = -1
    for bnm in ("rygg_fram", "rygg2", "rygg_mitt", "rygg1", "rygg_bak", "backen"):
        bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, bnm)
        if bid >= 0:
            brost_id = bid
            break
    huv_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "huvud")

    yaw_cands = [
        ("act_hals_bas_yaw", 0.40),
        ("act_hals_mitt_yaw", 0.35),
        ("act_hals_topp_yaw", 0.35),
        ("act_huvud_yaw", 0.25),
    ]
    roll_cands = [
        ("act_hals_bas_roll", 0.45),
        ("act_hals_mitt_roll", 0.45),
        ("act_hals_topp_roll", 0.55),
        ("act_huvud_roll", 0.45),
    ]
    pitch_cands = [
        ("act_hals_bas_pitch", 0.40),
        ("act_hals_mitt_pitch", 0.35),
        ("act_hals_topp_pitch", 0.35),
        ("act_huvud_pitch", 0.25),
    ]
    yaw_hits = [(int(idx[k]), w) for k, w in yaw_cands if k in idx]
    roll_hits = [(int(idx[k]), w) for k, w in roll_cands if k in idx]
    pitch_hits = [(int(idx[k]), w) for k, w in pitch_cands if k in idx]
    yaw_sum = sum(w for _, w in yaw_hits)
    roll_sum = sum(w for _, w in roll_hits)
    pitch_sum = sum(w for _, w in pitch_hits)
    giltig = (brost_id >= 0 and huv_id >= 0 and len(yaw_hits) >= 1)
    har_pitch = (brost_id >= 0 and huv_id >= 0 and len(pitch_hits) >= 1)
    return {
        "giltig": bool(giltig),
        "har_pitch": bool(har_pitch),
        "brost_id": int(brost_id),
        "huv_id": int(huv_id),
        "yaw_ids": tuple(i for i, _ in yaw_hits) if giltig else (),
        "roll_ids": tuple(i for i, _ in roll_hits) if (giltig and roll_hits) else (),
        "pitch_ids": tuple(i for i, _ in pitch_hits) if har_pitch else (),
        "yaw_w": tuple(w / yaw_sum for _, w in yaw_hits) if (giltig and yaw_sum > 0.0) else (),
        "roll_w": tuple(w / roll_sum for _, w in roll_hits) if (giltig and roll_sum > 0.0) else (),
        "pitch_w": tuple(w / pitch_sum for _, w in pitch_hits) if (har_pitch and pitch_sum > 0.0) else (),
    }


def korrigera(
    raw_ctrl,
    xmat_brost,
    xmat_huv,
    prev_huv_yaw,
    target_yaw,
    wz_mal,
    blick_rel,
    dt_ctrl,
    lowers,
    uppers,
    meta: dict,
    xp=np,
    kp_yaw: float = 0.65,
    kd_yaw: float = 0.22,
    ff_brost: float = 1.00,
    blend_yaw: float = 0.92,
    kp_roll: float = 0.55,
    blend_roll: float = 0.65,
    kp_pitch: float = 0.0,
    kd_pitch: float = 0.0,
    ff_pitch_brost: float = 0.0,
    blend_pitch: float = 0.0,
    pitch_mal: float = 0.0,
    prev_huv_pitch=None,
):
    """Tillämpar 50 Hz kopplad hals-/huvud-PD över halskedjan utan ryggingrepp. Returnerar (ctrl_ny, yaw_huv)."""
    if not meta.get("giltig", False):
        return raw_ctrl, prev_huv_yaw

    bm = xmat_brost.reshape(3, 3)
    hm = xmat_huv.reshape(3, 3)
    yaw_brost = xp.arctan2(bm[1, 0], bm[0, 0])
    yaw_huv = xp.arctan2(hm[1, 0], hm[0, 0])
    roll_huv = xp.arctan2(hm[2, 1], hm[2, 2])
    omega_huv_z = wrap_ang(yaw_huv - prev_huv_yaw, xp) / dt_ctrl

    theta_huv_mal = target_yaw + 0.35 * wz_mal + blick_rel
    d_brost = wrap_ang(theta_huv_mal - yaw_brost, xp)
    e_huv = wrap_ang(theta_huv_mal - yaw_huv, xp)
    d_yaw_tot = xp.clip(ff_brost * d_brost + kp_yaw * e_huv + kd_yaw * (wz_mal - omega_huv_z), -0.90, 0.90)
    d_roll_tot = xp.clip(-kp_roll * roll_huv, -0.35, 0.35)

    out = raw_ctrl.copy() if xp is np else raw_ctrl
    for j_id, w in zip(meta["yaw_ids"], meta["yaw_w"]):
        q_mal = xp.clip(w * d_yaw_tot, lowers[j_id], uppers[j_id])
        val = xp.clip(blend_yaw * q_mal + (1.0 - blend_yaw) * out[j_id], lowers[j_id], uppers[j_id])
        if xp is np:
            out[j_id] = float(val)
        else:
            out = out.at[j_id].set(val)
    for j_id, w in zip(meta["roll_ids"], meta["roll_w"]):
        q_mal = xp.clip(w * d_roll_tot, lowers[j_id], uppers[j_id])
        val = xp.clip(blend_roll * q_mal + (1.0 - blend_roll) * out[j_id], lowers[j_id], uppers[j_id])
        if xp is np:
            out[j_id] = float(val)
        else:
            out = out.at[j_id].set(val)
    if blend_pitch > 0.0 and meta.get("har_pitch", False):
        pitch_brost = xp.arctan2(-bm[2, 0], xp.sqrt(bm[2, 1] * bm[2, 1] + bm[2, 2] * bm[2, 2]))
        pitch_huv = xp.arctan2(-hm[2, 0], xp.sqrt(hm[2, 1] * hm[2, 1] + hm[2, 2] * hm[2, 2]))
        omega_huv_p = ((pitch_huv - prev_huv_pitch) / dt_ctrl) if (prev_huv_pitch is not None and kd_pitch > 0.0) else 0.0
        d_pitch_tot = xp.clip(
            ff_pitch_brost * (pitch_mal - pitch_brost) + kp_pitch * (pitch_mal - pitch_huv) - kd_pitch * omega_huv_p,
            -0.55,
            0.55,
        )
        for j_id, w in zip(meta["pitch_ids"], meta["pitch_w"]):
            q_mal = xp.clip(w * d_pitch_tot, lowers[j_id], uppers[j_id])
            val = xp.clip(blend_pitch * q_mal + (1.0 - blend_pitch) * out[j_id], lowers[j_id], uppers[j_id])
            if xp is np:
                out[j_id] = float(val)
            else:
                out = out.at[j_id].set(val)
    return out, yaw_huv
