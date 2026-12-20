#!/usr/bin/env python3
"""Alt 6059 (Rorelser): Colab L4 Warp-tränare och förregistrerad 500 Hz MuJoCo C-slutgrind för
den låsta 9 146 kg Tyrannosaurus rex-kroppen (fysik.json 84fdc925, nu=47):
  --lage strid   : Utfall, bett-håll-skak (gap från -16°), rival-kontakt (huvudradie 0,4047 m),
                   separat hållkraftsprov (1500 N drag under grepp) & 7-tons knuffparering
                   (obs_dim=172, förlustfri 157->172 varmstart från Alt 6058).
  --lage res_sig : Lägga sig / vila / resa sig upp från huk & fullt sidoläge (±60..88° V/H)
                   med exakt kapselunderkant före startlyft (obs_dim=157, 0,00e+00 V/H-symmetri).

Kör ALDRIG på lokal RTX 5080 — enbart CPU-torrprov (--torrprov) lokalt eller drive-fri Colab L4!
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import pickle
import shutil
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as brax_ppo
from mujoco_playground._src import wrapper as pg_wrapper

DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROT = os.path.dirname(DIR)
KOD_6042 = os.path.join(REPO_ROT, "alt6042_trex_last", "kod")
ARTER_6042 = os.path.join(REPO_ROT, "alt6042_trex_last", "arter", "Tyrannosaurus_rex")
for p in (DIR, KOD_6042):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import alt6059_trex_strid_och_res_sig as a6059
import colab_trana_alt4890_trex_p0_omg2 as sym_p0
from miljo_gemensam import berakna_fas_frekvensskala


def _euler_till_quat_np(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    q = np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)
    return q / np.linalg.norm(q)


def utvardera_strid_alt6059(
    env: a6059.Alt6059TrexStridEnv,
    infer_fn,
    med_rival: bool = False,
    dragkraft_n: float = 0.0,
) -> dict:
    """500 Hz MuJoCo C-slutgrind för Alt 6059 strid, rival-kontakt och separat hållkraftsprov."""
    g = a6059.ALT6059_GRINDER["strid"]
    m = env.mj_model
    d = mujoco.MjData(m)
    q_ref_tab = np.asarray(env._q_ref_tab, dtype=np.float64)
    q_ref_mean = np.asarray(env._q_ref_mean, dtype=np.float64)
    orig_pose = np.asarray(env._orig_pose, dtype=np.float64)
    default_pose = np.asarray(env._default_pose, dtype=np.float64)
    grav_ff = np.asarray(env._q_grav_ff_np, dtype=np.float64)
    lo = np.asarray(env._lowers, dtype=np.float64)
    hi = np.asarray(env._uppers, dtype=np.float64)
    act_scale_g = np.asarray(env._act_scale, dtype=np.float64)
    act_scale_s = np.asarray(env._act_scale_strid, dtype=np.float64)
    spets_ids = np.asarray(env._foot_site_ids)
    hal_ids = np.asarray(env._foot_hal_ids)
    kake_i = env._kake_idx
    kake_stangd = float(env._kake_stangd)
    huvud_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "huvud")
    dt = float(env.dt)
    substeps = int(env.n_substeps)
    n_steg = int(round(g["tid_s"] / dt))
    cmd_v_norm = float(getattr(env, "_cmd_v_norm", getattr(env._config, "cmd_v_norm", 2.25)))
    c_eval_z = float(env._c_eval_contact_z)

    scenarier = [
        (2.4, +0.9, 1.60, +1.0), (2.4, -0.9, 1.60, -1.0),
        (2.8, +0.5, 2.05, +1.0), (2.8, -0.5, 2.05, -1.0),
        (1.8, +1.1, 2.45, +1.0), (1.8, -1.1, 2.45, -1.0),
        (3.2, +0.2, 1.85, +1.0), (3.2, -0.2, 1.85, -1.0),
        (2.1, +0.0, 2.65, +1.0), (2.1, -0.0, 2.65, -1.0),
    ]
    knuff_prov = {0, 1, 2, 3, 4}

    prov_res = []
    skak_v_lista, skak_h_lista = [], []
    all_skak_cmd, all_skak_rel = [], []
    tot_flyg_steg = 0
    tot_steg = 0

    for idx_p, (dx0, dy0, z_mal, skak_tecken) in enumerate(scenarier):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = np.asarray(env._init_q, dtype=np.float64)
        d.qvel[:] = 0.0
        d.xfrc_applied[:] = 0.0
        if m.nmocap > 0:
            d.mocap_pos[0] = np.array([500.0, 0.0, 5.0], dtype=np.float64)
            d.mocap_quat[0] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        mujoco.mj_forward(m, d)
        p_nos0 = d.site_xpos[env._huvud_id].copy()
        mal_pos = np.array([p_nos0[0] + dx0, p_nos0[1] + dy0, z_mal], dtype=np.float64)
        mal_vel = np.zeros(3, dtype=np.float64)
        if med_rival and m.nmocap > 0:
            dxy0 = mal_pos[:2] - p_nos0[:2]
            u0 = dxy0 / max(1e-6, float(np.linalg.norm(dxy0)))
            d.mocap_pos[0] = np.array([
                mal_pos[0] + a6059.RIVAL_HUVUD_RADIE_M * u0[0],
                mal_pos[1] + a6059.RIVAL_HUVUD_RADIE_M * u0[1],
                mal_pos[2],
            ])
            yr0 = math.atan2(u0[1], u0[0])
            d.mocap_quat[0] = np.array([math.cos(0.5 * yr0), 0.0, 0.0, math.sin(0.5 * yr0)])
            mujoco.mj_forward(m, d)

        krock_utlost_eval = False
        last_act = np.zeros(m.nu, dtype=np.float32)
        fas = np.asarray(env._base_phase, dtype=np.float64).copy()
        prev_nos = p_nos0.copy()
        prev_fxy = 0.5 * (d.site_xpos[spets_ids, :2] + d.site_xpos[hal_ids, :2])
        grepp_aktivt = 0.0
        grepp_steg = 0
        utanfor_steg = 0
        skak_cmd = 0.0
        skak_quad = 0.0
        bett_tid = 0.0

        min_dist = 1e9
        max_gap = 0.0
        min_gap_bett = 1e9
        skak_farter = []
        skak_rel_farter = []
        glid_vals = []
        z_min = 1e9
        uppratt_steg = 0

        for s in range(n_steg):
            mat = d.xmat[env._backen_id].reshape(3, 3)
            grav = mat[2, :]
            linvel = mat.T @ d.qvel[:3]
            angvel = d.qvel[3:6]
            p_nos = d.site_xpos[env._huvud_id].copy()
            p_pel = d.xpos[env._backen_id].copy()
            v_cmd, wz_cmd, d_nos_lok, dist_nos = a6059.berakna_strid_kommand(mal_pos, p_nos, p_pel, mat, np)
            v_nos_w = (p_nos - prev_nos) / dt if s > 0 else np.zeros(3, dtype=np.float64)
            v_rel_lok = mat.T @ (mal_vel - v_nos_w)
            gap_now = max(0.0, float(d.qpos[7 + kake_i]) - kake_stangd)

            obs = a6059.berakna_strid_obs_alt6059(
                grav=grav,
                linvel=linvel,
                angvel=angvel,
                qpos_j=d.qpos[7:],
                default_pose=default_pose,
                qvel_j=d.qvel[6:],
                last_act=last_act,
                phase=fas,
                cmd=np.array([float(v_cmd), 0.0, float(wz_cmd)], dtype=np.float64),
                cmd_v_norm=cmd_v_norm,
                d_nos_lok=d_nos_lok,
                dz_w=float(mal_pos[2] - p_nos[2]),
                strid_lage=1.0,
                skak_cmd=skak_cmd,
                dist_nos=float(dist_nos),
                gap_kake=gap_now,
                bett_tid=bett_tid,
                grepp_aktivt=grepp_aktivt,
                v_rel_lok=v_rel_lok,
                skak_quad=skak_quad,
                xp=np,
            )
            act, _ = infer_fn(jp.array(obs), jax.random.PRNGKey(idx_p))
            last_act = 0.5 * np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0) + 0.5 * last_act

            fas_01 = ((fas[0] + math.pi) / (2.0 * math.pi)) % 1.0
            ctrl, w_walk, _ = a6059.berakna_strid_styrning_alt6059(
                fas_01=fas_01,
                q_ref_tab=q_ref_tab,
                q_ref_mean=q_ref_mean,
                orig_pose=orig_pose,
                grav_ff=grav_ff,
                act_filt=last_act.astype(np.float64),
                act_scale_g=act_scale_g,
                act_scale_s=act_scale_s,
                lo=lo,
                hi=hi,
                v_cmd=float(v_cmd),
                wz_cmd=float(wz_cmd),
                grav=grav,
                ref_v=env._ref_v,
                p0a_idx=env._p0a_idx,
                kake_idx=kake_i,
                kake_stangd=kake_stangd,
                hals_bas_pitch_idx=env._hals_bas_pitch_idx,
                arm_act_ids=env._arm_act_ids_list,
                dist_nos=float(dist_nos),
                grepp_aktivt=grepp_aktivt,
                xp=np,
            )
            d.ctrl[:] = np.clip(ctrl, lo, hi)

            # Separat hållkraftsprov: applicera verklig dragkraft (N) på skallen under aktivt grepp
            d.xfrc_applied[:] = 0.0
            if dragkraft_n > 0.0 and grepp_aktivt > 0.5 and huvud_body_id >= 0:
                f_dir = mat[:, 0] * 0.65 + mat[:, 1] * (0.76 * skak_tecken * math.sin(2.0 * math.pi * 0.8 * bett_tid))
                f_dir = f_dir / max(1e-6, float(np.linalg.norm(f_dir)))
                d.xfrc_applied[huvud_body_id, :3] = dragkraft_n * f_dir

            if med_rival and m.nmocap > 0:
                dxy_r = mal_pos[:2] - p_nos[:2]
                u_r = dxy_r / max(1e-6, float(np.linalg.norm(dxy_r)))
                d.mocap_pos[0] = np.array([
                    mal_pos[0] + a6059.RIVAL_HUVUD_RADIE_M * u_r[0],
                    mal_pos[1] + a6059.RIVAL_HUVUD_RADIE_M * u_r[1],
                    mal_pos[2],
                ])
                yr = math.atan2(u_r[1], u_r[0])
                d.mocap_quat[0] = np.array([math.cos(0.5 * yr), 0.0, 0.0, math.sin(0.5 * yr)])
                if not krock_utlost_eval and float(dist_nos) <= 0.68:
                    krock_utlost_eval = True
                    d.qvel[0:2] += mat[:2, 0] * (-1.05) + mat[:2, 1] * (0.45 * skak_tecken)

            if idx_p in knuff_prov and s in (250, 550, 800):
                d.qvel[1] += (0.95 if (s % 500 == 250) else -0.95)

            for _ in range(substeps):
                mujoco.mj_step(m, d)

            mat_n = d.xmat[env._backen_id].reshape(3, 3)
            p_nos_n = d.site_xpos[env._huvud_id].copy()
            p_pel_n = d.xpos[env._backen_id].copy()
            dist_n = float(np.linalg.norm(mal_pos - p_nos_n))
            gap_n = max(0.0, float(d.qpos[7 + kake_i]) - kake_stangd)
            min_dist = min(min_dist, dist_n)
            if 0.85 < dist_n < 3.50:
                max_gap = max(max_gap, gap_n)
            if dist_n <= 0.85:
                min_gap_bett = min(min_gap_bett, gap_n)

            utanfor_steg = (utanfor_steg + 1) if dist_n > 1.05 else 0
            grepp_nu = (dist_n <= 0.85 and gap_n <= 0.12) or (grepp_aktivt > 0.5 and utanfor_steg < 10)
            grepp_aktivt = 1.0 if grepp_nu else 0.0
            if grepp_nu:
                grepp_steg += 1
                v_nos_step = (p_nos_n - prev_nos) / dt
                v_lat_w = abs(float(np.dot(v_nos_step, mat_n[:, 1])))
                skak_farter.append(v_lat_w)
                v_rigid = d.qvel[:3] + np.cross(d.qvel[3:6], p_nos_n - p_pel_n)
                v_rel_lat = float(np.dot(v_nos_step - v_rigid, mat_n[:, 1]))
                skak_rel_farter.append(abs(v_rel_lat))
                all_skak_cmd.append(skak_cmd)
                all_skak_rel.append(v_rel_lat)
            else:
                grepp_steg = 0
            bett_tid = grepp_steg * dt
            skak_fas = 2.0 * math.pi * 1.30 * bett_tid
            skak_cmd = float(skak_tecken * math.cos(skak_fas) * grepp_aktivt)
            skak_quad = float(skak_tecken * math.sin(skak_fas) * grepp_aktivt)

            fz = np.minimum(d.site_xpos[spets_ids, 2], d.site_xpos[hal_ids, 2])
            fxy = 0.5 * (d.site_xpos[spets_ids, :2] + d.site_xpos[hal_ids, :2])
            fv = np.linalg.norm(fxy - prev_fxy, axis=-1) / dt
            z_min = min(z_min, float(np.min(fz)))
            tot_steg += 1
            if fz[0] > c_eval_z and fz[1] > c_eval_z:
                tot_flyg_steg += 1
            for fi in range(2):
                if fz[fi] <= c_eval_z:
                    glid_vals.append(float(fv[fi]))
            prev_fxy = fxy
            prev_nos = p_nos_n

            fsc = float(berakna_fas_frekvensskala(abs(float(v_cmd)), env._ref_v, np)) * float(w_walk)
            fas = ((fas + 2.0 * math.pi * dt * (fsc / env._ref_cykel_s) + math.pi) % (2.0 * math.pi)) - math.pi

            if p_pel_n[2] < 0.60 * env._hoft_z_ref or mat_n[2, 2] < 0.65 or not np.all(np.isfinite(d.qpos)):
                break
            uppratt_steg += 1

        skak_p80 = float(np.percentile(skak_farter, 80)) if skak_farter else 0.0
        skak_rel_p80 = float(np.percentile(skak_rel_farter, 80)) if skak_rel_farter else 0.0
        glid_p90 = float(np.percentile(glid_vals, 90)) if glid_vals else 9.9
        if idx_p % 2 == 0:
            skak_v_lista.append(skak_p80)
        else:
            skak_h_lista.append(skak_p80)
        ok_p = bool(
            uppratt_steg == n_steg
            and min_dist <= g["max_nos_avstand_m"]
            and max_gap >= g["min_gap_rad"]
            and min_gap_bett <= g["max_klamd_gap_rad"]
            and skak_p80 >= g["min_skak_fart_m_s"]
            and glid_p90 <= g["max_stod_glid_p90_m_s"]
            and z_min >= g["min_fot_z_m"]
        )
        prov_res.append({
            "idx": idx_p, "uppratt": uppratt_steg == n_steg, "min_dist_m": round(min_dist, 3),
            "max_gap_rad": round(max_gap, 3), "min_gap_bett_rad": round(min_gap_bett, 3),
            "skak_p80_m_s": round(skak_p80, 3), "skak_rel_p80_m_s": round(skak_rel_p80, 3),
            "glid_p90_m_s": round(glid_p90, 4), "z_min_cm": round(100.0 * z_min, 2),
            "knuff": idx_p in knuff_prov, "ok": ok_p,
        })

    sv_m = float(np.mean(skak_v_lista)) if skak_v_lista else 0.0
    sh_m = float(np.mean(skak_h_lista)) if skak_h_lista else 0.0
    asym = abs(sv_m - sh_m) / max(1e-6, max(sv_m, sh_m))
    skak_rel_corr = 0.0
    if len(all_skak_cmd) > 20 and np.std(all_skak_cmd) > 1e-4 and np.std(all_skak_rel) > 1e-4:
        skak_rel_corr = float(np.corrcoef(all_skak_cmd, all_skak_rel)[0, 1])
    n_uppratt = sum(1 for r in prov_res if r["uppratt"])
    n_ok = sum(1 for r in prov_res if r["ok"])
    n_knuff = sum(1 for r in prov_res if r["knuff"] and r["uppratt"])
    gron = bool(
        n_ok >= g["min_uppratt_av_10"]
        and n_knuff >= g["min_knuff_uppratt_av_5"]
        and asym <= g["max_skak_asym_kvot"]
    )
    return {
        "gron": gron, "n_ok": n_ok, "n_uppratt": n_uppratt, "n_knuff_uppratt": n_knuff,
        "skak_v_snitt": round(sv_m, 3), "skak_h_snitt": round(sh_m, 3), "skak_asym_kvot": round(asym, 4),
        "skak_rel_corr": round(skak_rel_corr, 4),
        "flygfas_andel": round(tot_flyg_steg / max(1, tot_steg), 4),
        "glid_p90_snitt": round(float(np.mean([r["glid_p90_m_s"] for r in prov_res])), 4),
        "prov": prov_res,
    }


def utvardera_res_sig_alt6059(eval_env: a6059.Alt6059TrexResSigEnv, infer_fn) -> dict:
    """Deterministisk 500 Hz MuJoCo C-slutgrind för Alt 6059 resa sig (13 startlägen + 6 rena fall).
    Astra Fälla 1: stängd käke = -0,279253 rad.
    Astra Fälla 2: samtliga starter lyfts med verklig kapselunderkant (inkl. 0,4047 m huvudradie)!
    """
    g = a6059.ALT6059_GRINDER["res_sig"]
    m = eval_env.mj_model
    d = mujoco.MjData(m)
    orig_pose = np.asarray(eval_env._orig_pose, dtype=np.float64)
    default_pose = np.asarray(eval_env._default_pose, dtype=np.float64)
    grav_ff = np.asarray(eval_env._q_grav_ff_np, dtype=np.float64)
    res_scale = np.asarray(eval_env._res_scale, dtype=np.float64)
    lowers = np.asarray(eval_env._lowers, dtype=np.float64)
    uppers = np.asarray(eval_env._uppers, dtype=np.float64)
    kake_idx = int(eval_env._kake_idx)
    kake_stangd = float(eval_env._kake_stangd)
    kropp_ids = np.asarray(eval_env._kropp_geom_ids, dtype=np.int32)
    center = np.clip(orig_pose + grav_ff, lowers, uppers)
    center[kake_idx] = kake_stangd
    dt = float(eval_env.dt)
    substeps = int(eval_env.n_substeps)
    n_steg = int(round(g["tid_s"] / dt))
    max_lut_cos = math.cos(math.radians(g["max_lutning_deg"]))

    scenarier = [
        ("vila", +0.05, +0.10, 0.72),
        ("vila", -0.05, +0.10, 0.72),
        ("vila", +0.20, -0.15, 0.68),
        ("vila", -0.20, -0.15, 0.68),
        ("vila",  0.00, +0.25, 0.65),
        ("sida_v", +math.radians(55.0), +0.05, 0.48),
        ("sida_v", +math.radians(65.0), -0.10, 0.45),
        ("sida_v", +math.radians(75.0), +0.10, 0.44),
        ("sida_v", +math.radians(85.0),  0.00, 0.44),
        ("sida_h", -math.radians(55.0), +0.05, 0.48),
        ("sida_h", -math.radians(65.0), -0.10, 0.45),
        ("sida_h", -math.radians(75.0), +0.10, 0.44),
        ("sida_h", -math.radians(85.0),  0.00, 0.44),
    ]
    prov_res = []
    for idx_p, (kat, roll, pitch, z_frac) in enumerate(scenarier):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = np.asarray(eval_env._init_q, dtype=np.float64)
        d.qpos[2] = z_frac * float(eval_env._hoft_z_ref)
        d.qpos[3:7] = _euler_till_quat_np(roll, pitch, 0.0)
        q_j = np.clip(orig_pose, lowers, uppers)
        q_j[kake_idx] = kake_stangd
        d.qpos[7:] = q_j
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)

        # Astra Fälla 2: lyft efter verklig kapselbotten (aldrig geom-centrum!)
        bottnar = d.geom_xpos[kropp_ids, 2] - np.abs(d.geom_xmat[kropp_ids, 8]) * m.geom_size[kropp_ids, 1] - m.geom_size[kropp_ids, 0]
        min_b0 = float(np.min(bottnar))
        if min_b0 < 0.005:
            d.qpos[2] += 0.005 - min_b0
            mujoco.mj_forward(m, d)

        last_act = np.zeros(m.nu, dtype=np.float64)
        phase = np.asarray(eval_env._base_phase, dtype=np.float64).copy()
        key = jax.random.PRNGKey(6059 + idx_p)
        tid_upp = None
        hall_s = 0.0
        max_hall_s = 0.0
        max_kake_gap = 0.0
        max_hoft_kvot = 0.0
        min_ben_gap = 10.0
        expl = False

        for s in range(n_steg):
            mat = d.xmat[eval_env._backen_id].reshape(3, 3)
            grav = mat[2, :]
            linvel = mat.T @ d.qvel[:3]
            angvel = d.qvel[3:6]
            yaw_now = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
            yaw_err = math.atan2(math.sin(yaw_now), math.cos(yaw_now))
            obs = np.clip(
                np.concatenate([
                    grav, linvel * 0.5, angvel * 0.25,
                    d.qpos[7:] - default_pose, d.qvel[6:] * 0.2, last_act,
                    np.sin(phase), np.cos(phase),
                    np.array([0.0, yaw_err, 0.0], dtype=np.float32),
                ]).astype(np.float32),
                -10.0, 10.0,
            )
            act, _ = infer_fn(jp.array(obs), key)
            act_np = np.clip(np.asarray(act, dtype=np.float64), -1.0, 1.0)
            act_np[kake_idx] = 0.0
            act_filt = 0.5 * act_np + 0.5 * last_act
            last_act = act_filt
            gain = np.where(
                act_filt < 0.0,
                np.minimum(res_scale, 0.98 * (center - lowers)),
                np.minimum(res_scale, 0.98 * (uppers - center)),
            )
            gain[kake_idx] = 0.0
            d.ctrl[:] = np.clip(center + act_filt * gain, lowers, uppers)
            for _ in range(substeps):
                mujoco.mj_step(m, d)
            if not np.all(np.isfinite(d.qpos)) or float(np.max(np.abs(d.qvel))) > 80.0:
                expl = True
                break
            gap_ben = float(a6059.berakna_ben_kapsel_gap(
                d.geom_xpos, d.geom_xmat, m.geom_size,
                eval_env._ben_v_geom_ids, eval_env._ben_h_geom_ids, xp=np,
            ))
            min_ben_gap = min(min_ben_gap, gap_ben)
            z_kvot = float(d.xpos[eval_env._backen_id, 2]) / max(0.2, float(eval_env._hoft_z_ref))
            gz = float(d.xmat[eval_env._backen_id, 8])
            max_hoft_kvot = max(max_hoft_kvot, z_kvot)
            max_kake_gap = max(max_kake_gap, abs(float(d.qpos[7 + kake_idx]) - kake_stangd))
            if z_kvot >= g["min_hoft_kvot"] and gz >= max_lut_cos:
                if tid_upp is None:
                    tid_upp = (s + 1) * dt
                hall_s += dt
                max_hall_s = max(max_hall_s, hall_s)
            else:
                hall_s = 0.0

        ok_p = bool(
            (not expl)
            and (tid_upp is not None and tid_upp <= g["max_tid_upp_s"])
            and max_hall_s >= g["min_hall_uppratt_s"]
            and max_kake_gap <= g["max_kake_gap_rad"]
        )
        prov_res.append({
            "idx": idx_p, "kat": kat, "roll_deg": round(math.degrees(roll), 1),
            "tid_upp_s": round(tid_upp, 2) if tid_upp is not None else None,
            "max_hall_s": round(max_hall_s, 2), "max_hoft_kvot": round(max_hoft_kvot, 3),
            "max_kake_gap_rad": round(max_kake_gap, 4),
            "min_ben_gap_cm": round(100.0 * min_ben_gap, 2),
            "expl": expl, "ok": ok_p,
        })

    n_vila = sum(1 for r in prov_res if r["kat"] == "vila" and r["ok"])
    n_sv = sum(1 for r in prov_res if r["kat"] == "sida_v" and r["ok"])
    n_sh = sum(1 for r in prov_res if r["kat"] == "sida_h" and r["ok"])
    gron = bool(n_vila >= g["min_vila_av_5"] and n_sv >= g["min_sida_v_av_4"] and n_sh >= g["min_sida_h_av_4"])
    return {
        "gron": gron, "n_ok": n_vila + n_sv + n_sh, "n_vila": n_vila, "n_sida_v": n_sv, "n_sida_h": n_sh,
        "snitt_hoft_kvot": round(float(np.mean([r["max_hoft_kvot"] for r in prov_res])), 3),
        "snitt_hall_s": round(float(np.mean([r["max_hall_s"] for r in prov_res])), 2),
        "min_ben_gap_cm": round(min(r["min_ben_gap_cm"] for r in prov_res), 2),
        "prov": prov_res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lage", choices=["strid", "res_sig"], required=True)
    ap.add_argument("--timesteps", type=int, default=16_384_000)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--num-evals", type=int, default=11)
    ap.add_argument("--lr", type=float, default=4.0e-5)
    ap.add_argument("--ent", type=float, default=0.0008)
    ap.add_argument("--seed", type=int, default=6059)
    ap.add_argument("--alt-tag", type=str, default="Alt 6059")
    ap.add_argument("--warmstart-pkl", type=str, default="")
    ap.add_argument("--restore-value", action="store_true")
    ap.add_argument("--impl", choices=["jax", "warp"], default="warp")
    ap.add_argument("--naconmax", type=int, default=32768)
    ap.add_argument("--njmax", type=int, default=200)
    ap.add_argument("--rival-andel", type=float, default=0.80)
    ap.add_argument("--ut-mapp", type=str, default=DIR)
    ap.add_argument("--torrprov", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.ut_mapp, exist_ok=True)
    map_path = os.path.join(ARTER_6042, "Tyrannosaurus_rex_mappning.json")
    ref_ga = os.path.join(ARTER_6042, "Tyrannosaurus_rex_ref_ga.npz")
    xml_path = (
        os.path.join(DIR, "Tyrannosaurus_rex_alt6059_rival.xml")
        if args.lage == "strid"
        else os.path.join(ARTER_6042, "Tyrannosaurus_rex_alt3471.xml")
    )
    map_doc = json.load(open(map_path, encoding="utf-8"))
    map_doc["xml"] = xml_path

    if args.lage == "strid":
        cfg_train = a6059.make_alt6059_strid_config(
            strid_andel=1.0,
            aktivera_knuff=True,
            mjx_impl=args.impl,
            naconmax=args.naconmax,
            njmax=args.njmax,
            rival_aktiv=True,
            rival_andel=args.rival_andel,
        )
        cfg_eval = a6059.make_alt6059_strid_config(
            strid_andel=1.0,
            aktivera_knuff=False,
            mjx_impl=args.impl,
            naconmax=args.naconmax,
            njmax=args.njmax,
            rival_aktiv=True,
            rival_andel=args.rival_andel,
        )
        env = a6059.Alt6059TrexStridEnv(map_doc, cfg_train, ref_ga_path=ref_ga)
        eval_env = a6059.Alt6059TrexStridEnv(map_doc, cfg_eval, ref_ga_path=ref_ga)
        o_perm, o_sign, a_perm, a_sign = a6059.bygg_obs_spegel_karta_strid(env)
        ep_len = 1000
    else:
        cfg_r = a6059.make_alt6059_res_sig_config(
            svarighetsgrad=1.0, mjx_impl=args.impl, naconmax=args.naconmax, njmax=args.njmax,
        )
        env = a6059.Alt6059TrexResSigEnv(map_doc, cfg_r, ref_ga_path=ref_ga)
        eval_env = a6059.Alt6059TrexResSigEnv(map_doc, cfg_r, ref_ga_path=ref_ga)
        o_perm, o_sign, a_perm, a_sign = sym_p0.bygg_obs_spegel_karta(env)
        ep_len = 500

    print(
        f"[ALT 6059 BEKRÄFTAD] lage={args.lage} | impl={getattr(env._mjx_model, 'impl', None)} "
        f"| xml={os.path.basename(xml_path)} | nu={env.action_size} | obs={env.observation_size} "
        f"| kake_idx={env._kake_idx} kake_stangd={env._kake_stangd:.4f} rad | nmocap={env.mj_model.nmocap}",
        flush=True,
    )

    make_networks = functools.partial(
        sym_p0.make_symmetric_ppo_networks,
        o_perm=o_perm, o_sign=o_sign, a_perm=a_perm, a_sign=a_sign,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )

    if args.torrprov:
        st = env.reset(jax.random.PRNGKey(6059))
        if args.lage == "res_sig":
            min_b = float(jp.min(env._min_kapsel_botten_jax(st.data)))
            assert min_b >= 0.004, f"Astra Fälla 2 misslyckades: min_botten={min_b:.4f} m!"
            print(f"  [ASTRA FÄLLA 2 OK] min_kapsel_botten={min_b*100:.2f} cm (>= +0,40 cm)", flush=True)
        for _k in range(3):
            st = env.step(st, jp.zeros((env.action_size,), dtype=jp.float32))
        assert st.obs.shape == (env.observation_size,), f"obs shape fel: {st.obs.shape}"
        assert bool(jp.all(jp.isfinite(st.obs))), "NaN/Inf i obs under torrprov!"
        if args.warmstart_pkl:
            ws_p = args.warmstart_pkl if os.path.isabs(args.warmstart_pkl) else os.path.join(REPO_ROT, args.warmstart_pkl)
            p_in = pickle.load(open(ws_p, "rb"))
            p_pad = (
                a6059.utoka_params_gang_till_strid(p_in, env.observation_size, env._kake_idx)
                if args.lage == "strid"
                else p_in
            )
            net = make_networks(env.observation_size, env.action_size, preprocess_observations_fn=running_statistics.normalize)
            inf = ppo_networks.make_inference_fn(net)(p_pad, deterministic=True)
            o_t = jp.array(st.obs, dtype=jp.float32)
            o_m = o_t[jp.array(o_perm)] * jp.array(o_sign)
            a1, _ = inf(o_t, jax.random.PRNGKey(0))
            a2, _ = inf(o_m, jax.random.PRNGKey(0))
            sym_err = float(jp.max(jp.abs(a2 - a1[jp.array(a_perm)] * jp.array(a_sign))))
            assert sym_err < 1e-5, f"Symmetrifel {sym_err}"
            print(f"  [WARMSTART+SYM OK] sym_err={sym_err:.2e}", flush=True)
        print(f"ALT6059_{args.lage.upper()}_TORRPROV_GRON | obs={env.observation_size} act={env.action_size}")
        return

    restore_params = None
    restore_value_fn = False
    snap_paths: list[tuple[str, str]] = []
    if args.warmstart_pkl:
        ws_p = args.warmstart_pkl if os.path.isabs(args.warmstart_pkl) else os.path.join(REPO_ROT, args.warmstart_pkl)
        with open(ws_p, "rb") as f:
            p_in = pickle.load(f)
        obs_in = int(p_in[0].mean.shape[0])
        if args.lage == "strid":
            p_ws = a6059.utoka_params_gang_till_strid(p_in, env.observation_size, env._kake_idx)
        else:
            p_ws = p_in
        restore_params = p_ws
        restore_value_fn = bool(args.restore_value)
        p0_saved = os.path.join(args.ut_mapp, f"trex_alt6059_{args.lage}_ckpt0_params.pkl")
        with open(p0_saved, "wb") as f:
            pickle.dump(p_ws, f)
        snap_paths.append(("ckpt0", p0_saved))
        print(f"[ALT 6059] Varmstart {obs_in}->{env.observation_size} laddad från {ws_p} (restore_value_fn={restore_value_fn})", flush=True)

    t0 = time.time()
    out_best = os.path.join(args.ut_mapp, f"trex_alt6059_{args.lage}_best_params.pkl")
    out_last = os.path.join(args.ut_mapp, f"trex_alt6059_{args.lage}_last_params.pkl")
    out_vald = os.path.join(args.ut_mapp, f"trex_alt6059_{args.lage}_vald_grind_params.pkl")
    meta_path = os.path.join(args.ut_mapp, f"trex_alt6059_{args.lage}_colab_meta.json")
    snap_dir = os.path.join(args.ut_mapp, f"snapshots_{args.lage}")
    os.makedirs(snap_dir, exist_ok=True)
    best_rew = [-1e9]
    best_step = [0]
    hist = []
    step_to_pkl: dict[int, str] = {}
    eval_cnt = [0]
    snap_evals = {3, 6, 9} if args.num_evals <= 11 else {4, 8, 12}

    def save_ckpt(current_step, make_policy, params):
        eval_cnt[0] += 1
        step_i = int(current_step)
        with open(out_last + ".tmp", "wb") as f:
            pickle.dump(params, f)
        os.replace(out_last + ".tmp", out_last)
        sp_all = os.path.join(snap_dir, f"step_{step_i:09d}.pkl")
        with open(sp_all + ".tmp", "wb") as f:
            pickle.dump(params, f)
        os.replace(sp_all + ".tmp", sp_all)
        step_to_pkl[step_i] = sp_all
        if eval_cnt[0] in snap_evals:
            snap_paths.append((f"snap_{eval_cnt[0]:02d}", sp_all))

    def progress(num_steps, metrics):
        step_i = int(num_steps)
        rew = float(metrics.get("eval/episode_reward", 0.0))
        elen = float(metrics.get("eval/avg_episode_length", 0.0))
        hist.append({"step": step_i, "tid_s": round(time.time() - t0, 1), "eval_reward": round(rew, 3), "avg_ep_len": round(elen, 1)})
        print(f"  [alt6059-{args.lage}] step={step_i:>10,d} ({time.time()-t0:5.0f}s) eval_rew={rew:+8.2f} ep_len={elen:6.1f}", flush=True)
        if rew >= best_rew[0] or not os.path.isfile(out_best):
            best_rew[0] = rew
            best_step[0] = step_i
            src = step_to_pkl.get(step_i, out_last)
            if os.path.isfile(src):
                shutil.copy2(src, out_best)
        json.dump(
            {
                "alt": f"{args.alt_tag} (Låst 9146 kg T. rex {args.lage} 500 Hz)",
                "lage": args.lage, "obs_dim": int(env.observation_size), "action_dim": int(env.action_size),
                "kake_stangd_rad": env._kake_stangd, "lr": args.lr, "ent": args.ent, "seed": args.seed,
                "actual_timesteps": step_i, "target_timesteps": args.timesteps,
                "best_step": best_step[0], "best_eval_reward": best_rew[0], "tid_s": round(time.time() - t0, 1), "hist": hist,
            },
            open(meta_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False,
        )

    train_kw = dict(
        environment=env,
        eval_env=eval_env,
        wrap_env_fn=functools.partial(pg_wrapper.wrap_for_brax_training, full_reset=True),
        num_timesteps=args.timesteps,
        num_evals=args.num_evals,
        reward_scaling=1.0,
        episode_length=ep_len,
        normalize_observations=True,
        deterministic_eval=True,
        action_repeat=1,
        unroll_length=20,
        num_minibatches=32,
        num_updates_per_batch=4,
        discounting=0.995,
        learning_rate=args.lr,
        entropy_cost=args.ent,
        num_envs=args.num_envs,
        batch_size=256,
        network_factory=make_networks,
        progress_fn=progress,
        policy_params_fn=save_ckpt,
        seed=args.seed,
    )
    if restore_params is not None:
        train_kw["restore_params"] = restore_params
        train_kw["restore_value_fn"] = restore_value_fn

    make_inf, params, _ = brax_ppo.train(**train_kw)
    with open(out_last + ".tmp", "wb") as f:
        pickle.dump(params, f)
    os.replace(out_last + ".tmp", out_last)
    if not os.path.isfile(out_best):
        shutil.copy2(out_last, out_best)

    kandidater = list(snap_paths) + [("best", out_best), ("last", out_last)]
    utfall = {}
    basta_et, basta_po, basta_p = None, None, None
    for et, pkl_p in kandidater:
        if not os.path.isfile(pkl_p):
            continue
        inf = jax.jit(make_inf(pickle.load(open(pkl_p, "rb")), deterministic=True))
        if args.lage == "strid":
            res = utvardera_strid_alt6059(eval_env, inf, med_rival=False, dragkraft_n=0.0)
            res_riv = utvardera_strid_alt6059(eval_env, inf, med_rival=True, dragkraft_n=0.0)
            res_hk = utvardera_strid_alt6059(eval_env, inf, med_rival=True, dragkraft_n=1500.0)
            res["rival_prov"] = {k: res_riv[k] for k in ("gron", "n_ok", "n_uppratt", "n_knuff_uppratt", "glid_p90_snitt", "skak_rel_corr")}
            res["hallkraft_1500N_prov"] = {k: res_hk[k] for k in ("gron", "n_ok", "n_uppratt", "n_knuff_uppratt", "glid_p90_snitt")}
            utfall[et] = res
            avg_dist = float(np.mean([r["min_dist_m"] for r in res["prov"]]))
            avg_skak = float(np.mean([r["skak_p80_m_s"] for r in res["prov"]]))
            po = (
                int(res_hk["n_uppratt"] >= 9),
                int(res_riv["n_uppratt"] >= 9),
                int(res["gron"]),
                res_riv["n_ok"],
                res["n_ok"],
                res_hk["n_uppratt"],
                round(-res_riv["glid_p90_snitt"] - 0.5 * res["glid_p90_snitt"] + 0.3 * res["skak_rel_corr"], 4),
            )
            print(
                f"  [ALT6059 STRID {et:8s}] R0(gron={res['gron']} ok={res['n_ok']}/10 up={res['n_uppratt']}/10 "
                f"kn={res['n_knuff_uppratt']}/5 glid={res['glid_p90_snitt']:.3f} dist={avg_dist:.2f}m skak={avg_skak:.2f}) "
                f"| RIVAL(ok={res_riv['n_ok']}/10 up={res_riv['n_uppratt']}/10) "
                f"| DRAG1500N(ok={res_hk['n_ok']}/10 up={res_hk['n_uppratt']}/10)",
                flush=True,
            )
        else:
            res = utvardera_res_sig_alt6059(eval_env, inf)
            utfall[et] = res
            po = (
                int(res["gron"]),
                res["n_ok"],
                res["n_sida_v"] + res["n_sida_h"],
                res["n_vila"],
                round(res["snitt_hall_s"] + 0.2 * min(res["min_ben_gap_cm"], 5.0), 3),
            )
            print(
                f"  [ALT6059 RES_SIG {et:8s}] gron={res['gron']} ok={res['n_ok']}/13 "
                f"(vila={res['n_vila']}/5 V={res['n_sida_v']}/4 H={res['n_sida_h']}/4) "
                f"hoft={res['snitt_hoft_kvot']:.3f} hall={res['snitt_hall_s']:.2f}s ben_gap={res['min_ben_gap_cm']:.1f}cm",
                flush=True,
            )
        if basta_po is None or po > basta_po:
            basta_po, basta_et, basta_p = po, et, pkl_p

    if basta_p:
        shutil.copy2(basta_p, out_vald)
    utfall["_vald_basta_grind"] = {"etikett": basta_et, "poang": list(basta_po or ())}
    eval_json = os.path.join(args.ut_mapp, f"alt6059_trex_{args.lage}_eval.json")
    json.dump(utfall, open(eval_json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"[ALT 6059 {args.lage.upper()} VALD] {basta_et} -> {out_vald}", flush=True)


if __name__ == "__main__":
    main()
