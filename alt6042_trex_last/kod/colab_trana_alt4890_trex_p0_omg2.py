#!/usr/bin/env python3
"""Alt 4890 / Alt 4902 (Rorelser): Tyrannosaurus rex P0 Omg 2 — WARMSTART från Alt 4858
med SAMTLIGA sex av Astras P0-rättningar (Alt 4897, P0-A till P0-F):

- P0-A: Exakt spegelsymmetrisk, fasberoende svängstyrning, mild rakgångsåterkoppling, stängd käke,
  framsvingsmarginal på lår-pitch och riktad linjär marginalskala (0,98 * kvarvarande marginal).
- P0-B: Kommandoanpassad förlaga q_pose_mal i både motorstyrning och r_pose.
- P0-C: Separerad girhastighetsbelöning (r_p_wz) och kursbelöning (r_p_heading).
- P0-D: Gemensam Froude-frekvensskala i reset/step/utvärdering, episode_length=1000, blandade
  kommandolängder (250/500/1000), discounting=0,995, explicit full_reset=True i Brax-wrapper,
  både accelererad och omedelbar jaktstart.
- P0-E: Fullständig 500 Hz delstegskraftintegration i världens Z-axel (con.frame.T @ cf[:3]),
  krafttoppar i kroppstyngder, 500 Hz kraftavbrott, fysiska ledövertramp och momentmättnad.
- P0-F: Skärpt, NaN-säker 11-punkts maskingrind (10/10, 6/6, 5/5, 5/5), exakt samma tidsfönster
  för samtliga mått, samt checkpointurval styrt av strikt grindprestanda (aldrig sämre än Checkpoint 0).
"""
from __future__ import annotations

import functools
import hashlib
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
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as brax_ppo
from mujoco_playground._src import wrapper as pg_wrapper

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
_VERK_LOKAL = "/home/hakan/sandbox/pi-rorelser/n10/varelser-ue/verktyg/trex_traningslager_alt3471"
if os.path.isdir(_VERK_LOKAL):
    sys.path.insert(1, _VERK_LOKAL)

import alt4759_art_miljo as am
import forlage_koll as fk
import grind_symmetri_alt4855 as gs
import pilot_playground_alt3716 as pp
from miljo_gemensam import (
    berakna_fas_frekvensskala,
    berakna_p0a_styrning,
    interpolera_q_ref,
)

FORVANTAD_REF_SHA256 = "2b9a427779f9304ea24d79eb296c70d1ca914182b7c6ffaf7ef35a36607bc724"
FORVANTAD_XML_SHA256 = "4055525910cb9d143a09954e3fff22c7fa9fb052fc8a044905f33eb90bdb8e03"
SIM_DT = 0.002


def _wrap_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def bygg_obs_spegel_karta(env: pp.DinoPlaygroundEnv) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bygger exakta involutiva spegelkartor (o_perm, o_sign, a_perm, a_sign) för DinoPlaygroundEnv._get_obs()."""
    nu = int(env.action_size)
    a_perm = np.array(env._spegel_act_perm, dtype=np.int32)
    a_sign = np.array(env._spegel_act_sign, dtype=np.float32)
    n_fot = len(env._foot_site_ids)

    o_perm = []
    o_sign = []
    o_perm.extend([0, 1, 2]); o_sign.extend([1.0, -1.0, 1.0])     # grav
    o_perm.extend([3, 4, 5]); o_sign.extend([1.0, -1.0, 1.0])     # linvel
    o_perm.extend([6, 7, 8]); o_sign.extend([-1.0, 1.0, -1.0])    # angvel
    base = 9
    o_perm.extend((base + a_perm).tolist()); o_sign.extend(a_sign.tolist())  # q_rel
    base += nu
    o_perm.extend((base + a_perm).tolist()); o_sign.extend(a_sign.tolist())  # qd
    base += nu
    o_perm.extend((base + a_perm).tolist()); o_sign.extend(a_sign.tolist())  # last_act
    base += nu
    p_fot = [1, 0] if n_fot == 2 else [1, 0, 3, 2]
    o_perm.extend([base + i for i in p_fot]); o_sign.extend([1.0] * n_fot)   # sin(phase)
    base += n_fot
    o_perm.extend([base + i for i in p_fot]); o_sign.extend([1.0] * n_fot)   # cos(phase)
    base += n_fot
    o_perm.extend([base, base + 1, base + 2]); o_sign.extend([1.0, -1.0, -1.0])  # [v_norm, yaw_err, wz]

    o_perm_np = np.array(o_perm, dtype=np.int32)
    o_sign_np = np.array(o_sign, dtype=np.float32)
    assert len(o_perm_np) == int(env.observation_size), f"obs_dim mismatch {len(o_perm_np)} vs {env.observation_size}"
    rng = np.random.default_rng(4890)
    xo = rng.normal(size=(len(o_perm_np),)).astype(np.float32)
    assert float(np.max(np.abs((xo[o_perm_np] * o_sign_np)[o_perm_np] * o_sign_np - xo))) < 1e-6
    xa = rng.normal(size=(nu,)).astype(np.float32)
    assert float(np.max(np.abs((xa[a_perm] * a_sign)[a_perm] * a_sign - xa))) < 1e-6
    return o_perm_np, o_sign_np, a_perm, a_sign


def make_symmetric_ppo_networks(
    observation_size: int,
    action_size: int,
    o_perm: np.ndarray,
    o_sign: np.ndarray,
    a_perm: np.ndarray,
    a_sign: np.ndarray,
    **kwargs,
):
    """Exakt speglingsekvivariant PPO-nätverk pi_sym(o) = 0.5 * [f(o) + S_a f(S_o o)]."""
    base_net = ppo_networks.make_ppo_networks(observation_size, action_size, **kwargs)
    op = jp.array(o_perm, dtype=jp.int32)
    osg = jp.array(o_sign, dtype=jp.float32)
    ap = jp.array(a_perm, dtype=jp.int32)
    asg = jp.array(a_sign, dtype=jp.float32)

    orig_pol_apply = base_net.policy_network.apply
    orig_val_apply = base_net.value_network.apply

    def sym_pol_apply(normalizer_params, policy_params, obs):
        obs_m = obs[..., op] * osg
        out1 = orig_pol_apply(normalizer_params, policy_params, obs)
        out2 = orig_pol_apply(normalizer_params, policy_params, obs_m)
        loc1, scale1 = jp.split(out1, 2, axis=-1)
        loc2, scale2 = jp.split(out2, 2, axis=-1)
        loc_sym = 0.5 * (loc1 + loc2[..., ap] * asg)
        scale_sym = 0.5 * (scale1 + scale2[..., ap])
        return jp.concatenate([loc_sym, scale_sym], axis=-1)

    def sym_val_apply(normalizer_params, value_params, obs):
        obs_m = obs[..., op] * osg
        return 0.5 * (
            orig_val_apply(normalizer_params, value_params, obs)
            + orig_val_apply(normalizer_params, value_params, obs_m)
        )

    pol_net = base_net.policy_network.__class__(init=base_net.policy_network.init, apply=sym_pol_apply)
    val_net = base_net.value_network.__class__(init=base_net.value_network.init, apply=sym_val_apply)
    return base_net.replace(policy_network=pol_net, value_network=val_net)


def kor_utvardering_p0ef(
    env: am.Alt4759ArtEnv,
    infer_fn,
    scenarier: list[tuple[float, float, float, float, float]],
    knuff_tider_dv: list[tuple[int, float]] | None = None,
    p90_grans: float = 0.12,
    max_flyg_pct: float = 2.0,
    z_min_grans_m: float = -0.0085,
    kor_11punktsgrind: bool = False,
    fro_bas: int = 4858,
    omedelbar_start: bool = False,
    fas_skift: float = 0.0,
) -> dict:
    """20,0 s (1 000 steg @ 50 Hz) deterministisk 500 Hz MuJoCo C-utvärdering med Astras P0-A, P0-E och P0-F."""
    m = env.mj_model
    d = mujoco.MjData(m)
    act_namn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(m.nu)]
    idx = {nm: i for i, nm in enumerate(act_namn)}
    q_ref_tab = np.array(env._q_ref_tab, dtype=np.float64)
    dq_ref_tab = np.array(env._dq_ref_tab, dtype=np.float64)
    z_start_tab = np.array(env._z_start_ref_tab, dtype=np.float64)
    q_ref_mean = np.mean(q_ref_tab, axis=0)
    orig_pose = np.array(env._orig_pose, dtype=np.float64)
    default_pose = np.array(env._default_pose, dtype=np.float64)
    grav_ff = np.array(env._q_grav_ff_np, dtype=np.float64)
    act_scale = np.array(env._act_scale, dtype=np.float64)
    lowers = np.array(env._lowers, dtype=np.float64)
    uppers = np.array(env._uppers, dtype=np.float64)
    jnt_lo = np.array([m.jnt_range[int(m.actuator_trnid[i, 0]), 0] for i in range(m.nu)], dtype=np.float64)
    jnt_hi = np.array([m.jnt_range[int(m.actuator_trnid[i, 0]), 1] for i in range(m.nu)], dtype=np.float64)
    frc_hi = np.array(np.abs(m.actuator_forcerange[:, 1]), dtype=np.float64)
    spets_ids = np.array(env._foot_site_ids)
    hal_ids = np.array(env._foot_hal_ids)
    base_phase = np.array(env._base_phase, dtype=np.float64)
    dt = float(env.dt)
    substeps = int(env.n_substeps)
    sim_dt = float(m.opt.timestep)
    ref_v = float(env._ref_v)
    ref_cykel = float(env._ref_cykel_s)
    v_norm = float(env._config.cmd_v_norm)
    kontakt_m = max(0.0035, 0.003 * float(env._hoft_m))
    n_ref = q_ref_tab.shape[0]
    n_steg = 1000
    warmup = 50
    mg = float(np.sum(m.body_mass)) * 9.81
    mg_1pct = 0.01 * mg
    bid_fv = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bak_fot_V")
    bid_fh = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bak_fot_H")
    bid_fram_v = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fram_fot_V")
    if bid_fram_v < 0:
        bid_fram_v = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "vinge_hand_V")
    bid_fram_h = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fram_fot_H")
    if bid_fram_h < 0:
        bid_fram_h = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "vinge_hand_H")
    n_fot = int(len(spets_ids))
    idx_bak_v = 3 if n_fot == 4 else 0
    idx_bak_h = 2 if n_fot == 4 else 1
    i_fr_v = idx.get("act_bak_fot_V_roll", -1)
    i_fr_h = idx.get("act_bak_fot_H_roll", -1)

    fron_res = []
    for fr, (v_mal, wz_mal, krav_yaw, v_lo, v_hi) in enumerate(scenarier):
        rng_np = np.random.default_rng(fro_bas + fr)
        fas_fr = ((fr / float(max(1, len(scenarier)))) + fas_skift) % 1.0
        i0 = int(round(fas_fr * n_ref)) % n_ref
        fas0 = i0 / float(n_ref)
        mujoco.mj_resetData(m, d)
        d.qpos[:] = np.array(env._init_q, dtype=np.float64)
        d.qpos[2] = float(z_start_tab[i0])
        d.qpos[7:] = q_ref_tab[i0] + rng_np.normal(0.0, 0.004, size=m.nu)
        # Alt 6296 (Astra Omg4) + Alt 6362 zfix_v2: håll käkstart >= lo + 0,020 rad när kake_marginal > 0
        _ki0 = int(env._p0a_idx.get("kake", -1))
        if _ki0 >= 0 and float(getattr(env._config, "kake_marginal_rad", 0.0)) > 0.0:
            if bool(getattr(env._config, "zfix_v2", False)):
                d.qpos[7 + _ki0] = max(float(d.qpos[7 + _ki0]), float(jnt_lo[_ki0]) + 0.020)
            elif float(env._p0a_idx.get("kake_stangd_rad", 0.0)) >= -1e-6:
                d.qpos[7 + _ki0] = abs(float(d.qpos[7 + _ki0]))
        d.qvel[:] = 0.0
        v_start = float(v_mal) if omedelbar_start else float(min(v_mal, max(1.3, ref_v)))
        freq_scale0 = float(berakna_fas_frekvensskala(v_start, ref_v, np))
        d.qvel[0] = v_start
        d.qvel[6:] = dq_ref_tab[i0] * freq_scale0
        c0 = np.clip(q_ref_tab[i0] + grav_ff, lowers, uppers)
        if int(env._p0a_idx.get("kake", -1)) >= 0:
            c0[int(env._p0a_idx["kake"])] = float(env._p0a_idx.get("kake_stangd_rad", 0.0))
        d.ctrl[:] = c0
        mujoco.mj_forward(m, d)
        if bool(getattr(env._config, "zfix_v2", False)):
            if not env._ar_fyrbent:
                _z_low_c = min(float(d.site_xpos[spets_ids, 2].min()), float(d.site_xpos[hal_ids, 2].min()))
                _lift_c = max(0.0, 0.002 - _z_low_c)
                if _lift_c > 0.0:
                    d.qpos[2] += _lift_c
                    mujoco.mj_forward(m, d)
            elif getattr(env, "_fot_kapsel_ids", np.array([])).size > 0:
                _fk = np.asarray(env._fot_kapsel_ids, dtype=np.int32)
                _zk = (
                    d.geom_xpos[_fk, 2]
                    - m.geom_size[_fk, 1] * np.abs(d.geom_xmat[_fk, 8])
                    - m.geom_size[_fk, 0]
                )
                _lift_f = 0.002 - float(np.min(_zk))
                if abs(_lift_f) > 1e-6:
                    d.qpos[2] += _lift_f
                    mujoco.mj_forward(m, d)

        phase = np.mod(base_phase + 2.0 * math.pi * fas0 + math.pi, 2.0 * math.pi) - math.pi
        last_act = np.zeros(m.nu, dtype=np.float64)
        prev_fxy = 0.5 * (d.site_xpos[spets_ids, :2] + d.site_xpos[hal_ids, :2])
        prev_spets_xy = d.site_xpos[spets_ids, :2].copy()
        prev_hal_xy = d.site_xpos[hal_ids, :2].copy()
        target_yaw = 0.0
        prev_yaw = 0.0
        tot_yaw_rad = 0.0
        glid_per_fot = [[] for _ in range(n_fot)]
        glid_lagsta_per_fot = [[] for _ in range(n_fot)]
        glid_jac_belastad = [[] for _ in range(4 if (bid_fram_v >= 0 and bid_fram_h >= 0) else 2)]
        jacp_buf = np.zeros((3, m.nv), dtype=np.float64)
        stod_rutor = [0] * n_fot
        flyg_rutor = 0
        z_min = float("inf")
        z_min_sub = float("inf")
        sole_ids = np.concatenate([spets_ids, hal_ids])
        vs, huvs = [], []
        # Per-steg historik efter warmup så ALLA grindmått använder EXAKT samma fönster!
        tel_rader = []
        klipp_hist = []
        imp_v_hist, imp_h_hist = [], []
        imp_fv_hist, imp_fh_hist = [], []
        stodk_v_hist, stodk_h_hist = [], []
        stodk_fv_hist, stodk_fh_hist = [], []
        fz_peak_n = 0.0
        n_kraftlosa = 0
        max_fot_roll_rad = 0.0
        led_overtramp_rutor = 0
        moment_mattnad_delsteg = 0
        tot_delsteg_matt = 0
        steg = 0
        key = jax.random.PRNGKey(fro_bas + fr)
        cf = np.zeros(6, dtype=np.float64)
        knuff_kvar_c = 0
        arm_ids_c = np.asarray(env._arm_act_ids, dtype=np.int32) if getattr(env, "_arm_act_ids", None) is not None else None
        hals_bas_idx_c = int(getattr(env, "_hals_bas_idx", -1))
        kake_idx_c = int(env._p0a_idx.get("kake", -1)) if env._anvand_p0a_styrning else -1
        arm_hist_c = []
        kake_hist_c = []
        _h6712_aktiv_c = bool(getattr(env, "_alt6712_hals_stab", False) and getattr(env, "_alt6712_meta", {}).get("giltig", False))
        _prev_huv_yaw_c = 0.0
        if _h6712_aktiv_c:
            import alt6712_hals_regulator as _h6712_c
            _hm0_c = d.xmat[env._alt6712_meta["huv_id"]].reshape(3, 3)
            _prev_huv_yaw_c = float(math.atan2(float(_hm0_c[1, 0]), float(_hm0_c[0, 0])))

        for s in range(n_steg):
            knuff_nu_c = False
            if knuff_tider_dv:
                for ks, dv_y in knuff_tider_dv:
                    if s == ks:
                        d.qvel[1] += dv_y
                        knuff_nu_c = True
            knuff_kvar_c = 50 if knuff_nu_c else max(0, knuff_kvar_c - 1)
            u_lugn_c = max(0.0, min(1.0, (10.0 - float(knuff_kvar_c)) / 10.0))
            lugn_arm_c = u_lugn_c * u_lugn_c * (3.0 - 2.0 * u_lugn_c)

            mat = d.xmat[env._backen_id].reshape(3, 3)
            grav = mat[2, :]
            linvel = mat.T @ d.qvel[:3]
            angvel = d.qvel[3:6]
            yaw_now = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
            yaw_err = _wrap_pi(yaw_now - target_yaw)
            q_rel = d.qpos[7:] - default_pose
            qd = d.qvel[6:] * 0.2
            phase_obs = np.concatenate([np.sin(phase), np.cos(phase)])
            cmd_obs = np.array([v_mal / max(0.5, v_norm), yaw_err, wz_mal], dtype=np.float32)
            obs = np.clip(
                np.concatenate([grav, linvel * 0.5, angvel * 0.25, q_rel, qd, last_act, phase_obs, cmd_obs]).astype(np.float32),
                -10.0, 10.0,
            )
            act, _ = infer_fn(jp.array(obs), key)
            act_filt = 0.5 * np.clip(np.asarray(act, dtype=np.float64), -1.0, 1.0) + 0.5 * last_act
            last_act = act_filt
            fas_01 = ((float(phase[0]) + math.pi) / (2.0 * math.pi)) % 1.0
            q_base = interpolera_q_ref(fas_01, q_ref_tab, q_ref_mean, orig_pose, abs(v_mal), ref_v, np, ramp=1.0).copy()
            # Alt 6291 (Astra Omg3 §4.3): identisk framskenbens-/framfots-fasförskjutning i MuJoCo C-utvärderingen!
            _fsf_c = float(getattr(env._config, "fram_skank_fas", 0.0))
            if env._ar_fyrbent and abs(_fsf_c) > 1e-6 and env._p0a_idx.get("fram_skank_pitch") is not None:
                _qf_c = interpolera_q_ref((fas_01 + _fsf_c) % 1.0, q_ref_tab, q_ref_mean, orig_pose, abs(v_mal), ref_v, np, ramp=1.0)
                _sv_c, _sh_c = env._p0a_idx["fram_skank_pitch"]
                q_base[_sv_c] = _qf_c[_sv_c]
                q_base[_sh_c] = _qf_c[_sh_c]
            _fff_c = float(getattr(env._config, "fram_fot_fas", 0.0))
            if env._ar_fyrbent and abs(_fff_c) > 1e-6 and env._p0a_idx.get("fram_fot_pitch") is not None:
                _qff_c = interpolera_q_ref((fas_01 + _fff_c) % 1.0, q_ref_tab, q_ref_mean, orig_pose, abs(v_mal), ref_v, np, ramp=1.0)
                _fv_c, _fh_c = env._p0a_idx["fram_fot_pitch"]
                q_base[_fv_c] = _qff_c[_fv_c]
                q_base[_fh_c] = _qff_c[_fh_c]
            _hals_lyft_c = float(getattr(env._config, "hals_lyft_rad", -0.040))
            if hals_bas_idx_c >= 0 and arm_ids_c is not None and abs(v_mal) > 0.10:
                q_base[hals_bas_idx_c] += _hals_lyft_c
            scale_c = act_scale.copy()
            if arm_ids_c is not None:
                scale_c[arm_ids_c] = scale_c[arm_ids_c] + lugn_arm_c * (np.minimum(scale_c[arm_ids_c], 0.050) - scale_c[arm_ids_c])
            if env._anvand_p0a_styrning:
                if getattr(env._config, "trex_d58_motor", False) and (getattr(env._config, "trex_d58_motor_alltid", False) or (abs(v_mal-1.30)<1e-4 and abs(wz_mal)<1e-4)):
                    import trex_motor
                    q_base,scale_c = trex_motor.korrigera(q_base,scale_c,fas_01,d.time,grav,d.qpos,np)
                ctrl_oklippt, _, _, _ = berakna_p0a_styrning(
                    q_base, grav_ff, act_filt, scale_c, lowers, uppers,
                    fas_01, wz_mal, yaw_err, grav, v_mal, env._p0a_idx, np, ar_fyrbent=env._ar_fyrbent,
                    angvel_z=float(d.qvel[5]),
                    yaw_lar_kp=float(getattr(env._config, "yaw_lar_kp", 0.0)),
                    yaw_lar_kd=float(getattr(env._config, "yaw_lar_kd", 0.0)),
                    yaw_lar_cos=float(getattr(env._config, "yaw_lar_cos", 0.0)),
                    kake_marginal_rad=float(getattr(env._config, "kake_marginal_rad", 0.0)),
                )
                if getattr(env, "_ankylo_6296_aktiv", False) and getattr(env, "_ankylo_6296_cfg", None) is not None:
                    import ankylo_alt6296_motor as _m6296
                    ctrl_oklippt = _m6296.korrigera(
                        ctrl_oklippt, fas_01, idx, env._ankylo_6296_cfg["coef"],
                        float(d.time), ramp=float(env._ankylo_6296_cfg["ramp"]), xp=np,
                    )
                if _h6712_aktiv_c:
                    ctrl_oklippt, _prev_huv_yaw_c = _h6712_c.korrigera(
                        ctrl_oklippt,
                        d.xmat[env._alt6712_meta["brost_id"]],
                        d.xmat[env._alt6712_meta["huv_id"]],
                        _prev_huv_yaw_c,
                        target_yaw,
                        wz_mal,
                        0.0,
                        float(env.dt),
                        lowers,
                        uppers,
                        env._alt6712_meta,
                        xp=np,
                    )
            else:
                ctrl_oklippt = q_base + grav_ff + act_filt * scale_c
            ctrl_klippt = np.clip(ctrl_oklippt, lowers, uppers)
            klipp_nu = (np.abs(ctrl_oklippt - ctrl_klippt) > 1e-4).astype(np.int8)
            d.ctrl[:] = ctrl_klippt

            imp_v_steg = 0.0
            imp_h_steg = 0.0
            imp_fv_steg = 0.0
            imp_fh_steg = 0.0
            fz_v_sum = 0.0
            fz_h_sum = 0.0
            fz_fv_sum = 0.0
            fz_fh_sum = 0.0
            for _ in range(substeps):
                mujoco.mj_step(m, d)
                if s >= warmup:
                    z_min_sub = min(z_min_sub, float(d.site_xpos[sole_ids,2].min()))
                fz_v_sub = 0.0
                fz_h_sub = 0.0
                fz_fv_sub = 0.0
                fz_fh_sub = 0.0
                for ci in range(d.ncon):
                    con = d.contact[ci]
                    b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
                    # Astra Omg2 Section 4: kräv uttryckligen att motparten är marken (body 0)!
                    ar_mark_par = (b1 == 0 and b2 in (bid_fv, bid_fh, bid_fram_v, bid_fram_h)) or (b2 == 0 and b1 in (bid_fv, bid_fh, bid_fram_v, bid_fram_h))
                    if ar_mark_par:
                        mujoco.mj_contactForce(m, d, ci, cf)
                        # P0-E + Alt 6218 + Astra 2.1: transformera kontaktkraft till världens Z per fot (2 eller 4 fötter)
                        f_world = con.frame.reshape(3, 3).T @ cf[:3]
                        b_fot = b2 if b1 == 0 else b1
                        fz_val = max(0.0, float(f_world[2] if b1 == 0 else -f_world[2]))
                        if b_fot == bid_fv: fz_v_sub += fz_val
                        elif b_fot == bid_fh: fz_h_sub += fz_val
                        elif bid_fram_v >= 0 and b_fot == bid_fram_v: fz_fv_sub += fz_val
                        elif bid_fram_h >= 0 and b_fot == bid_fram_h: fz_fh_sub += fz_val
                        if s >= warmup and fz_val > mg_1pct:
                            mujoco.mj_jac(m, d, jacp_buf, None, con.pos, b_fot)
                            v_con = jacp_buf @ d.qvel
                            v_tan = float(math.hypot(v_con[0], v_con[1]))
                            if b_fot == bid_fv: glid_jac_belastad[0].append(v_tan)
                            elif b_fot == bid_fh: glid_jac_belastad[1].append(v_tan)
                            elif bid_fram_v >= 0 and b_fot == bid_fram_v and len(glid_jac_belastad) >= 4: glid_jac_belastad[2].append(v_tan)
                            elif bid_fram_h >= 0 and b_fot == bid_fram_h and len(glid_jac_belastad) >= 4: glid_jac_belastad[3].append(v_tan)
                imp_v_steg += fz_v_sub * sim_dt
                imp_h_steg += fz_h_sub * sim_dt
                imp_fv_steg += fz_fv_sub * sim_dt
                imp_fh_steg += fz_fh_sub * sim_dt
                fz_v_sum += fz_v_sub
                fz_h_sum += fz_h_sub
                fz_fv_sum += fz_fv_sub
                fz_fh_sum += fz_fh_sub
                if s >= warmup:
                    tot_delsteg_matt += 1
                    fz_tot = fz_v_sub + fz_h_sub + fz_fv_sub + fz_fh_sub
                    if fz_tot > fz_peak_n:
                        fz_peak_n = fz_tot
                    if fz_tot < mg_1pct:
                        n_kraftlosa += 1
                    if np.any(np.abs(d.actuator_force) >= 0.99 * frc_hi):
                        moment_mattnad_delsteg += 1
            steg += 1

            mat2 = d.xmat[env._backen_id].reshape(3, 3)
            lv = mat2.T @ d.qvel[:3]
            yaw2 = math.atan2(float(mat2[1, 0]), float(mat2[0, 0]))
            tot_yaw_rad += _wrap_pi(yaw2 - prev_yaw)
            prev_yaw = yaw2
            target_yaw = _wrap_pi(target_yaw + wz_mal * dt)

            huv_z = float(d.site_xpos[env._huvud_id, 2])
            z_spets = d.site_xpos[spets_ids, 2]
            z_hal = d.site_xpos[hal_ids, 2]
            fz = np.minimum(z_spets, z_hal)
            spets_xy = d.site_xpos[spets_ids, :2]
            hal_xy = d.site_xpos[hal_ids, :2]
            fxy = 0.5 * (spets_xy + hal_xy)
            fv = np.linalg.norm(fxy - prev_fxy, axis=-1) / dt
            v_spets = np.linalg.norm(spets_xy - prev_spets_xy, axis=-1) / dt
            v_hal = np.linalg.norm(hal_xy - prev_hal_xy, axis=-1) / dt
            fv_lagsta = np.where(z_spets <= z_hal, v_spets, v_hal)
            prev_fxy = fxy.copy()
            prev_spets_xy = spets_xy.copy()
            prev_hal_xy = hal_xy.copy()
            if s >= warmup:
                vs.append(float(lv[0]))
                huvs.append(100.0 * huv_z / max(0.02, env._huvud_z_ref))
                if arm_ids_c is not None:
                    arm_hist_c.append(np.degrees(d.qpos[7 + arm_ids_c]))
                if kake_idx_c >= 0:
                    kake_hist_c.append(math.degrees(float(d.qpos[7 + kake_idx_c])))
                z_min = min(z_min, float(fz.min()))
                cs = [float(fz[i]) <= kontakt_m for i in range(n_fot)]
                if not any(cs):
                    flyg_rutor += 1
                for fi, ci in enumerate(cs):
                    if ci:
                        stod_rutor[fi] += 1
                        glid_per_fot[fi].append(float(fv[fi]))
                        glid_lagsta_per_fot[fi].append(float(fv_lagsta[fi]))
                fz_v_mean = fz_v_sum / substeps
                fz_h_mean = fz_h_sum / substeps
                fz_fv_mean = fz_fv_sum / substeps
                fz_fh_mean = fz_fh_sum / substeps
                klipp_hist.append(klipp_nu)
                imp_v_hist.append(imp_v_steg)
                imp_h_hist.append(imp_h_steg)
                imp_fv_hist.append(imp_fv_steg)
                imp_fh_hist.append(imp_fh_steg)
                stodk_v_hist.append(1 if fz_v_mean > mg_1pct else 0)
                stodk_h_hist.append(1 if fz_h_mean > mg_1pct else 0)
                stodk_fv_hist.append(1 if fz_fv_mean > mg_1pct else 0)
                stodk_fh_hist.append(1 if fz_fh_mean > mg_1pct else 0)

                q_j = d.qpos[7:]
                if i_fr_v >= 0 and i_fr_h >= 0:
                    max_fot_roll_rad = max(max_fot_roll_rad, abs(float(q_j[i_fr_v])), abs(float(q_j[i_fr_h])))
                if np.any((q_j < jnt_lo - 1e-4) | (q_j > jnt_hi + 1e-4)):
                    led_overtramp_rutor += 1

                if kor_11punktsgrind:
                    fmid = 0.5 * (d.site_xpos[spets_ids] + d.site_xpos[hal_ids])
                    fv_lok = mat2.T @ (fmid[idx_bak_v] - d.xpos[env._backen_id])
                    fh_lok = mat2.T @ (fmid[idx_bak_h] - d.xpos[env._backen_id])
                    tel_rader.append({
                        "yaw_deg": math.degrees(_wrap_pi(yaw2 - target_yaw)),
                        "roll_deg": math.degrees(math.atan2(float(mat2[2, 1]), float(mat2[2, 2]))),
                        "vy": float(lv[1]),
                        "fot_V_lok": fv_lok.tolist(),
                        "fot_H_lok": fh_lok.tolist(),
                        "fot_V_x_varld": float(fmid[idx_bak_v, 0]),
                        "fot_H_x_varld": float(fmid[idx_bak_h, 0]),
                        "stod_V": bool(fz_v_mean > mg_1pct),
                        "stod_H": bool(fz_h_mean > mg_1pct),
                        "V_lar_pry": [math.degrees(d.qpos[7 + idx[f"act_bak_lar_V_{k}"]]) for k in ("pitch", "roll", "yaw")],
                        "H_lar_pry": [math.degrees(d.qpos[7 + idx[f"act_bak_lar_H_{k}"]]) for k in ("pitch", "roll", "yaw")],
                        "V_skank_fot": [math.degrees(d.qpos[7 + idx[k]]) for k in ("act_bak_skank_V_pitch", "act_bak_fot_V_pitch", "act_bak_fot_V_roll")],
                        "H_skank_fot": [math.degrees(d.qpos[7 + idx[k]]) for k in ("act_bak_skank_H_pitch", "act_bak_fot_H_pitch", "act_bak_fot_H_roll")],
                    })

            freq_scale = float(berakna_fas_frekvensskala(v_mal, ref_v, np))
            freq = freq_scale / max(0.3, ref_cykel)
            phase = np.mod(phase + 2.0 * math.pi * dt * freq + math.pi, 2.0 * math.pi) - math.pi
            if (
                d.xpos[env._backen_id, 2] < 0.60 * env._hoft_z_ref
                or mat2[2, 2] < 0.65
                or huv_z < 0.35 * env._huvud_z_ref
                or np.isnan(d.qpos).any()
            ):
                break

        n_matt = max(1, steg - warmup)
        p90s = [round(float(np.percentile(g, 90)), 4) if g else 99.0 for g in glid_per_fot]
        p90s_lagsta = [round(float(np.percentile(g, 90)), 4) if g else 99.0 for g in glid_lagsta_per_fot]
        stods = [round(float(sr / n_matt), 4) for sr in stod_rutor]
        flyg_pct = round(100.0 * flyg_rutor / n_matt, 2)
        v_snitt = float(np.mean(vs)) if vs else 0.0
        tot_yaw_grad = round(math.degrees(tot_yaw_rad), 1)
        yaw_ok = (tot_yaw_grad >= krav_yaw) if krav_yaw > 0 else ((tot_yaw_grad <= krav_yaw) if krav_yaw < 0 else True)

        tot_imp_alla = float(sum(imp_v_hist) + sum(imp_h_hist) + sum(imp_fv_hist) + sum(imp_fh_hist))
        fram_imp_sum = float(sum(imp_fv_hist) + sum(imp_fh_hist))
        p90_jac = [round(float(np.percentile(g, 90)), 4) if g else 99.0 for g in glid_jac_belastad]
        extra_diag = {
            "fz_peak_bw": round(fz_peak_n / max(1.0, mg), 2),
            "n_kraftlosa_delsteg": int(n_kraftlosa),
            "max_fot_roll_grad": round(math.degrees(max_fot_roll_rad), 2),
            "led_overtramp_pct": round(100.0 * led_overtramp_rutor / n_matt, 2),
            "moment_mattnad_pct": round(100.0 * moment_mattnad_delsteg / max(1, tot_delsteg_matt), 3),
            "stod_kraft_bak_vh": [round(float(sum(stodk_v_hist)) / n_matt, 4), round(float(sum(stodk_h_hist)) / n_matt, 4)],
            "stod_kraft_fram_vh": ([round(float(sum(stodk_fv_hist)) / n_matt, 4), round(float(sum(stodk_fh_hist)) / n_matt, 4)] if (bid_fram_v >= 0 and bid_fram_h >= 0) else []),
            "fram_last_andel": (round(fram_imp_sum / max(1e-6, tot_imp_alla), 4) if (bid_fram_v >= 0 and bid_fram_h >= 0) else 0.0),
            "p90_kontakt_jac_m_s": p90_jac,
        }

        grind11 = None
        if kor_11punktsgrind:
            # P0-F: Exakt samma tidsfönster (hela antal cykler) för SAMTLIGA mått (tel, stöd, impuls, klippning)!
            cykel_exakt = ref_cykel / dt
            n_cyk = int(math.floor(len(tel_rader) / cykel_exakt))
            n_win = int(round(n_cyk * cykel_exakt)) if n_cyk >= 1 else len(tel_rader)
            n_win = max(1, min(len(tel_rader), n_win))
            klipp_arr = np.asarray(klipp_hist[:n_win], dtype=np.int64)
            klipp_max = float(np.max(np.sum(klipp_arr, axis=0))) / n_win if klipp_arr.size else 1.0
            grind11 = gs.granska_rak_gang(
                tel_rader[:n_win],
                klipp_andel_max=klipp_max,
                stod_v=float(sum(stodk_v_hist[:n_win])) / n_win,
                stod_h=float(sum(stodk_h_hist[:n_win])) / n_win,
                impuls_v=float(sum(imp_v_hist[:n_win])),
                impuls_h=float(sum(imp_h_hist[:n_win])),
                fall_eller_nan=(0 if steg == n_steg else 1),
                warmup=0,
                strikt=True,
                extra_diag=extra_diag,
            )

        if knuff_tider_dv:
            ok = bool(steg == n_steg and v_snitt >= v_lo and abs(tot_yaw_grad) <= 35.0)
        else:
            ok = bool(
                steg == n_steg
                and (v_lo <= v_snitt <= v_hi)
                and yaw_ok
                and flyg_pct <= max_flyg_pct
                and max(p90s) <= p90_grans
                and min(stods) >= 0.40
                and z_min >= z_min_grans_m
                and (grind11["godkand"] if grind11 is not None else True)
            )
        arm_max_spann_grad = round(float(np.max(np.ptp(np.asarray(arm_hist_c), axis=0))), 2) if arm_hist_c else 0.0
        kake_max_grad = round(float(max(kake_hist_c)), 2) if kake_hist_c else 0.0
        kake_med_grad = round(float(np.mean(kake_hist_c)), 2) if kake_hist_c else 0.0
        fron_res.append({
            "fro": fr,
            "v_mal": v_mal,
            "wz_mal": wz_mal,
            "steg": steg,
            "v_snitt": round(v_snitt, 3),
            "tot_yaw_grad": tot_yaw_grad,
            "p90_m_s": p90s,
            "p90_lagsta_m_s": p90s_lagsta,
            "stod_andel": stods,
            "flyg_pct": flyg_pct,
            "z_min_cm": round(100.0 * z_min, 2),
            "z_min_sub_mm": round(1000.0 * z_min_sub, 5) if np.isfinite(z_min_sub) else None,
            "huv_pct": round(float(np.mean(huvs)) if huvs else 0.0, 1),
            "arm_max_spann_grad": arm_max_spann_grad,
            "kake_med_grad": kake_med_grad,
            "kake_max_grad": kake_max_grad,
            "diag_p0e": extra_diag,
            "grind11": grind11,
            "ok": ok,
        })

    return {
        "n_fron": len(scenarier),
        "klara_20s": sum(1 for r in fron_res if r["steg"] == n_steg),
        "klara_allt": sum(1 for r in fron_res if r["ok"]),
        "klara_grind11": sum(1 for r in fron_res if (r["grind11"] and r["grind11"]["godkand"])),
        "max_fot_roll_grad": max((r["diag_p0e"]["max_fot_roll_grad"] for r in fron_res), default=99.0),
        "max_fz_peak_bw": max((r["diag_p0e"]["fz_peak_bw"] for r in fron_res), default=99.0),
        "fron": fron_res,
    }


def utvardera_fullt(env, make_inf, params, extra_skift: bool = False) -> dict:
    inf = jax.jit(make_inf(params, deterministic=True))
    r_rak = kor_utvardering_p0ef(
        env, inf, [(1.30, 0.0, 0.0, 1.15, 1.45)] * 10,
        p90_grans=0.12, max_flyg_pct=0.5, z_min_grans_m=-0.0081,
        kor_11punktsgrind=True, fro_bas=4858,
    )
    r_svang = kor_utvardering_p0ef(
        env, inf,
        [(1.30, +0.25, +180.0, 1.00, 1.60)] * 3 + [(1.30, -0.25, -180.0, 1.00, 1.60)] * 3,
        p90_grans=0.15, max_flyg_pct=1.0, z_min_grans_m=-0.0095, fro_bas=4870,
    )
    r_jakt = kor_utvardering_p0ef(
        env, inf, [(2.40, 0.0, 0.0, 2.05, 2.85)] * 5,
        p90_grans=0.18, max_flyg_pct=2.0, z_min_grans_m=-0.0105, fro_bas=4880,
        omedelbar_start=False,
    )
    r_jakt_omed = kor_utvardering_p0ef(
        env, inf, [(2.40, 0.0, 0.0, 2.05, 2.85)] * 5,
        p90_grans=0.18, max_flyg_pct=2.0, z_min_grans_m=-0.0105, fro_bas=4980,
        omedelbar_start=True,
    )
    r_knuff = kor_utvardering_p0ef(
        env, inf, [(1.30, 0.0, 0.0, 1.00, 1.80)] * 5,
        knuff_tider_dv=[(200, +1.0), (500, -1.0), (800, +1.0)],
        fro_bas=4890,
    )
    # P0-F: strikt 10/10, 6/6, 5/5, 5/5!
    gron = bool(
        r_rak["klara_allt"] == 10
        and r_rak["klara_grind11"] == 10
        and r_svang["klara_allt"] == 6
        and r_jakt["klara_allt"] == 5
        and r_knuff["klara_allt"] == 5
    )
    res = {
        "gron_alla_4": gron,
        "rak_gang_b2_med_grind11": r_rak,
        "svang_vanster_hoger": r_svang,
        "snabb_jakt": r_jakt,
        "snabb_jakt_omedelbar": r_jakt_omed,
        "knuffparering": r_knuff,
    }
    if extra_skift:
        r_rak_ny = kor_utvardering_p0ef(
            env, inf, [(1.30, 0.0, 0.0, 1.15, 1.45)] * 10,
            p90_grans=0.12, max_flyg_pct=0.5, z_min_grans_m=-0.0081,
            kor_11punktsgrind=True, fro_bas=5900, fas_skift=0.05,
        )
        res["rak_gang_nya_fron_skift"] = r_rak_ny
    return res


def _poang_tuple(u: dict) -> tuple:
    r = u["rak_gang_b2_med_grind11"]
    s = u["svang_vanster_hoger"]
    j = u["snabb_jakt"]
    jo = u["snabb_jakt_omedelbar"]
    k = u["knuffparering"]
    rn = u.get("rak_gang_nya_fron_skift", r)
    max_fr = max(r["max_fot_roll_grad"], s["max_fot_roll_grad"], j["max_fot_roll_grad"])
    max_bw = max(r["max_fz_peak_bw"], s["max_fz_peak_bw"], j["max_fz_peak_bw"])
    return (
        int(u["gron_alla_4"]),
        int(r["klara_allt"]),
        int(rn["klara_allt"]),
        int(s["klara_allt"]),
        int(j["klara_allt"]),
        int(k["klara_allt"]),
        int(jo["klara_allt"]),
        round(-max_fr, 2),
        round(-max_bw, 2),
    )


def main():
    torrprov = "--torrprov" in sys.argv
    utv_ckpt0 = "--utv-ckpt0" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    timesteps = int(args[0]) if len(args) > 0 else 16_000_000
    num_envs = int(args[1]) if len(args) > 1 else 1024
    lr = 5.0e-5
    ent = 0.0015
    for a in sys.argv[1:]:
        if a.startswith("--lr="):
            lr = float(a.split("=", 1)[1])
        elif a.startswith("--ent="):
            ent = float(a.split("=", 1)[1])

    xml_path = os.path.join(DIR, "Tyrannosaurus_alt4855_p0.xml")
    map_path = os.path.join(DIR, "Tyrannosaurus_mappning.json")
    ref_ga = os.path.join(DIR, "Tyrannosaurus_ref_ga_balanserad_alt4855.npz")
    ckpt0_path = os.path.join(DIR, "trex_alt4858_p0_best_params.pkl")

    sha_ref = hashlib.sha256(open(ref_ga, "rb").read()).hexdigest()
    sha_xml = hashlib.sha256(open(xml_path, "rb").read()).hexdigest()
    print("=== Alt 4890 / Alt 4902 (Rorelser): T. rex P0 Omg 2 WARMSTART (Astras P0-A..F) ===", flush=True)
    print(f"JAX devices: {jax.devices()} | xml_sha256={sha_xml[:16]}... | ref_sha256={sha_ref[:16]}...", flush=True)
    assert sha_ref == FORVANTAD_REF_SHA256, f"Fel ref sha256: {sha_ref}"
    assert sha_xml == FORVANTAD_XML_SHA256, f"Fel xml sha256: {sha_xml}"
    assert os.path.isfile(ckpt0_path), f"Saknar warmstart Checkpoint 0: {ckpt0_path}"

    fk_res = fk.krava_gron_forlaga("Tyrannosaurus", map_path, xml_path, ref_ga)
    print(f"[SPÄRR 1 GRÖN] forlage_koll 8/8 | p90_max={fk_res['fotglid_p90_max_m_s']:.5f} m/s", flush=True)

    map_doc = json.load(open(map_path, encoding="utf-8"))
    map_doc["xml"] = xml_path
    cfg_train = am.make_alt4759_art_config(
        ar_fyrbent=False, v_min=0.80, v_max=2.50, sim_dt=SIM_DT,
        wz_max=0.35, cmd_v_norm=1.60, aktivera_knuff=True, knuff_min=0.50, knuff_max=1.00,
    )
    cfg_eval = am.make_alt4759_art_config(
        ar_fyrbent=False, v_min=0.80, v_max=2.50, sim_dt=SIM_DT,
        wz_max=0.35, cmd_v_norm=1.60, aktivera_knuff=False,
    )
    env = am.Alt4759ArtEnv(map_doc, cfg_train, ref_ga_path=ref_ga, anvand_ref_residual=True)
    eval_env = am.Alt4759ArtEnv(map_doc, cfg_eval, ref_ga_path=ref_ga, anvand_ref_residual=True)
    o_perm, o_sign, a_perm, a_sign = bygg_obs_spegel_karta(env)

    # SPÄRR 2: K1 CPU-nollprov
    ok_k1 = pp.k1_cpu_nollprov(env, "Tyrannosaurus_P0_Omg2_500Hz", 1.30)
    assert ok_k1, "STOPP: K1 CPU-nollprov RÖD!"

    # SPÄRR 3: MJX 8x5 0 NaN + exakt spegelsymmetri
    k_b = jax.random.split(jax.random.PRNGKey(4890), 8)
    sb = jax.jit(jax.vmap(env.reset))(k_b)
    step_b = jax.jit(jax.vmap(env.step))
    z_a = jp.zeros((8, env.action_size), dtype=jp.float32)
    for _ in range(5):
        sb = step_b(sb, z_a)
        assert bool(jp.all(jp.isfinite(sb.data.qpos))) and bool(jp.all(jp.isfinite(sb.reward))) and bool(jp.all(jp.isfinite(sb.obs)))

    make_networks = functools.partial(
        make_symmetric_ppo_networks,
        o_perm=o_perm, o_sign=o_sign, a_perm=a_perm, a_sign=a_sign,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )
    from brax.training.acme import running_statistics
    test_net = make_networks(env.observation_size, env.action_size, preprocess_observations_fn=running_statistics.normalize)
    make_inf_local = ppo_networks.make_inference_fn(test_net)
    ckpt0_params = pickle.load(open(ckpt0_path, "rb"))

    obs_t = jax.random.normal(jax.random.PRNGKey(1), (4, env.observation_size))
    obs_tm = obs_t[:, o_perm] * o_sign
    loc_t = jp.split(test_net.policy_network.apply(ckpt0_params[0], ckpt0_params[1], obs_t), 2, axis=-1)[0]
    loc_tm = jp.split(test_net.policy_network.apply(ckpt0_params[0], ckpt0_params[1], obs_tm), 2, axis=-1)[0]
    sym_err = float(jp.max(jp.abs(loc_tm - loc_t[:, a_perm] * a_sign)))
    assert sym_err < 1e-5, f"STOPP: Warmstart-policyn ej speglingsekvivariant! err={sym_err}"
    print(f"[SPÄRR 3 MJX + WARMSTART SPEGELSYMMETRI GRÖN] obs={env.observation_size} act={env.action_size} sym_err={sym_err:.2e} rew5={float(jp.mean(sb.reward)):+.4f}", flush=True)

    if torrprov:
        r0 = kor_utvardering_p0ef(
            env, lambda o, k: (jp.zeros(env.action_size), None),
            [(1.30, 0.0, 0.0, 1.15, 1.45)], kor_11punktsgrind=True, fro_bas=4858,
        )
        print(f"[SPÄRR 4 FÖRE-TRÄNING RÖDPROV] ok={r0['fron'][0]['ok']} steg={r0['fron'][0]['steg']}", flush=True)
        assert not r0["fron"][0]["ok"], "STOPP: Grinden måste kunna bli RÖD för nollpolicy!"
        print("ALT4890_TREX_P0_OMG2_TORRPROV_GRON_OK", flush=True)
        if not utv_ckpt0:
            return

    if utv_ckpt0:
        t_c0 = time.time()
        u0 = utvardera_fullt(eval_env, make_inf_local, ckpt0_params, extra_skift=True)
        r = u0["rak_gang_b2_med_grind11"]
        rn = u0["rak_gang_nya_fron_skift"]
        s = u0["svang_vanster_hoger"]
        j = u0["snabb_jakt"]
        jo = u0["snabb_jakt_omedelbar"]
        k = u0["knuffparering"]
        print(
            f"[CHECKPOINT 0 CPU-VERIFIERING på {time.time()-t_c0:.1f}s] "
            f"rak={r['klara_allt']}/10 (g11={r['klara_grind11']}/10) | nya_fron={rn['klara_allt']}/10 (g11={rn['klara_grind11']}/10) | "
            f"svang={s['klara_allt']}/6 | jakt={j['klara_allt']}/5 | jakt_omed={jo['klara_allt']}/5 | "
            f"knuff={k['klara_allt']}/5 | max_fot_roll={max(r['max_fot_roll_grad'], s['max_fot_roll_grad'], j['max_fot_roll_grad']):.2f}° | "
            f"GRÖN={u0['gron_alla_4']}",
            flush=True,
        )
        json.dump(u0, open(os.path.join(DIR, "alt4890_ckpt0_eval.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        return

    # Spara Checkpoint 0 separat som alltid-säker referens
    out_ckpt0 = os.path.join(DIR, "trex_alt4890_ckpt0_params.pkl")
    shutil.copy2(ckpt0_path, out_ckpt0)
    out_best = os.path.join(DIR, "trex_alt4890_p0_best_params.pkl")
    out_last = os.path.join(DIR, "trex_alt4890_p0_last_params.pkl")
    meta_path = os.path.join(DIR, "trex_alt4890_p0_colab_meta.json")
    snap_dir = os.path.join(DIR, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)

    t0 = time.time()
    best_rew = [-1e9]
    best_step = [0]
    hist = []
    snap_paths = [("ckpt0", out_ckpt0)]
    eval_cnt = [0]

    def progress(num_steps, metrics):
        rew = float(metrics.get("eval/episode_reward", 0.0))
        elen = float(metrics.get("eval/avg_episode_length", 0.0))
        hist.append({"step": int(num_steps), "tid_s": round(time.time() - t0, 1), "eval_reward": round(rew, 3), "avg_ep_len": round(elen, 1)})
        print(f"  [alt4890-trex-omg2] step={num_steps:>10,d} ({time.time()-t0:5.0f}s) eval_rew={rew:+8.2f} ep_len={elen:6.1f}", flush=True)

    def save_ckpt(current_step, make_policy, params):
        eval_cnt[0] += 1
        tmp = out_last + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(params, f)
        os.replace(tmp, out_last)
        cur_rew = hist[-1]["eval_reward"] if hist else -1e9
        if cur_rew >= best_rew[0] or not os.path.isfile(out_best):
            best_rew[0] = cur_rew
            best_step[0] = int(current_step)
            tmp_b = out_best + ".tmp"
            with open(tmp_b, "wb") as f:
                pickle.dump(params, f)
            os.replace(tmp_b, out_best)
        # Spara jämnt fördelade del-checkpoints för slutligt grindurval (Astras P0-F!)
        if eval_cnt[0] in (4, 8, 12, 16):
            sp = os.path.join(snap_dir, f"snap_{eval_cnt[0]:02d}_step_{int(current_step)}.pkl")
            with open(sp, "wb") as f:
                pickle.dump(params, f)
            snap_paths.append((f"snap_{eval_cnt[0]:02d}", sp))
        json.dump(
            {
                "alt": "Alt 4890 / Alt 4902 (T. rex P0 Omg 2 warmstart + Astras P0-A..F)",
                "art": "Tyrannosaurus",
                "obs_dim": int(env.observation_size),
                "action_dim": int(env.action_size),
                "sim_dt": SIM_DT,
                "episode_length": 1000,
                "discounting": 0.995,
                "learning_rate": lr,
                "entropy_cost": ent,
                "full_reset": True,
                "restore_value_fn": False,
                "timesteps": int(current_step),
                "target_timesteps": timesteps,
                "best_step": best_step[0],
                "best_eval_reward": best_rew[0],
                "tid_s": round(time.time() - t0, 1),
                "hist": hist,
            },
            open(meta_path, "w", encoding="utf-8"),
            indent=2,
            ensure_ascii=False,
        )

    # P0-D: explicit full_reset=True i Brax-wrapper + restore_params (behåll aktör + normalizer, ny kritiker + ny Adam)!
    wrap_fn = functools.partial(pg_wrapper.wrap_for_brax_training, full_reset=True)
    make_inf, params, _ = brax_ppo.train(
        environment=env,
        eval_env=eval_env,
        wrap_env_fn=wrap_fn,
        num_timesteps=timesteps,
        num_evals=17,
        reward_scaling=1.0,
        episode_length=1000,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=20,
        num_minibatches=32,
        num_updates_per_batch=4,
        discounting=0.995,
        learning_rate=lr,
        entropy_cost=ent,
        num_envs=num_envs,
        batch_size=256,
        network_factory=make_networks,
        restore_params=ckpt0_params,
        restore_value_fn=False,
        progress_fn=progress,
        policy_params_fn=save_ckpt,
        seed=4890,
    )
    save_ckpt(timesteps, make_inf, params)
    print(f"  [alt4890-trex-omg2] TRÄNING KLAR på {time.time()-t0:.1f} s | best_rew={best_rew[0]:+.2f}", flush=True)

    # P0-F: Utvärdera ckpt0, del-snapshots, best_rew och last mot strikta 10/10, 6/6, 5/5, 5/5 + nya frön och välj bästa!
    kandidater = list(snap_paths) + [("best_rew", out_best), ("last", out_last)]
    utfall = {}
    basta_etikett = None
    basta_poang = None
    basta_path = None
    for etikett, pkl_p in kandidater:
        if not os.path.isfile(pkl_p):
            continue
        p_k = pickle.load(open(pkl_p, "rb"))
        u = utvardera_fullt(eval_env, make_inf, p_k, extra_skift=True)
        po = _poang_tuple(u)
        utfall[etikett] = u
        r = u["rak_gang_b2_med_grind11"]
        rn = u["rak_gang_nya_fron_skift"]
        s = u["svang_vanster_hoger"]
        j = u["snabb_jakt"]
        jo = u["snabb_jakt_omedelbar"]
        k = u["knuffparering"]
        print(
            f"  [UTV {etikett:8s}] rak={r['klara_allt']}/10 nya={rn['klara_allt']}/10 svang={s['klara_allt']}/6 "
            f"jakt={j['klara_allt']}/5 omed={jo['klara_allt']}/5 knuff={k['klara_allt']}/5 "
            f"fot_roll={max(r['max_fot_roll_grad'], s['max_fot_roll_grad'], j['max_fot_roll_grad']):.2f}° "
            f"GRÖN={u['gron_alla_4']} poang={po}",
            flush=True,
        )
        if basta_poang is None or po > basta_poang:
            basta_poang = po
            basta_etikett = etikett
            basta_path = pkl_p

    out_vald = os.path.join(DIR, "trex_alt4890_p0_vald_grind_params.pkl")
    if basta_path:
        shutil.copy2(basta_path, out_vald)
    utfall["_vald_basta_grind"] = {"etikett": basta_etikett, "poang": list(basta_poang or ())}
    print(f"=== VALD BÄSTA GRIND-CHECKPOINT: {basta_etikett} -> {out_vald} | poang={basta_poang} ===", flush=True)
    json.dump(utfall, open(os.path.join(DIR, "alt4890_trex_p0_eval.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
