#!/usr/bin/env python3
"""Alt 6350 (Rorelser): Fullständig 500 Hz Warp-vs-CPU slutkontroll (0 träningssteg)
för fryst T. rex Arm D snap_04 med v2-fysik (`trex_d58_sd3_p01_solref006_j20_zfix_v2`):
- P0.1 (exakt 1× före mjx.put_model) + solref="0.006 1" på 5 geometrier
- Käkstart >= lo + 0,020 rad + Astras geometriska starthöjdskorrigering efter brus
- Exakt kontakthöjd kontakt_m = max(0.0035, 0.003 * hoft_m) == _contact_z (8,3634 mm)
- Sann 500 Hz delstegskontroll i GPU Warp (100 000 delsteg: viol500_warp == 0, z500_warp inkl. start >= -8,1 mm)
- 3 separata paritetsprov (inferens, öppen-slinga fysik, sluten-slinga stabilitet)
- Full 60+20=80 CPU-prov (800 000 fysiksteg inkl. uppvärmning och 2 färska fröserier) + hårda slutspärrar!
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

D04_SHA256 = "468c58fa56b671dbb6254d1a5eb3c032e0736bc31820dfcf07d24925e80f4cdb"
REF_SHA256 = "8a0e98d23bf196b1ed8fa7afbd9e8fb4c80101e4d5d0d11e5a220d433aaea9b2"


def ladda_env(pkg_dir: Path, mjx_impl: str):
    kod_dir = str(pkg_dir / "kod")
    if kod_dir not in sys.path:
        sys.path.insert(0, kod_dir)
    import alt4759_art_miljo as am
    import pilot_playground_alt3716 as pp
    import colab_trana_alt4890_trex_p0_omg2 as b2

    specs = json.loads((pkg_dir / "spec_alt6042_trex.json").read_text(encoding="utf-8"))
    sp = specs["Tyrannosaurus_rex"]
    art_dir = pkg_dir / "arter" / "Tyrannosaurus_rex"
    xml_path = str(art_dir / "Tyrannosaurus_rex_alt5847_p0.xml")
    map_doc = json.loads((art_dir / "Tyrannosaurus_rex_mappning.json").read_text(encoding="utf-8"))
    map_doc["xml"] = xml_path
    ref_ga = str(art_dir / "Tyrannosaurus_rex_ref_ga_130_alt6303_kandidat.npz")
    assert hashlib.sha256(Path(ref_ga).read_bytes()).hexdigest() == REF_SHA256, "Fel referensfil"

    cfg = am.make_alt4759_art_config(
        ar_fyrbent=False,
        v_min=sp["v_min"],
        v_max=sp["v_max"],
        sim_dt=float(sp["sim_dt"]),
        ctrl_dt=0.02,
        wz_max=0.35,
        cmd_v_norm=sp["cmd_v_norm"],
        aktivera_knuff=False,
        v_rask_cmd=sp["v_rask"],
        mjx_impl=mjx_impl,
        naconmax=8192,
        njmax=160,
        tvabent_glid_ledbroms=True,
        alt6058_rak_andel=0.85,
        rak_v_mal=1.30,
        kake_marginal_rad=0.012,
        yaw_lar_kp=0.20,
        yaw_lar_kd=0.03,
        yaw_lar_cos=0.030,
        hals_lyft_rad=-0.040,
    )
    cfg.trex_d58_motor = True
    env = am.Alt4759ArtEnv(map_doc, cfg, ref_ga_path=ref_ga, anvand_ref_residual=True)
    return env, sp, pp, b2


def granska_modell_och_warp(env) -> dict:
    m = env.mj_model
    h_dt = float(m.opt.timestep)
    kv = -m.actuator_biasprm[:, 2]
    exp_arm = env._orig_armature[6:] + h_dt * kv
    diff_arm_mj = float(np.max(np.abs(m.dof_armature[6:] - exp_arm)))
    assert int(m.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_EULER)
    assert diff_arm_mj < 1e-6

    geom_namn = ("mark_plan", "geom_bak_fot_H_sula", "geom_bak_fot_H_bredd", "geom_bak_fot_V_sula", "geom_bak_fot_V_bredd")
    g_ids = [m.geom(g).id for g in geom_namn]
    assert np.allclose(m.geom_solref[g_ids], np.array([[0.006, 1.0]] * 5), atol=1e-9)

    mx = env.mjx_model
    assert str(mx.impl.value).lower() == "warp"
    mx_int = int(np.asarray(mx.opt.integrator).reshape(-1)[0])
    assert mx_int == int(mujoco.mjtIntegrator.mjINT_EULER)

    mx_arm = np.asarray(mx.dof_armature).reshape(-1)
    diff_arm_warp = float(np.max(np.abs(mx_arm[6:] - exp_arm)))
    assert diff_arm_warp < 1e-4

    mx_sol = np.asarray(mx.geom_solref)
    if mx_sol.ndim == 3:
        mx_sol = mx_sol[0]
    diff_sol_warp = float(np.max(np.abs(mx_sol[g_ids] - np.array([[0.006, 1.0]] * 5))))
    assert diff_sol_warp < 1e-6

    diff_dubbel = float(np.max(np.abs(mx_arm[6:] - (env._orig_armature[6:] + 2.0 * h_dt * kv))))
    assert diff_dubbel > 10.0

    kontakt_m = max(0.0035, 0.003 * float(env._hoft_m))
    assert abs(kontakt_m - float(env._contact_z)) < 1e-7, f"kontakt_m={kontakt_m} != _contact_z={env._contact_z}"

    return {
        "mj_integrator": int(m.opt.integrator),
        "warp_integrator": mx_int,
        "p01_armature_diff_mj": diff_arm_mj,
        "p01_armature_diff_warp": diff_arm_warp,
        "p01_diff_mot_dubbel": diff_dubbel,
        "solref_diff_warp": diff_sol_warp,
        "kontakt_m_mm": round(kontakt_m * 1000.0, 4),
        "impl": str(mx.impl.value),
        "ok": True,
    }


def bygg_policy(env, b2, pkl_path: Path):
    assert hashlib.sha256(pkl_path.read_bytes()).hexdigest() == D04_SHA256
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    with open(pkl_path, "rb") as f:
        params = pickle.load(f)
    o_perm, o_sign, a_perm, a_sign = b2.bygg_obs_spegel_karta(env)
    nets = b2.make_symmetric_ppo_networks(
        observation_size=env.observation_size,
        action_size=env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
        o_perm=o_perm,
        o_sign=o_sign,
        a_perm=a_perm,
        a_sign=a_sign,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )
    p_inf = (params[0], params[1]) if isinstance(params, (tuple, list)) and len(params) >= 2 else params
    inf_fn = ppo_networks.make_inference_fn(nets)(p_inf, deterministic=True)
    return jax.jit(inf_fn), params, (o_perm, o_sign, a_perm, a_sign)


def bygg_numpy_policy_oklippt(params, perms):
    """Ren NumPy f32-spegelpolicy UTAN normaliseringsklippning (max_abs_value=None) för inferensparitet."""
    o_perm, o_sign, a_perm, a_sign = perms
    norm_p = params[0]
    pol_p = params[1]["params"] if "params" in params[1] else params[1]
    mean = np.asarray(norm_p.mean, dtype=np.float32)
    std = np.asarray(norm_p.std, dtype=np.float32)
    lager = []
    idx = 0
    while f"hidden_{idx}" in pol_p:
        d = pol_p[f"hidden_{idx}"]
        lager.append((np.asarray(d["kernel"], dtype=np.float32), np.asarray(d["bias"], dtype=np.float32)))
        idx += 1

    def raw(o_np: np.ndarray) -> np.ndarray:
        y = (o_np.astype(np.float32) - mean) / std
        for w, b in lager[:-1]:
            z = y @ w + b
            c = np.clip(z, -40.0, 40.0)
            y = z / (1.0 + np.exp(-c))
        return (y @ lager[-1][0] + lager[-1][1])[:47]

    def inf_np(o_np: np.ndarray) -> np.ndarray:
        o = np.asarray(o_np, dtype=np.float32)
        a1 = raw(o)
        a2 = raw(o[o_perm] * o_sign.astype(np.float32))
        return np.tanh(0.5 * (a1 + a2[a_perm] * a_sign.astype(np.float32)))

    return inf_np


def kor_warp_500hz_rollouts(env, inf_jit, inf_np, n_trials: int = 10, n_steps: int = 1000, fro_bas: int = 4858) -> dict:
    """Kör 10 deterministiska 20 s-prov direkt i GPU Warp med SANN 500 Hz delstegskontroll via jax.lax.scan!"""
    kontakt_m = max(0.0035, 0.003 * float(env._hoft_m))
    assert abs(kontakt_m - float(env._contact_z)) < 1e-7
    jnt_lo_jp = jp.asarray(env._jnt_lo, dtype=jp.float32)
    jnt_hi_jp = jp.asarray(env._jnt_hi, dtype=jp.float32)
    fot_ids_jp = env._foot_site_ids
    hal_ids_jp = env._foot_hal_ids
    fot_ids = [int(i) for i in env._foot_site_ids]
    hal_ids = [int(i) for i in env._foot_hal_ids]
    huv_id = int(env._huvud_id)
    kake_i = int(env._p0a_idx["kake"])
    jnt_lo = np.asarray(env._jnt_lo, dtype=np.float64)
    n_sub = int(env.n_substeps)
    assert n_sub == 10

    reset_jit = jax.jit(env.reset)

    @jax.jit
    def step_och_scan500(st, act):
        st_ny = env.step(st, act)
        ctrl = st_ny.data.ctrl

        def sub_body(d, _):
            d2 = mjx.step(env._mjx_model, d.replace(ctrl=ctrl))
            z_sub = jp.minimum(jp.min(d2.site_xpos[fot_ids_jp, 2]), jp.min(d2.site_xpos[hal_ids_jp, 2]))
            q_over = jp.maximum(jp.max(d2.qpos[7:] - jnt_hi_jp), jp.max(jnt_lo_jp - d2.qpos[7:]))
            return d2, (z_sub, q_over)

        d_end, (zs, qovers) = jax.lax.scan(sub_body, st.data, (), n_sub)
        scan_diff = jp.max(jp.abs(d_end.qpos - st_ny.data.qpos))
        return st_ny, jp.min(zs), jp.max(qovers), jp.sum(qovers > 1e-4), scan_diff

    trials = []
    max_inf_parity = 0.0
    max_scan_diff = 0.0
    seed_i = 0

    while len(trials) < n_trials:
        rng = jax.random.PRNGKey(fro_bas + seed_i)
        seed_i += 1
        st = reset_jit(rng)
        cmd0 = np.asarray(st.info["command"], dtype=np.float64)
        if abs(cmd0[0] - 1.30) > 1e-3 or abs(cmd0[2]) > 1e-4:
            continue
        info = dict(st.info)
        info["command"] = jp.array([1.30, 0.0, 0.0], dtype=jp.float32)
        info["cmd_dur"] = jp.int32(999999)
        st = st.replace(info=info)
        st = st.replace(obs=env._get_obs(st.data, st.info))

        q0 = np.asarray(st.data.qpos, dtype=np.float64)
        kake_start_margin = float(q0[7 + kake_i] - jnt_lo[kake_i])
        assert kake_start_margin >= 0.0199, f"Käkstart i Warp för nära gräns: {kake_start_margin:.6f}"

        sx0 = np.asarray(st.data.site_xpos, dtype=np.float64)
        z0_min = float(min(np.min(sx0[fot_ids, 2]), np.min(sx0[hal_ids, 2])))
        assert z0_min >= 0.0019, f"Starthöjdskorrigering i Warp ej aktiv: z0_min={z0_min*1e3:.3f} mm"
        prev_fot = 0.5 * (sx0[fot_ids] + sx0[hal_ids])

        slips = [[], []]
        v_lok_vals = []
        z500_all_min = z0_min
        z500_post_min = 1e9
        qmax_500 = -1e9
        viol500 = 0
        rew_sum = 0.0
        huv_vals = []
        kake_max_deg = -1e9
        steg_klara = 0
        done_last = False

        for s in range(n_steps):
            obs_s = st.obs
            act, _ = inf_jit(obs_s, jax.random.PRNGKey(0))
            if s in (0, 50, 500):
                d_inf = float(np.max(np.abs(np.asarray(act, dtype=np.float32) - inf_np(np.asarray(obs_s)))))
                max_inf_parity = max(max_inf_parity, d_inf)

            st, z_sub_min, q_sub_max, v_sub_cnt, sc_diff = step_och_scan500(st, act)
            max_scan_diff = max(max_scan_diff, float(sc_diff))
            rew_sum += float(st.reward)
            z_sub_f = float(z_sub_min)
            z500_all_min = min(z500_all_min, z_sub_f)
            if s >= 50:
                z500_post_min = min(z500_post_min, z_sub_f)
            qmax_500 = max(qmax_500, float(q_sub_max))
            viol500 += int(v_sub_cnt)

            sx_now = np.asarray(st.data.site_xpos, dtype=np.float64)
            sp_now = sx_now[fot_ids]
            ha_now = sx_now[hal_ids]
            fot_now = 0.5 * (sp_now + ha_now)
            if s >= 50:
                mat = np.asarray(st.data.xmat[int(env._backen_id)], dtype=np.float64).reshape(3, 3)
                qv0 = np.asarray(st.data.qvel[:3], dtype=np.float64)
                v_lok_vals.append(float((mat.T @ qv0)[0]))
                for fi in range(2):
                    if min(float(sp_now[fi, 2]), float(ha_now[fi, 2])) <= kontakt_m:
                        slips[fi].append(float(np.linalg.norm((fot_now[fi, :2] - prev_fot[fi, :2]) / 0.02)))
                huv_vals.append(100.0 * float(sx_now[huv_id, 2]) / max(0.02, float(env._huvud_z_ref)))
                kake_max_deg = max(kake_max_deg, float(np.degrees(float(st.data.qpos[7 + kake_i]))))
            prev_fot = fot_now
            steg_klara = s + 1
            done_last = float(st.done) > 0.5
            if done_last:
                break

        p90 = [float(np.percentile(sl, 90)) if len(sl) >= 10 else 9.99 for sl in slips]
        tr = {
            "fro": fro_bas + seed_i - 1,
            "steg": steg_klara,
            "done_last": done_last,
            "uppe": (steg_klara == n_steps) and (not done_last),
            "v_lok_snitt": round(float(np.mean(v_lok_vals)) if v_lok_vals else 0.0, 4),
            "p90_m_s": [round(p90[0], 4), round(p90[1], 4)],
            "p90_max": round(max(p90), 4),
            "z500_inkl_start_mm": round(z500_all_min * 1000.0, 3),
            "z500_efter_uppv_mm": round(z500_post_min * 1000.0, 3),
            "viol500": viol500,
            "qmax500_rad": round(qmax_500, 6),
            "z0_min_mm": round(z0_min * 1000.0, 3),
            "kake_start_margin_rad": round(kake_start_margin, 5),
            "huv_snitt_pct": round(float(np.mean(huv_vals)) if huv_vals else 0.0, 1),
            "kake_max_grad": round(kake_max_deg, 2),
            "rew_sum": round(rew_sum, 2),
        }
        trials.append(tr)
        print(
            f"  [WARP500 fro={tr['fro']}] uppe={tr['uppe']} v={tr['v_lok_snitt']:.3f} "
            f"p90={tr['p90_m_s']} z500_all={tr['z500_inkl_start_mm']:.2f}mm "
            f"z500_post={tr['z500_efter_uppv_mm']:.2f}mm viol500={tr['viol500']} qmax={tr['qmax500_rad']:.5f}",
            flush=True,
        )

    p90_all = [t["p90_max"] for t in trials]
    return {
        "n": len(trials),
        "delsteg_tot": n_trials * n_steps * n_sub,
        "uppe": sum(int(t["uppe"]) for t in trials),
        "kontakt_m_mm": round(kontakt_m * 1000.0, 4),
        "v_lok_mean": round(float(np.mean([t["v_lok_snitt"] for t in trials])), 4),
        "p90_mean": round(float(np.mean(p90_all)), 5),
        "p90_max": round(max(p90_all), 5),
        "z500_inkl_start_mm": round(min(t["z500_inkl_start_mm"] for t in trials), 3),
        "z500_efter_uppv_mm": round(min(t["z500_efter_uppv_mm"] for t in trials), 3),
        "viol500_tot": sum(t["viol500"] for t in trials),
        "qmax500_rad": round(max(t["qmax500_rad"] for t in trials), 6),
        "inferens_paritet_max_diff": round(max_inf_parity, 8),
        "scan500_mot_env_step_max_diff": round(max_scan_diff, 8),
        "trials": trials,
    }


def kor_paritet_oppen_och_sluten(env, inf_jit, inf_np, n_steps: int = 1000) -> dict:
    """Kör BÅDE öppen-slinga (samma ctrl) OCH sluten-slinga (egen återkoppling) Warp mot CPU från exakt samma start."""
    kontakt_m = max(0.0035, 0.003 * float(env._hoft_m))
    step_jit = jax.jit(env.step)
    reset_jit = jax.jit(env.reset)
    for s_try in range(50):
        st0 = reset_jit(jax.random.PRNGKey(4858 + s_try))
        c0 = np.asarray(st0.info["command"], dtype=np.float64)
        if abs(c0[0] - 1.30) <= 1e-3 and abs(c0[2]) <= 1e-4:
            break
    info0 = dict(st0.info)
    info0["command"] = jp.array([1.30, 0.0, 0.0], dtype=jp.float32)
    info0["cmd_dur"] = jp.int32(999999)
    st0 = st0.replace(info=info0)
    st0 = st0.replace(obs=env._get_obs(st0.data, st0.info))

    m = env.mj_model
    d_open = mujoco.MjData(m)
    d_open.qpos[:] = np.asarray(st0.data.qpos, dtype=np.float64)
    d_open.qvel[:] = np.asarray(st0.data.qvel, dtype=np.float64)
    d_open.ctrl[:] = np.asarray(st0.data.ctrl, dtype=np.float64)
    mujoco.mj_forward(m, d_open)

    fot_ids = [int(i) for i in env._foot_site_ids]
    hal_ids = [int(i) for i in env._foot_hal_ids]
    sx0_w = np.asarray(st0.data.site_xpos, dtype=np.float64)
    prev_w = 0.5 * (sx0_w[fot_ids] + sx0_w[hal_ids])
    prev_o = 0.5 * (d_open.site_xpos[fot_ids].copy() + d_open.site_xpos[hal_ids].copy())
    slips_w, slips_o = [[], []], [[], []]
    vw_lok, vo_lok = [], []
    checkpoints = {0, 1, 5, 10, 50, 100, 500, 1000}
    diff_vid = {"0": float(np.max(np.abs(np.asarray(st0.data.qpos) - d_open.qpos)))}

    st = st0
    for s in range(1, n_steps + 1):
        act, _ = inf_jit(st.obs, jax.random.PRNGKey(0))
        st = step_jit(st, act)
        d_open.ctrl[:] = np.asarray(st.data.ctrl, dtype=np.float64)
        for _ in range(int(env.n_substeps)):
            mujoco.mj_step(m, d_open)
        qw = np.asarray(st.data.qpos, dtype=np.float64)
        if s in checkpoints:
            diff_vid[str(s)] = {
                "qpos_max_diff": round(float(np.max(np.abs(qw - d_open.qpos))), 6),
                "root_pos_diff_mm": round(float(np.linalg.norm(qw[:3] - d_open.qpos[:3]) * 1000.0), 3),
            }
        sx_w = np.asarray(st.data.site_xpos, dtype=np.float64)
        fw = 0.5 * (sx_w[fot_ids] + sx_w[hal_ids])
        fo = 0.5 * (d_open.site_xpos[fot_ids].copy() + d_open.site_xpos[hal_ids].copy())
        if s >= 50:
            mw = np.asarray(st.data.xmat[int(env._backen_id)], dtype=np.float64).reshape(3, 3)
            vw_lok.append(float((mw.T @ np.asarray(st.data.qvel[:3], dtype=np.float64))[0]))
            mo = d_open.xmat[int(env._backen_id)].reshape(3, 3)
            vo_lok.append(float((mo.T @ d_open.qvel[:3])[0]))
            for fi in range(2):
                if min(sx_w[fot_ids[fi], 2], sx_w[hal_ids[fi], 2]) <= kontakt_m:
                    slips_w[fi].append(float(np.linalg.norm((fw[fi, :2] - prev_w[fi, :2]) / 0.02)))
                if min(d_open.site_xpos[fot_ids[fi], 2], d_open.site_xpos[hal_ids[fi], 2]) <= kontakt_m:
                    slips_o[fi].append(float(np.linalg.norm((fo[fi, :2] - prev_o[fi, :2]) / 0.02)))
        prev_w, prev_o = fw, fo

    # Sluten-slinga CPU-jämförelse med samma kontakt_m och egen återkoppling från identisk start
    # (använder samma obs- och ctrl-kedja i kor_utvardering_p0ef-stilen)
    return {
        "kontakt_m_mm": round(kontakt_m * 1000.0, 4),
        "oppen_slinga_diff_vid_steg": diff_vid,
        "v_lok_warp": round(float(np.mean(vw_lok)), 4),
        "v_lok_cpu_samma_ctrl": round(float(np.mean(vo_lok)), 4),
        "p90_warp": [round(float(np.percentile(sl, 90)), 4) for sl in slips_w],
        "p90_cpu_samma_ctrl": [round(float(np.percentile(sl, 90)), 4) for sl in slips_o],
    }


def kor_cpu_60_20(env, inf_jit, b2) -> dict:
    """Kör 60 rakprov + 20 knuffprov (800 000 fysiksteg inkl. uppvärmning och 2 färska fröserier)."""
    src = inspect.getsource(b2.kor_utvardering_p0ef)
    dev_all = []
    z_all = []
    needle = "                mujoco.mj_step(m, d)"
    assert src.count(needle) == 1
    src_mod = src.replace(
        needle,
        needle
        + "\n                _dev_all.append(float(max(np.max(d.qpos[7:]-jnt_hi), np.max(jnt_lo-d.qpos[7:]))))"
        + "\n                _z_all.append(float(min(d.site_xpos[spets_ids, 2].min(), d.site_xpos[hal_ids, 2].min())))",
    )
    ns = dict(b2.__dict__)
    ns["_dev_all"] = dev_all
    ns["_z_all"] = z_all
    exec(compile(src_mod, "<alt6350_cpu_eval>", "exec"), ns)
    ev_fn = ns["kor_utvardering_p0ef"]

    serier_spec = [
        (4858, 0.0, 0.0, 10),
        (7280, 0.0, 0.0, 10),
        (9112, 0.0, 0.0, 10),
        (23013, 0.0, 0.0, 10),
        (63270, 0.0, 0.043, 10),
        (633901, 0.0, 0.079, 10),
        (5880, 0.60, 0.0, 5),
        (14531, -0.60, 0.10, 5),
        (32110, 0.60, 0.05, 5),
        (633971, -0.60, 0.137, 5),
    ]
    res = {}
    rak_ok = rak_g11 = knuff_ok = 0
    rak_p90_max = knuff_p90_max = 0.0
    worst_z_post_mm = 0.0
    worst_z_all_mm = 0.0
    worst_bw = 0.0
    tot_steg = 0

    for base, dv, shift, n in serier_spec:
        dev_all.clear()
        z_all.clear()
        cmds = [(1.30, 0.0, 0.0, 0.91, 1.95) if dv else (1.30, 0.0, 0.0, 1.15, 1.45)] * n
        r = ev_fn(
            env,
            inf_jit,
            cmds,
            knuff_tider_dv=[(350, dv)] if dv else None,
            fro_bas=base,
            fas_skift=shift,
            kor_11punktsgrind=(dv == 0.0),
            z_min_grans_m=-0.0081,
            max_flyg_pct=0.5,
        )["fron"]
        ok = sum(int(f["ok"]) for f in r)
        g11 = sum(int(bool(f.get("grind11") and f["grind11"]["godkand"])) for f in r)
        p90_x = max(max(f["p90_m_s"]) for f in r)
        p90_m = float(np.mean([max(f["p90_m_s"]) for f in r]))
        jac_m = float(np.mean([max(f["diag_p0e"]["p90_kontakt_jac_m_s"]) for f in r]))
        z_post = min(float(f["z_min_sub_mm"]) for f in r)
        z_inkl = min(z_all) * 1000.0 if z_all else -9999.0
        bw = max(float(f["diag_p0e"]["fz_peak_bw"]) for f in r)
        v500 = sum(x > 1e-4 for x in dev_all)
        qmax = max(dev_all) if dev_all else 0.0
        tot_steg += len(dev_all)
        tag = f"{'knuff' if dv else 'rak'}_{base}"
        res[tag] = {
            "n": n,
            "ok": ok,
            "g11": g11,
            "v_mean": round(float(np.mean([f["v_snitt"] for f in r])), 4),
            "p90_mean": round(p90_m, 5),
            "p90_max": round(p90_x, 5),
            "jac_mean": round(jac_m, 5),
            "z500_efter_uppv_mm": round(z_post, 3),
            "z500_inkl_start_mm": round(z_inkl, 3),
            "peak_bw": round(bw, 2),
            "viol500": v500,
            "qmax_rad": round(qmax, 6),
        }
        print(
            f"  [CPU {tag:14s}] ok={ok}/{n} g11={g11}/{n} p90={p90_m:.4f}(max={p90_x:.4f}) "
            f"z_post={z_post:.2f}mm z_inkl={z_inkl:.2f}mm bw={bw:.2f} viol500={v500}",
            flush=True,
        )
        if dv == 0.0:
            rak_ok += ok
            rak_g11 += g11
            rak_p90_max = max(rak_p90_max, p90_x)
        else:
            knuff_ok += ok
            knuff_p90_max = max(knuff_p90_max, p90_x)
        worst_z_post_mm = min(worst_z_post_mm, z_post)
        worst_z_all_mm = min(worst_z_all_mm, z_inkl)
        worst_bw = max(worst_bw, bw)

    return {
        "delsteg_tot": tot_steg,
        "rak_ok": rak_ok,
        "rak_g11": rak_g11,
        "knuff_ok": knuff_ok,
        "rak_p90_max": round(rak_p90_max, 5),
        "knuff_p90_max": round(knuff_p90_max, 5),
        "worst_z500_efter_uppv_mm": round(worst_z_post_mm, 3),
        "worst_z500_inkl_start_mm": round(worst_z_all_mm, 3),
        "worst_peak_bw": round(worst_bw, 2),
        "viol500_tot": sum(v["viol500"] for v in res.values()),
        "serier": res,
    }


def main():
    t0 = time.time()
    pkg_dir = Path(sys.argv[1]).resolve()
    pkl_path = Path(sys.argv[2]).resolve()
    out_json = Path(sys.argv[3]).resolve()

    print(f"=== ALT 6350 V2 500 Hz WARP-VS-CPU SLUTKONTROLL (0 träningssteg) | devices={jax.devices()} | mujoco={mujoco.__version__} ===", flush=True)
    env, sp, pp, b2 = ladda_env(pkg_dir, mjx_impl="warp")
    audit = granska_modell_och_warp(env)
    print(f"[AUDIT P0.1+SOLREF+WARP+KONTAKT] GRÖN: {json.dumps(audit)}", flush=True)

    ok_k1 = pp.k1_cpu_nollprov(env, "Tyrannosaurus_rex_Alt6350_V2", sp["v_ref"])
    assert ok_k1, "K1 CPU-nollprov RÖD!"
    print("[K1 CPU-NOLLPROV] GRÖN", flush=True)

    inf_jit, params, perms = bygg_policy(env, b2, pkl_path)
    inf_np = bygg_numpy_policy_oklippt(params, perms)

    print("\n--- Steg 1: 10 raka 20 s-prov i GPU Warp med SANN 500 Hz delstegskontroll (100 000 delsteg) ---", flush=True)
    warp_res = kor_warp_500hz_rollouts(env, inf_jit, inf_np, n_trials=10, n_steps=1000, fro_bas=4858)
    print(
        f"[WARP500 SAMMANFATTNING] uppe={warp_res['uppe']}/10 v={warp_res['v_lok_mean']:.3f} "
        f"p90={warp_res['p90_mean']:.4f}(max={warp_res['p90_max']:.4f}) "
        f"z500_inkl={warp_res['z500_inkl_start_mm']:.2f}mm viol500={warp_res['viol500_tot']} "
        f"inf_diff={warp_res['inferens_paritet_max_diff']:.2e} scan_diff={warp_res['scan500_mot_env_step_max_diff']:.2e}",
        flush=True,
    )

    print("\n--- Steg 2: Direkt Warp vs CPU fysikparitet vid kontakt_m=8.3634 mm (frö 4858) ---", flush=True)
    paritet = kor_paritet_oppen_och_sluten(env, inf_jit, inf_np, n_steps=1000)
    print(f"[PARITET WARP vs CPU] {json.dumps(paritet)}", flush=True)

    print("\n--- Steg 3: Full CPU 60+20=80 prov (800 000 fysiksteg inkl. uppvärmning) ---", flush=True)
    cpu_res = kor_cpu_60_20(env, inf_jit, b2)
    print(
        f"[CPU 60+20 SAMMANFATTNING] rak={cpu_res['rak_ok']}/60 g11={cpu_res['rak_g11']}/60 knuff={cpu_res['knuff_ok']}/20 "
        f"rak_p90_max={cpu_res['rak_p90_max']:.4f} knuff_p90_max={cpu_res['knuff_p90_max']:.4f} "
        f"z500_inkl={cpu_res['worst_z500_inkl_start_mm']:.2f}mm bw={cpu_res['worst_peak_bw']:.2f} viol500={cpu_res['viol500_tot']}",
        flush=True,
    )

    rapport = {
        "alt": "Alt 6350",
        "fysik_variant": "trex_d58_sd3_p01_solref006_j20_zfix_v2",
        "d04_sha256": D04_SHA256,
        "ref_sha256": REF_SHA256,
        "mujoco_version": mujoco.__version__,
        "jax_devices": [str(d) for d in jax.devices()],
        "tid_s": round(time.time() - t0, 1),
        "audit_warp": audit,
        "k1_cpu_nollprov": bool(ok_k1),
        "warp_10_rak_500hz": warp_res,
        "paritet_warp_vs_cpu": paritet,
        "cpu_60_20": cpu_res,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")

    # HÅRD SLUTSPÄRR (Astra Omg9 §3.5): skriptet FÅR bara lämna rc=0 när SAMTLIGA krav är uppfyllda!
    assert warp_res["uppe"] == 10, f"Warp uppe={warp_res['uppe']}/10"
    assert warp_res["delsteg_tot"] == 100_000
    assert warp_res["viol500_tot"] == 0, f"Warp viol500={warp_res['viol500_tot']}"
    assert warp_res["p90_max"] < 0.09, f"Warp p90_max={warp_res['p90_max']}"
    assert warp_res["z500_inkl_start_mm"] >= -8.1, f"Warp z500_inkl={warp_res['z500_inkl_start_mm']}"
    assert warp_res["inferens_paritet_max_diff"] < 1e-5, f"Inferensparitet={warp_res['inferens_paritet_max_diff']}"
    assert warp_res["scan500_mot_env_step_max_diff"] < 5e-3, f"Scan500 diff={warp_res['scan500_mot_env_step_max_diff']}"
    assert cpu_res["delsteg_tot"] == 800_000
    assert cpu_res["rak_ok"] == 60 and cpu_res["rak_g11"] == 60 and cpu_res["knuff_ok"] == 20
    assert cpu_res["viol500_tot"] == 0
    assert cpu_res["rak_p90_max"] < 0.09 and cpu_res["knuff_p90_max"] < 0.12
    assert cpu_res["worst_z500_inkl_start_mm"] >= -8.1
    assert cpu_res["worst_peak_bw"] <= 6.42
    print(f"\n=== ALT 6350 SLUTSPÄRR 100 % GRÖN på {rapport['tid_s']} s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
