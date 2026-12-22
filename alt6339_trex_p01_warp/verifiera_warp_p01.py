#!/usr/bin/env python3
"""Alt 6339 (Rorelser): Ren Warp-vs-CPU-verifiering (0 träningssteg) av T. rex fryst D04
med P0.1 (dof_armature += h*kv + mjINT_EULER) + solref="0.006 1" + käkstart >= lo + 0.020 rad.

Kontrollerar:
1. Att P0.1 och solref=0.006 appliceras EXAKT EN GÅNG före mjx.put_model(impl="warp") och speglas i mjx_model.
2. K1 CPU-nollprov GRÖN.
3. 10 raka 20 s-prov (1 000 styrsteg = 10 000 500 Hz-steg per prov) direkt i GPU Warp (jax.jit env.reset + env.step)
   med exakt käkstartskontroll, fotglid p90, fart, huvudhöjd, armspann, käkvinkel, fotsjunk och ledövertramp.
4. Direkt steg-för-steg-paritet mellan GPU Warp och CPU MuJoCo 4.1.0 från exakt samma starttillstånd (frö 0).
5. Fullständig CPU-kontroll (50 rakprov + 15 knuffar, inkl. 500 Hz delstegs-ledövertramp = 0) med samma frysta D04-policy.
"""
from __future__ import annotations

import functools
import hashlib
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
    assert int(m.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_EULER), f"Fel integrator i mj_model: {m.opt.integrator}"
    assert diff_arm_mj < 1e-6, f"P0.1 armature avviker i mj_model: {diff_arm_mj}"

    geom_namn = ("mark_plan", "geom_bak_fot_H_sula", "geom_bak_fot_H_bredd", "geom_bak_fot_V_sula", "geom_bak_fot_V_bredd")
    g_ids = [m.geom(g).id for g in geom_namn]
    sol_mj = m.geom_solref[g_ids].copy()
    assert np.allclose(sol_mj, np.array([[0.006, 1.0]] * 5), atol=1e-9), f"Fel solref i mj_model: {sol_mj}"

    mx = env.mjx_model
    assert str(mx.impl.value).lower() == "warp", f"Förväntade warp, fick {mx.impl}"
    mx_int = int(np.asarray(mx.opt.integrator).reshape(-1)[0])
    assert mx_int == int(mujoco.mjtIntegrator.mjINT_EULER), f"Fel integrator i mjx_model: {mx_int}"

    mx_arm = np.asarray(mx.dof_armature).reshape(-1)
    diff_arm_warp = float(np.max(np.abs(mx_arm[6:] - exp_arm)))
    assert diff_arm_warp < 1e-4, f"P0.1 armature speglas ej i mjx_model (Warp): max_diff={diff_arm_warp}"

    mx_sol = np.asarray(mx.geom_solref)
    if mx_sol.ndim == 3:
        mx_sol = mx_sol[0]
    diff_sol_warp = float(np.max(np.abs(mx_sol[g_ids] - np.array([[0.006, 1.0]] * 5))))
    assert diff_sol_warp < 1e-6, f"solref=0.006 speglas ej i mjx_model (Warp): max_diff={diff_sol_warp}"

    # Kontrollera också att dubbel-P0.1 skulle upptäckas (dvs att diff mot orig+2*h*kv är stor!)
    diff_dubbel = float(np.max(np.abs(mx_arm[6:] - (env._orig_armature[6:] + 2.0 * h_dt * kv))))
    assert diff_dubbel > 10.0, f"Misstänkt dubbel P0.1: diff_dubbel={diff_dubbel}"

    return {
        "mj_integrator": int(m.opt.integrator),
        "warp_integrator": mx_int,
        "p01_armature_diff_mj": diff_arm_mj,
        "p01_armature_diff_warp": diff_arm_warp,
        "p01_diff_mot_dubbel": diff_dubbel,
        "solref_diff_warp": diff_sol_warp,
        "geom_solref_ids": g_ids,
        "impl": str(mx.impl.value),
        "ok": True,
    }


def bygg_policy(env, b2, pkl_path: Path):
    assert hashlib.sha256(pkl_path.read_bytes()).hexdigest() == D04_SHA256, "D04 SHA-256 mismatch!"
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
    return jax.jit(inf_fn), params


def kor_warp_rollouts(env, inf_jit, n_trials: int = 10, n_steps: int = 1000, fro_bas: int = 4858) -> dict:
    """Kör n_trials deterministiska 20 s raka gångprov direkt i GPU Warp (env.reset + env.step)."""
    step_jit = jax.jit(env.step)
    reset_jit = jax.jit(env.reset)
    jnt_lo = np.asarray(env._jnt_lo, dtype=np.float64)
    jnt_hi = np.asarray(env._jnt_hi, dtype=np.float64)
    kake_i = int(env._p0a_idx["kake"])
    fot_ids = [int(i) for i in env._foot_site_ids]
    hal_ids = [int(i) for i in env._foot_hal_ids]
    huv_id = int(env._huvud_id)
    kontakt_m = float(getattr(env, "_kontakt_m", 0.020))
    dt_ctrl = 0.02

    trials = []
    seed_i = 0
    while len(trials) < n_trials:
        rng = jax.random.PRNGKey(fro_bas + seed_i)
        seed_i += 1
        st = reset_jit(rng)
        cmd0 = np.asarray(st.info["command"], dtype=np.float64)
        # Välj äkta raka 1.30 m/s-starter från env.reset (alt6058_rak_andel=0.70) och lås cmd_dur!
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
        sp0 = sx0[fot_ids]
        ha0 = sx0[hal_ids]
        prev_fot = 0.5 * (sp0 + ha0)
        x0 = float(q0[0])
        slips = [[], []]
        z_min_m = 1e9
        max_q_over = -1e9
        viol_steps = 0
        rew_sum = 0.0
        huv_vals = []
        kake_max_deg = -1e9
        steg_klara = 0

        for s in range(n_steps):
            act, _ = inf_jit(st.obs, jax.random.PRNGKey(0))
            st = step_jit(st, act)
            rew_sum += float(st.reward)
            q = np.asarray(st.data.qpos, dtype=np.float64)
            over = float(max(np.max(q[7:] - jnt_hi), np.max(jnt_lo - q[7:])))
            if over > max_q_over:
                max_q_over = over
            if over > 1e-4:
                viol_steps += 1
            sx_now = np.asarray(st.data.site_xpos, dtype=np.float64)
            sp_now = sx_now[fot_ids]
            ha_now = sx_now[hal_ids]
            fot_now = 0.5 * (sp_now + ha_now)
            z_step = float(min(np.min(sp_now[:, 2]), np.min(ha_now[:, 2])))
            if z_step < z_min_m:
                z_min_m = z_step
            if s >= 50:  # efter 1.0 s uppvärmning, fotmitt med exakt kontakt_m som C-eval
                for fi in range(2):
                    zf = min(float(sp_now[fi, 2]), float(ha_now[fi, 2]))
                    if zf <= kontakt_m:
                        vxy = float(np.linalg.norm((fot_now[fi, :2] - prev_fot[fi, :2]) / dt_ctrl))
                        slips[fi].append(vxy)
                huv_z = float(sx_now[huv_id, 2])
                huv_vals.append(100.0 * huv_z / max(0.02, float(env._huvud_z_ref)))
                kake_max_deg = max(kake_max_deg, float(np.degrees(q[7 + kake_i])))
            prev_fot = fot_now
            steg_klara = s + 1
            if float(st.done) > 0.5:
                break

        x_end = float(np.asarray(st.data.qpos)[0])
        v_snitt = (x_end - x0) / (steg_klara * dt_ctrl)
        p90 = [float(np.percentile(sl, 90)) if len(sl) >= 10 else 9.99 for sl in slips]
        tr = {
            "fro": fro_bas + seed_i - 1,
            "steg": steg_klara,
            "uppe": steg_klara == n_steps,
            "v_snitt": round(v_snitt, 4),
            "p90_m_s": [round(p90[0], 4), round(p90[1], 4)],
            "p90_max": round(max(p90), 4),
            "z_min_50hz_mm": round(z_min_m * 1000.0, 3),
            "viol_50hz": viol_steps,
            "qmax_rad": round(max_q_over, 6),
            "kake_start_margin_rad": round(kake_start_margin, 5),
            "huv_snitt_pct": round(float(np.mean(huv_vals)) if huv_vals else 0.0, 1),
            "kake_max_grad": round(kake_max_deg, 2),
            "rew_sum": round(rew_sum, 2),
        }
        trials.append(tr)
        print(
            f"  [WARP fro={tr['fro']}] steg={tr['steg']}/1000 v={tr['v_snitt']:.3f} "
            f"p90={tr['p90_m_s']} z50={tr['z_min_50hz_mm']:.2f}mm viol={tr['viol_50hz']} "
            f"qmax={tr['qmax_rad']:.5f} rew={tr['rew_sum']:.1f}",
            flush=True,
        )

    p90_all = [t["p90_max"] for t in trials]
    return {
        "n": len(trials),
        "uppe": sum(int(t["uppe"]) for t in trials),
        "v_mean": round(float(np.mean([t["v_snitt"] for t in trials])), 4),
        "v_min": round(min(t["v_snitt"] for t in trials), 4),
        "v_max": round(max(t["v_snitt"] for t in trials), 4),
        "p90_mean": round(float(np.mean(p90_all)), 5),
        "p90_max": round(max(p90_all), 5),
        "z_min_50hz_mm": round(min(t["z_min_50hz_mm"] for t in trials), 3),
        "viol_50hz_tot": sum(t["viol_50hz"] for t in trials),
        "qmax_rad": round(max(t["qmax_rad"] for t in trials), 6),
        "trials": trials,
    }


def kor_warp_vs_cpu_paritet(env, inf_jit, n_steps: int = 1000) -> dict:
    """Startar GPU Warp och CPU MuJoCo 4.1.0 från EXAKT samma starttillstånd och jämför bana och p90."""
    step_jit = jax.jit(env.step)
    reset_jit = jax.jit(env.reset)
    for s_try in range(50):
        st = reset_jit(jax.random.PRNGKey(4858 + s_try))
        c0 = np.asarray(st.info["command"], dtype=np.float64)
        if abs(c0[0] - 1.30) <= 1e-3 and abs(c0[2]) <= 1e-4:
            break
    info = dict(st.info)
    info["command"] = jp.array([1.30, 0.0, 0.0], dtype=jp.float32)
    info["cmd_dur"] = jp.int32(999999)
    st = st.replace(info=info)
    st = st.replace(obs=env._get_obs(st.data, st.info))

    # Spegla exakt samma starttillstånd till CPU MjData
    m = env.mj_model
    d = mujoco.MjData(m)
    d.qpos[:] = np.asarray(st.data.qpos, dtype=np.float64)
    d.qvel[:] = np.asarray(st.data.qvel, dtype=np.float64)
    mujoco.mj_forward(m, d)

    # Spåra Warp-bana med exakta kontrollsignaler och kör samma ctrl på CPU för ren fysikparitet!
    checkpoints = {0, 1, 5, 10, 50, 100, 500, 1000}
    diff_vid = {}
    fot_ids = [int(i) for i in env._foot_site_ids]
    hal_ids = [int(i) for i in env._foot_hal_ids]
    sx0_w = np.asarray(st.data.site_xpos, dtype=np.float64)
    prev_w = 0.5 * (sx0_w[fot_ids] + sx0_w[hal_ids])
    prev_c = 0.5 * (d.site_xpos[fot_ids].copy() + d.site_xpos[hal_ids].copy())
    slips_w, slips_c = [[], []], [[], []]
    x0_w, x0_c = float(st.data.qpos[0]), float(d.qpos[0])
    diff_vid["0"] = float(np.max(np.abs(np.asarray(st.data.qpos) - d.qpos)))

    kontakt_m = float(getattr(env, "_kontakt_m", 0.020))
    for s in range(1, n_steps + 1):
        act, _ = inf_jit(st.obs, jax.random.PRNGKey(0))
        st = step_jit(st, act)
        ctrl_w = np.asarray(st.data.ctrl, dtype=np.float64)
        d.ctrl[:] = ctrl_w
        for _ in range(int(env.n_substeps)):
            mujoco.mj_step(m, d)
        qw = np.asarray(st.data.qpos, dtype=np.float64)
        if s in checkpoints:
            diff_vid[str(s)] = {
                "qpos_max_diff": round(float(np.max(np.abs(qw - d.qpos))), 6),
                "root_pos_diff_mm": round(float(np.linalg.norm(qw[:3] - d.qpos[:3]) * 1000.0), 3),
                "x_warp": round(float(qw[0]), 4),
                "x_cpu": round(float(d.qpos[0]), 4),
            }
        sx_w = np.asarray(st.data.site_xpos, dtype=np.float64)
        sp_w = sx_w[fot_ids]
        ha_w = sx_w[hal_ids]
        fw = 0.5 * (sp_w + ha_w)
        sp_c = d.site_xpos[fot_ids].copy()
        ha_c = d.site_xpos[hal_ids].copy()
        fc = 0.5 * (sp_c + ha_c)
        if s >= 50:
            for fi in range(2):
                if min(sp_w[fi, 2], ha_w[fi, 2]) <= kontakt_m:
                    slips_w[fi].append(float(np.linalg.norm((fw[fi, :2] - prev_w[fi, :2]) / 0.02)))
                if min(sp_c[fi, 2], ha_c[fi, 2]) <= kontakt_m:
                    slips_c[fi].append(float(np.linalg.norm((fc[fi, :2] - prev_c[fi, :2]) / 0.02)))
        prev_w, prev_c = fw, fc

    return {
        "typ": "identisk_start_och_ctrl_warp_vs_cpu",
        "diff_vid_steg": diff_vid,
        "v_warp": round((float(st.data.qpos[0]) - x0_w) / (n_steps * 0.02), 4),
        "v_cpu_samma_ctrl": round((float(d.qpos[0]) - x0_c) / (n_steps * 0.02), 4),
        "p90_warp": [round(float(np.percentile(sl, 90)), 4) for sl in slips_w],
        "p90_cpu_samma_ctrl": [round(float(np.percentile(sl, 90)), 4) for sl in slips_c],
    }


def kor_cpu_50_15(env, inf_jit, b2) -> dict:
    """Kör komplett 50 rakprov + 15 knuffar i C-eval på Colab CPU med 500 Hz delstegs-ledkontroll."""
    m = env.mj_model
    jnt_lo = np.asarray(env._jnt_lo, dtype=np.float64)
    jnt_hi = np.asarray(env._jnt_hi, dtype=np.float64)

    # Använd exakt samma kor_utvardering_p0ef med 500 Hz delstegsövertrampskoll!
    import inspect
    src = inspect.getsource(b2.kor_utvardering_p0ef)
    dev_all = []
    needle = "                mujoco.mj_step(m, d)"
    assert src.count(needle) == 1
    src_mod = src.replace(
        needle,
        needle + "\n                _dev_all.append(float(max(np.max(d.qpos[7:]-jnt_hi), np.max(jnt_lo-d.qpos[7:]))))",
    )
    ns = dict(b2.__dict__)
    ns["_dev_all"] = dev_all
    exec(compile(src_mod, "<alt6339_cpu_eval>", "exec"), ns)
    ev_fn = ns["kor_utvardering_p0ef"]

    serier_spec = [
        (4858, 0.0, 0.0, 10),
        (7280, 0.0, 0.0, 10),
        (9112, 0.0, 0.0, 10),
        (23013, 0.0, 0.0, 10),
        (63270, 0.0, 0.043, 10),
        (5880, 0.60, 0.0, 5),
        (14531, -0.60, 0.10, 5),
        (32110, 0.60, 0.05, 5),
    ]
    res = {}
    rak_ok = rak_g11 = knuff_ok = 0
    rak_p90_max = knuff_p90_max = 0.0
    worst_z_mm = 0.0
    worst_bw = 0.0

    for base, dv, shift, n in serier_spec:
        dev_all.clear()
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
        z_mm = min(float(f["z_min_sub_mm"]) for f in r)
        bw = max(float(f["diag_p0e"]["fz_peak_bw"]) for f in r)
        v500 = sum(x > 1e-4 for x in dev_all)
        qmax = max(dev_all) if dev_all else 0.0
        tag = f"{'knuff' if dv else 'rak'}_{base}"
        res[tag] = {
            "n": n,
            "ok": ok,
            "g11": g11,
            "v_mean": round(float(np.mean([f["v_snitt"] for f in r])), 4),
            "p90_mean": round(p90_m, 5),
            "p90_max": round(p90_x, 5),
            "jac_mean": round(jac_m, 5),
            "z500_mm": round(z_mm, 3),
            "peak_bw": round(bw, 2),
            "viol500": v500,
            "qmax_rad": round(qmax, 6),
        }
        print(f"  [CPU {tag:12s}] ok={ok}/{n} g11={g11}/{n} p90={p90_m:.4f}(max={p90_x:.4f}) jac={jac_m:.5f} z500={z_mm:.2f}mm bw={bw:.2f} viol500={v500}", flush=True)
        if dv == 0.0:
            rak_ok += ok
            rak_g11 += g11
            rak_p90_max = max(rak_p90_max, p90_x)
        else:
            knuff_ok += ok
            knuff_p90_max = max(knuff_p90_max, p90_x)
        worst_z_mm = min(worst_z_mm, z_mm)
        worst_bw = max(worst_bw, bw)

    return {
        "rak_ok": rak_ok,
        "rak_g11": rak_g11,
        "knuff_ok": knuff_ok,
        "rak_p90_max": round(rak_p90_max, 5),
        "knuff_p90_max": round(knuff_p90_max, 5),
        "worst_z500_mm": round(worst_z_mm, 3),
        "worst_peak_bw": round(worst_bw, 2),
        "viol500_tot": sum(v["viol500"] for v in res.values()),
        "serier": res,
    }


def main():
    t0 = time.time()
    pkg_dir = Path(sys.argv[1]).resolve()
    pkl_path = Path(sys.argv[2]).resolve()
    out_json = Path(sys.argv[3]).resolve()

    print(f"=== ALT 6339 WARP-VS-CPU VERIFIERING (0 träningssteg) | devices={jax.devices()} | mujoco={mujoco.__version__} ===", flush=True)
    env, sp, pp, b2 = ladda_env(pkg_dir, mjx_impl="warp")
    audit = granska_modell_och_warp(env)
    print(f"[AUDIT P0.1+SOLREF+WARP] GRÖN: {json.dumps(audit)}", flush=True)

    ok_k1 = pp.k1_cpu_nollprov(env, "Tyrannosaurus_rex_Alt6339_P01", sp["v_ref"])
    assert ok_k1, "K1 CPU-nollprov RÖD!"
    print("[K1 CPU-NOLLPROV] GRÖN", flush=True)

    inf_jit, _ = bygg_policy(env, b2, pkl_path)
    print("\n--- Steg 1: 10 raka 20 s-prov direkt i GPU Warp ---", flush=True)
    warp_res = kor_warp_rollouts(env, inf_jit, n_trials=10, n_steps=1000, fro_bas=4858)
    print(f"[WARP SAMMANFATTNING] uppe={warp_res['uppe']}/10 v={warp_res['v_mean']:.3f} p90={warp_res['p90_mean']:.4f}(max={warp_res['p90_max']:.4f}) z50={warp_res['z_min_50hz_mm']:.2f}mm viol50={warp_res['viol_50hz_tot']}", flush=True)

    print("\n--- Steg 2: Direkt Warp vs CPU fysikparitet (frö 4858, identisk start & ctrl) ---", flush=True)
    paritet = kor_warp_vs_cpu_paritet(env, inf_jit, n_steps=1000)
    print(f"[PARITET WARP vs CPU] {json.dumps(paritet)}", flush=True)

    print("\n--- Steg 3: Full CPU 50+15 på Colab (samma frysta D04-policy med make_inference_fn) ---", flush=True)
    cpu_res = kor_cpu_50_15(env, inf_jit, b2)
    print(f"[CPU 50+15 SAMMANFATTNING] rak={cpu_res['rak_ok']}/50 g11={cpu_res['rak_g11']}/50 knuff={cpu_res['knuff_ok']}/15 rak_p90_max={cpu_res['rak_p90_max']:.4f} knuff_p90_max={cpu_res['knuff_p90_max']:.4f} z500={cpu_res['worst_z500_mm']:.2f}mm bw={cpu_res['worst_peak_bw']:.2f} viol500={cpu_res['viol500_tot']}", flush=True)

    rapport = {
        "alt": "Alt 6339",
        "fysik_variant": "trex_d58_sd3_p01_solref006_j20_v1",
        "d04_sha256": D04_SHA256,
        "ref_sha256": REF_SHA256,
        "mujoco_version": mujoco.__version__,
        "jax_devices": [str(d) for d in jax.devices()],
        "tid_s": round(time.time() - t0, 1),
        "audit_warp": audit,
        "k1_cpu_nollprov": bool(ok_k1),
        "warp_10_rak": warp_res,
        "paritet_warp_vs_cpu": paritet,
        "cpu_50_15": cpu_res,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALT 6339 VERIFIERING KLAR på {rapport['tid_s']} s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
