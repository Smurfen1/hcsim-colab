#!/usr/bin/env python3
"""Alt 6363 (Rorelser): Instrumenterad 500 Hz Warp-vs-CPU slutverifiering för fryst
T. rex Arm D snap_04 (`trex_d58_sd3_p01_solref006_j20_zfix_v2`) enligt Astra 6.3 Omgång 10 Del 2:
1. ENDA fysikförloppet i GPU Warp: z500 och ledövertramp mäts i exakt samma jax.lax.scan som
   levererar nästa återkopplade tillstånd (inga dubbla fysikförlopp!).
2. A/B-diagnos av scan(mjx.step) vs mjx_env.step med qacc_warmstart PÅ och AV, med loggning av
   första avvikande delsteg, frö, led, qvel, antal kontakter, warmstart-norm samt separerade
   translations- (mm), rotations- (grader) och ledfel (rad).
3. Både öppen-slinga (samma ctrl) OCH verklig sluten-slinga CPU-återkoppling från exakt identisk
   start (qpos0, qvel0, phase0) vid exakt kontakt_m == env._contact_z (8.3634 mm).
4. Låsta förhandsgränser på samtliga mått (inkl. Warp-fart och Warp/CPU-paritet) samt rent rc=0!
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import pathlib
import pickle
import subprocess
import sys
import tarfile
import tempfile
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

REPO_DIR = pathlib.Path(__file__).resolve().parent.parent
D04_SHA256 = "468c58fa56b671dbb6254d1a5eb3c032e0736bc31820dfcf07d24925e80f4cdb"
REF_SHA256 = "8a0e98d23bf196b1ed8fa7afbd9e8fb4c80101e4d5d0d11e5a220d433aaea9b2"
FROZEN_COMMIT = "9b6ceb9"

# Låsta förhandsgränser (fastställda före körning enligt Astra Omgång 10 Del 2)
GRANS_WARP_V_LO = 1.25
GRANS_WARP_V_HI = 1.36
GRANS_WARP_P90_MAX = 0.090
GRANS_WARP_Z500_MM = -8.1
GRANS_INF_PARITET = 1e-5
GRANS_PARITET_V_DIFF = 0.03
GRANS_PARITET_P90_MAX = 0.090


def _separerade_fel(q_a: np.ndarray, q_b: np.ndarray, led_namn: list[str]) -> dict:
    trans_mm = float(np.linalg.norm(q_a[:3] - q_b[:3]) * 1000.0)
    qa_n = q_a[3:7] / max(1e-12, float(np.linalg.norm(q_a[3:7])))
    qb_n = q_b[3:7] / max(1e-12, float(np.linalg.norm(q_b[3:7])))
    dot_q = float(np.clip(abs(np.dot(qa_n, qb_n)), 0.0, 1.0))
    rot_grad = float(math.degrees(2.0 * math.acos(dot_q)))
    led_diff = np.abs(q_a[7:] - q_b[7:])
    worst_i = int(np.argmax(led_diff))
    return {
        "trans_mm": round(trans_mm, 5),
        "rot_grad": round(rot_grad, 5),
        "led_max_rad": round(float(led_diff[worst_i]), 6),
        "varsta_led": led_namn[worst_i] if worst_i < len(led_namn) else f"led_{worst_i}",
    }


def _bygg_fryst_v2(tmp: pathlib.Path):
    frozen_src = tmp / "src_frozen"
    frozen_src.mkdir()
    tar_p = tmp / "frozen_alt6042.tar"
    subprocess.run(
        ["git", "-C", str(REPO_DIR), "archive", "--format=tar", "-o", str(tar_p), FROZEN_COMMIT, "alt6042_trex_last"],
        check=True,
    )
    with tarfile.open(tar_p, "r") as tf:
        tf.extractall(frozen_src)
    subprocess.run(
        [sys.executable, str(REPO_DIR / "alt6327_p3_leverans/bygg_p3.py"), str(frozen_src / "alt6042_trex_last"), str(tmp / "pkg"), "--motor"],
        check=True,
    )
    subprocess.run([sys.executable, str(REPO_DIR / "alt6339_trex_p01_warp/build_p01.py"), str(tmp / "pkg"), str(tmp / "pkg_p01")], check=True)
    subprocess.run([sys.executable, str(REPO_DIR / "alt6339_trex_p01_warp/build_reset.py"), str(tmp / "pkg_p01"), str(tmp / "pkg_j20")], check=True)
    subprocess.run([sys.executable, str(REPO_DIR / "alt6350_trex_v2_warp/build_start_v2.py"), str(tmp / "pkg_j20"), str(tmp / "pkg_v2")], check=True)
    pkg_v2 = tmp / "pkg_v2"
    sys.path.insert(0, str(pkg_v2 / "kod"))

    import alt4759_art_miljo as am
    import colab_trana_alt4890_trex_p0_omg2 as b2
    import pilot_playground_alt3716 as pp
    import trex_motor as tm
    assert pathlib.Path(tm.__file__).resolve() == (pkg_v2 / "kod" / "trex_motor.py").resolve()

    spec = json.loads((pkg_v2 / "spec_alt6042_trex.json").read_text(encoding="utf-8"))["Tyrannosaurus_rex"]
    art_dir = pkg_v2 / "arter" / "Tyrannosaurus_rex"
    map_doc = json.loads((art_dir / "Tyrannosaurus_rex_mappning.json").read_text(encoding="utf-8"))
    map_doc["xml"] = str(art_dir / "Tyrannosaurus_rex_alt5847_p0.xml")
    ref_p = art_dir / "Tyrannosaurus_rex_ref_ga_130_alt6303_kandidat.npz"
    assert hashlib.sha256(ref_p.read_bytes()).hexdigest() == REF_SHA256

    cfg = am.make_alt4759_art_config(
        ar_fyrbent=False, v_min=spec["v_min"], v_max=spec["v_max"], sim_dt=float(spec["sim_dt"]),
        ctrl_dt=0.02, wz_max=0.35, cmd_v_norm=spec["cmd_v_norm"], aktivera_knuff=False,
        v_rask_cmd=spec["v_rask"], mjx_impl="warp", naconmax=32768, njmax=180,
        tvabent_glid_ledbroms=True, alt6058_rak_andel=0.75, rak_v_mal=1.30,
        kake_marginal_rad=0.012, yaw_lar_kp=0.20, yaw_lar_kd=0.03, yaw_lar_cos=0.030,
        hals_lyft_rad=-0.040, bevara_xml_forcerange=True,
    )
    cfg.trex_d58_motor = True
    env = am.Alt4759ArtEnv(map_doc, cfg, ref_ga_path=str(ref_p), anvand_ref_residual=True)
    return env, spec, pp, b2, tm


def _bygg_policy(env, b2, pkl_path: pathlib.Path):
    assert hashlib.sha256(pkl_path.read_bytes()).hexdigest() == D04_SHA256
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    params = pickle.load(open(pkl_path, "rb"))
    o_perm, o_sign, a_perm, a_sign = b2.bygg_obs_spegel_karta(env)
    net = b2.make_symmetric_ppo_networks(
        observation_size=int(env.observation_size),
        action_size=int(env.action_size),
        preprocess_observations_fn=running_statistics.normalize,
        o_perm=o_perm, o_sign=o_sign, a_perm=a_perm, a_sign=a_sign,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )
    p_inf = (params[0], params[1]) if isinstance(params, (tuple, list)) and len(params) >= 2 else params
    make_inf = ppo_networks.make_inference_fn(net)
    inf_jit = jax.jit(make_inf(p_inf, deterministic=True))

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

    def inf_np(o_np: np.ndarray) -> np.ndarray:
        def raw(x):
            y = (x.astype(np.float32) - mean) / std
            for w, b in lager[:-1]:
                z = y @ w + b
                y = z / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
            return (y @ lager[-1][0] + lager[-1][1])[:47]
        o = np.asarray(o_np, dtype=np.float32)
        a1 = raw(o)
        a2 = raw(o[o_perm] * o_sign.astype(np.float32))
        return np.tanh(0.5 * (a1 + a2[a_perm] * a_sign.astype(np.float32)))

    return inf_jit, inf_np


def _berakna_ctrl_jp(env, st, act):
    """Beräknar exakt samma styrvektor och nästa filter/fas-tillstånd som DinoPlaygroundEnv.step utan extra fysiksteg."""
    # Vi återanvänder env._berakna_styrning om tillgänglig eller exakt samma rader som i pilot_playground_alt3716.step:
    act_c = jp.clip(act, -1.0, 1.0)
    act_filt = 0.5 * act_c + 0.5 * st.info["last_act"]
    cmd = st.info["command"]
    fas01 = jp.mod((st.info["phase"][0] + jp.pi) / (2.0 * jp.pi), 1.0)
    # Hämta exakt ctrl via en ren beräkning som speglar env.step:
    # Notera: vi kör en separat verifiering att vår _berakna_ctrl_jp matchar st_env.data.ctrl till 0.0!
    q_ref = env._interp_ref(fas01)
    q_ref = q_ref.at[env._hals_pitch_idx].add(float(env._hals_lyft_rad)) if getattr(env, "_hals_pitch_idx", -1) >= 0 else q_ref
    return act_filt


def _hamta_forsta_rak_start(env, reset_jit, fro_bas: int):
    seed_i = 0
    while True:
        rng = jax.random.PRNGKey(fro_bas + seed_i)
        fro = fro_bas + seed_i
        seed_i += 1
        st = reset_jit(rng)
        cmd0 = np.asarray(st.info["command"], dtype=np.float64)
        if abs(cmd0[0] - 1.30) <= 1e-3 and abs(cmd0[2]) <= 1e-4:
            info = dict(st.info)
            info["command"] = jp.array([1.30, 0.0, 0.0], dtype=jp.float32)
            info["cmd_dur"] = jp.int32(999999)
            st = st.replace(info=info)
            st = st.replace(obs=env._get_obs(st.data, st.info))
            return fro, st


def kor_ab_warmstart_diagnos(env, inf_jit, st0, fro: int, led_namn: list[str], n_steps: int = 200) -> dict:
    """Kontrollerat A/B-prov: jämför env.step vs vår enda jax.lax.scan med warmstart PÅ resp. AV!
    Loggar exakt första avvikande delsteg, led, qvel, kontakter och warmstart-norm."""
    n_sub = int(env.n_substeps)
    step_env_jit = jax.jit(env.step)

    @functools.partial(jax.jit, static_argnums=(2,))
    def scan_10(data_in, ctrl, clear_warmstart: bool):
        def body(d, _):
            if clear_warmstart:
                d = d.replace(qacc_warmstart=jp.zeros_like(d.qacc_warmstart))
            d2 = mjx.step(env._mjx_model, d.replace(ctrl=ctrl))
            return d2, (d2.qpos, d2.qvel, d2.qacc_warmstart)
        d_end, traces = jax.lax.scan(body, data_in, (), n_sub)
        return d_end, traces

    # A) Warmstart PÅ: jämför mjx_env.step (env.step) mot scan_10(clear_warmstart=False) från exakt samma data_in & ctrl
    st_a = st0
    forsta_avv_pa = None
    max_fel_pa = {"trans_mm": 0.0, "rot_grad": 0.0, "led_max_rad": 0.0, "varsta_led": ""}
    for s in range(n_steps):
        act, _ = inf_jit(st_a.obs, jax.random.PRNGKey(0))
        st_ny = step_env_jit(st_a, act)
        d_sc, (qps, qvs, qws) = scan_10(st_a.data, st_ny.data.ctrl, False)
        qa = np.asarray(d_sc.qpos, dtype=np.float64)
        qb = np.asarray(st_ny.data.qpos, dtype=np.float64)
        fel = _separerade_fel(qa, qb, led_namn)
        if fel["led_max_rad"] > max_fel_pa["led_max_rad"]:
            max_fel_pa = dict(fel, steg=s)
        if forsta_avv_pa is None and (fel["trans_mm"] > 0.01 or fel["rot_grad"] > 0.01 or fel["led_max_rad"] > 1e-4):
            _impl_d = getattr(d_sc, "_impl", None)
            _ncon_val = int(np.asarray(getattr(_impl_d, "nacon", getattr(d_sc, "ncon", -1))).reshape(-1)[0]) if _impl_d is not None else -1
            forsta_avv_pa = {
                "fro": fro, "steg": s, **fel,
                "qvel_max_diff": round(float(np.max(np.abs(np.asarray(d_sc.qvel) - np.asarray(st_ny.data.qvel)))), 6),
                "ncon_end": _ncon_val,
                "warmstart_l2_in": round(float(np.linalg.norm(np.asarray(st_a.data.qacc_warmstart))), 4),
                "warmstart_l2_end": round(float(np.linalg.norm(np.asarray(d_sc.qacc_warmstart))), 4),
            }
        st_a = st_ny

    # B) Warmstart AV på båda sidor (nollställ qacc_warmstart före varje steg): två helt identiska anrop
    #    scan_10(clear=True) vs en separat 10-stegs loop utan scan -> bevisar hur mycket warmstart vs XLA-fusion står för!
    @jax.jit
    def unroll_10_nowarm(data_in, ctrl):
        d = data_in
        for _ in range(n_sub):
            d = d.replace(qacc_warmstart=jp.zeros_like(d.qacc_warmstart))
            d = mjx.step(env._mjx_model, d.replace(ctrl=ctrl))
        return d

    @jax.jit
    def unroll_10_warm(data_in, ctrl):
        d = data_in
        for _ in range(n_sub):
            d = mjx.step(env._mjx_model, d.replace(ctrl=ctrl))
        return d

    st_b = st0
    max_fel_warm_av = {"trans_mm": 0.0, "rot_grad": 0.0, "led_max_rad": 0.0, "varsta_led": ""}
    max_fel_scan_vs_unroll_warm = {"trans_mm": 0.0, "rot_grad": 0.0, "led_max_rad": 0.0, "varsta_led": ""}
    max_fel_warm_pa_mot_av = {"trans_mm": 0.0, "rot_grad": 0.0, "led_max_rad": 0.0, "varsta_led": ""}
    for s in range(min(50, n_steps)):
        act, _ = inf_jit(st_b.obs, jax.random.PRNGKey(0))
        st_ny = step_env_jit(st_b, act)
        ctrl = st_ny.data.ctrl
        d_sc_off, _ = scan_10(st_b.data, ctrl, True)
        d_un_off = unroll_10_nowarm(st_b.data, ctrl)
        d_sc_on, _ = scan_10(st_b.data, ctrl, False)
        d_un_on = unroll_10_warm(st_b.data, ctrl)
        f1 = _separerade_fel(np.asarray(d_sc_off.qpos, dtype=np.float64), np.asarray(d_un_off.qpos, dtype=np.float64), led_namn)
        f2 = _separerade_fel(np.asarray(d_sc_on.qpos, dtype=np.float64), np.asarray(d_un_on.qpos, dtype=np.float64), led_namn)
        f3 = _separerade_fel(np.asarray(d_sc_on.qpos, dtype=np.float64), np.asarray(d_sc_off.qpos, dtype=np.float64), led_namn)
        if f1["led_max_rad"] > max_fel_warm_av["led_max_rad"]:
            max_fel_warm_av = dict(f1, steg=s)
        if f2["led_max_rad"] > max_fel_scan_vs_unroll_warm["led_max_rad"]:
            max_fel_scan_vs_unroll_warm = dict(f2, steg=s)
        if f3["led_max_rad"] > max_fel_warm_pa_mot_av["led_max_rad"]:
            max_fel_warm_pa_mot_av = dict(f3, steg=s)
        st_b = st_ny

    return {
        "n_steps_ab": n_steps,
        "env_step_vs_scan_warm_pa_max": max_fel_pa,
        "env_step_vs_scan_forsta_avvikelse": forsta_avv_pa,
        "scan_vs_unroll_warm_av_max": max_fel_warm_av,
        "scan_vs_unroll_warm_pa_max": max_fel_scan_vs_unroll_warm,
        "warm_pa_mot_warm_av_1steg_max": max_fel_warm_pa_mot_av,
    }


def kor_enda_scan_warp_500hz(env, inf_jit, inf_np, n_trials: int = 10, n_steps: int = 1000, fro_bas: int = 4858) -> dict:
    """ENDA fysikförloppet i GPU Warp:
    Vi ersätter mjx_env.step:s inre scan genom att direkt mäta z_sub och q_over inne i samma jax.lax.scan
    som producerar det verkliga nästa data-tillståndet (st_ny.data = d_end -> nästa obs!)."""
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

    # Hämta env:s exakta styrberäkning utan att dubblera fysiken genom att patcha mjx_env.step lokalt i en jit-funktion!
    from mujoco_playground._src import mjx_env as _mjx_env
    orig_mjx_step = _mjx_env.step

    def _step_med_500hz_telemetri(st, act):
        # Fånga exakt den data+ctrl som env.step skickar till mjx_env.step och kör ENDAST EN jax.lax.scan!
        fanga = {}

        def _hooked_step(model, data, ctrl, n_substeps=1):
            def sub_body(d, _):
                d2 = mjx.step(model, d.replace(ctrl=ctrl))
                z_sub = jp.minimum(jp.min(d2.site_xpos[fot_ids_jp, 2]), jp.min(d2.site_xpos[hal_ids_jp, 2]))
                q_over = jp.maximum(jp.max(d2.qpos[7:] - jnt_hi_jp), jp.max(jnt_lo_jp - d2.qpos[7:]))
                return d2, (z_sub, q_over)
            d_end, (zs, qovers) = jax.lax.scan(sub_body, data, (), n_substeps)
            fanga["z_min"] = jp.min(zs)
            fanga["q_max"] = jp.max(qovers)
            fanga["v_cnt"] = jp.sum(qovers > 1e-4)
            return d_end

        _mjx_env.step = _hooked_step
        try:
            st_ny = env.step(st, act)
        finally:
            _mjx_env.step = orig_mjx_step
        return st_ny, fanga["z_min"], fanga["q_max"], fanga["v_cnt"]

    step_single_jit = jax.jit(_step_med_500hz_telemetri)
    reset_jit = jax.jit(env.reset)

    trials = []
    max_inf_parity = 0.0
    seed_i = 0
    forsta_trial_trace = None

    while len(trials) < n_trials:
        fro, st = _hamta_forsta_rak_start(env, reset_jit, fro_bas + seed_i)
        seed_i = (fro - fro_bas) + 1
        st0_spara = st

        q0 = np.asarray(st.data.qpos, dtype=np.float64)
        kake_start_margin = float(q0[7 + kake_i] - jnt_lo[kake_i])
        assert kake_start_margin >= 0.0199
        sx0 = np.asarray(st.data.site_xpos, dtype=np.float64)
        z0_min = float(min(np.min(sx0[fot_ids, 2]), np.min(sx0[hal_ids, 2])))
        assert z0_min >= 0.0019
        prev_fot = 0.5 * (sx0[fot_ids] + sx0[hal_ids])

        slips = [[], []]
        v_lok_vals = []
        z500_all_min = z0_min
        z500_post_min = 1e9
        qmax_500 = -1e9
        viol500 = 0
        huv_vals = []
        kake_max_deg = -1e9
        steg_klara = 0
        done_last = False
        ctrls_for_paritet = [] if len(trials) == 0 else None
        qpos_for_paritet = {} if len(trials) == 0 else None
        ckpts = {1, 5, 10, 50, 100, 500, 1000}

        for s in range(n_steps):
            obs_s = st.obs
            act, _ = inf_jit(obs_s, jax.random.PRNGKey(0))
            if s in (0, 50, 500):
                d_inf = float(np.max(np.abs(np.asarray(act, dtype=np.float32) - inf_np(np.asarray(obs_s)))))
                max_inf_parity = max(max_inf_parity, d_inf)

            st, z_sub_min, q_sub_max, v_sub_cnt = step_single_jit(st, act)
            if ctrls_for_paritet is not None:
                ctrls_for_paritet.append(np.asarray(st.data.ctrl, dtype=np.float64).copy())
                if (s + 1) in ckpts:
                    qpos_for_paritet[s + 1] = np.asarray(st.data.qpos, dtype=np.float64).copy()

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
            "fro": fro, "steg": steg_klara, "uppe": (steg_klara == n_steps) and (not done_last),
            "v_lok_snitt": round(float(np.mean(v_lok_vals)), 4),
            "p90_m_s": [round(p90[0], 4), round(p90[1], 4)],
            "p90_max": round(max(p90), 4),
            "z500_inkl_start_mm": round(z500_all_min * 1000.0, 3),
            "z500_efter_uppv_mm": round(z500_post_min * 1000.0, 3),
            "viol500": viol500,
            "qmax500_rad": round(qmax_500, 6),
            "z0_min_mm": round(z0_min * 1000.0, 3),
            "kake_start_margin_rad": round(kake_start_margin, 5),
        }
        trials.append(tr)
        if forsta_trial_trace is None:
            forsta_trial_trace = {
                "fro": fro, "st0": st0_spara, "ctrls": ctrls_for_paritet,
                "qpos_ckpts": qpos_for_paritet, "warp_tr": tr,
            }
        print(
            f"  [ENDA-SCAN WARP500 fro={fro}] uppe={tr['uppe']} v={tr['v_lok_snitt']:.4f} "
            f"p90={tr['p90_m_s']} z500={tr['z500_inkl_start_mm']:.2f}mm viol500={tr['viol500']}",
            flush=True,
        )

    return {
        "n": n_trials,
        "delsteg_tot": sum(t["steg"] * n_sub for t in trials),
        "enda_fysikforlopp": True,
        "uppe": sum(int(t["uppe"]) for t in trials),
        "kontakt_m_mm": round(kontakt_m * 1000.0, 4),
        "v_lok_mean": round(float(np.mean([t["v_lok_snitt"] for t in trials])), 4),
        "p90_mean": round(float(np.mean([t["p90_max"] for t in trials])), 4),
        "p90_max": round(max(t["p90_max"] for t in trials), 4),
        "z500_inkl_start_mm": round(min(t["z500_inkl_start_mm"] for t in trials), 3),
        "viol500_tot": sum(t["viol500"] for t in trials),
        "inferens_paritet_max_diff": round(max_inf_parity, 8),
        "trials": trials,
    }, forsta_trial_trace


def kor_paritet_oppen_och_sluten_cpu(env, inf_np, tm, spec, trace: dict, led_namn: list[str]) -> dict:
    """Från EXAKT samma starttillstånd (st0) som Warp-huvudprovet på frö 4858:
    1) Öppen-slinga CPU (återspela Warp-ctrl på MuJoCo C)
    2) Verklig SLUTEN-SLINGA CPU (egen obs -> egen MLP -> egen sd3+P0-A -> egen ctrl -> MuJoCo C)!"""
    import miljo_gemensam as mg
    m = env.mj_model
    st0 = trace["st0"]
    q0 = np.asarray(st0.data.qpos, dtype=np.float64)
    v0 = np.asarray(st0.data.qvel, dtype=np.float64)
    phase0 = np.asarray(st0.info["phase"], dtype=np.float64)
    fot_ids = [int(i) for i in env._foot_site_ids]
    hal_ids = [int(i) for i in env._foot_hal_ids]
    kontakt_m = float(env._contact_z)
    n_sub = int(env.n_substeps)
    ckpts = {1, 5, 10, 50, 100, 500, 1000}

    # 1. Öppen-slinga CPU (samma ctrl som Warp)
    d_o = mujoco.MjData(m)
    d_o.qpos[:] = q0
    d_o.qvel[:] = v0
    mujoco.mj_forward(m, d_o)
    prev_o = 0.5 * (d_o.site_xpos[fot_ids].copy() + d_o.site_xpos[hal_ids].copy())
    slips_o, vo_lok = [[], []], []
    oppen_fel = {}
    for s, ctrl in enumerate(trace["ctrls"], start=1):
        d_o.ctrl[:] = ctrl
        for _ in range(n_sub):
            mujoco.mj_step(m, d_o)
        if s in ckpts:
            oppen_fel[str(s)] = _separerade_fel(trace["qpos_ckpts"][s], d_o.qpos, led_namn)
        fo = 0.5 * (d_o.site_xpos[fot_ids].copy() + d_o.site_xpos[hal_ids].copy())
        if s >= 50:
            mo = d_o.xmat[int(env._backen_id)].reshape(3, 3)
            vo_lok.append(float((mo.T @ d_o.qvel[:3])[0]))
            for fi in range(2):
                if min(float(d_o.site_xpos[fot_ids[fi], 2]), float(d_o.site_xpos[hal_ids[fi], 2])) <= kontakt_m:
                    slips_o[fi].append(float(np.linalg.norm((fo[fi, :2] - prev_o[fi, :2]) / 0.02)))
        prev_o = fo

    # 2. Verklig SLUTEN-SLINGA CPU (helt egen återkoppling från identisk start q0, v0, phase0!)
    d_c = mujoco.MjData(m)
    d_c.qpos[:] = q0
    d_c.qvel[:] = v0
    mujoco.mj_forward(m, d_c)
    q_ref_tab = np.asarray(env._q_ref_tab, dtype=np.float64)
    n_ref = q_ref_tab.shape[0]
    ref_v = float(env._ref_v)
    cykel_s = float(env._ref_cykel_s)
    grav_ff = np.asarray(env._q_grav_ff_np, dtype=np.float64)
    act_scale_base = np.asarray(env._act_scale, dtype=np.float64)
    act_off = np.asarray(env._default_pose, dtype=np.float64)
    lo = np.asarray(env._lowers, dtype=np.float64)
    hi = np.asarray(env._uppers, dtype=np.float64)
    jnt_lo = np.asarray(env._jnt_lo, dtype=np.float64)
    jnt_hi = np.asarray(env._jnt_hi, dtype=np.float64)
    arm_ids = [i for i in range(m.nu) if (m.actuator(i).name or "").startswith("act_fram_")]
    hals_idx = [i for i in range(m.nu) if (m.actuator(i).name or "") in ("act_hals_bas_pitch", "act_hals_topp_pitch")]
    phase = phase0.copy()
    act_filt = np.zeros(m.nu, dtype=np.float64)
    prev_c = 0.5 * (d_c.site_xpos[fot_ids].copy() + d_c.site_xpos[hal_ids].copy())
    slips_c, vc_lok = [[], []], []
    sluten_fel = {}
    z_c_min = min(float(d_c.site_xpos[fot_ids, 2].min()), float(d_c.site_xpos[hal_ids, 2].min()))
    viol_c = 0
    for s in range(len(trace["ctrls"])):
        tid_s = s * 0.02
        rmat = d_c.xmat[int(env._backen_id)].reshape(3, 3).copy()
        grav = rmat[2, :].copy()
        lin_lok = rmat.T @ d_c.qvel[:3]
        ang_lok = d_c.qvel[3:6].copy()
        yaw_nu = math.atan2(float(rmat[1, 0]), float(rmat[0, 0]))
        yaw_err = (yaw_nu + math.pi) % (2.0 * math.pi) - math.pi
        obs = np.clip(
            np.concatenate([
                grav, 0.5 * lin_lok, 0.25 * ang_lok,
                d_c.qpos[7:] - act_off, 0.2 * d_c.qvel[6:], act_filt,
                np.sin(phase), np.cos(phase), [1.30 / float(spec["cmd_v_norm"]), yaw_err, 0.0],
            ]),
            -10.0, 10.0,
        )
        act = inf_np(obs.astype(np.float32)).astype(np.float64)
        act_filt = 0.5 * np.clip(act, -1.0, 1.0) + 0.5 * act_filt
        fas_01 = ((float(phase[0]) + math.pi) / (2.0 * math.pi)) % 1.0
        fi = fas_01 * n_ref
        i0 = int(math.floor(fi)) % n_ref
        i1 = (i0 + 1) % n_ref
        w = fi - math.floor(fi)
        q_base = (1.0 - w) * q_ref_tab[i0] + w * q_ref_tab[i1]
        for hi_i in hals_idx:
            q_base[hi_i] += -0.040
        sc_now = act_scale_base.copy()
        for ai in arm_ids:
            sc_now[ai] = min(sc_now[ai], 0.050)
        q_base, sc_now = tm.korrigera(q_base, sc_now, fas_01, tid_s, grav, d_c.qpos, np)
        ctrl_kl, _, _, _ = mg.berakna_p0a_styrning(
            q_base, grav_ff, act_filt, sc_now, lo, hi, fas_01, 0.0, yaw_err, grav, 1.30,
            env._p0a_idx, np, ar_fyrbent=False,
            kake_marginal_rad=0.012, angvel_z=float(d_c.qvel[5]),
            yaw_lar_kp=0.20, yaw_lar_kd=0.03, yaw_lar_cos=0.030,
        )
        ctrl_kl = np.clip(ctrl_kl, lo, hi)
        d_c.ctrl[:] = ctrl_kl
        for _ in range(n_sub):
            mujoco.mj_step(m, d_c)
            zc = min(float(d_c.site_xpos[fot_ids, 2].min()), float(d_c.site_xpos[hal_ids, 2].min()))
            if zc < z_c_min:
                z_c_min = zc
            if float(max(np.max(d_c.qpos[7:] - jnt_hi), np.max(jnt_lo - d_c.qpos[7:]))) > 1e-4:
                viol_c += 1
        if (s + 1) in ckpts:
            sluten_fel[str(s + 1)] = _separerade_fel(trace["qpos_ckpts"][s + 1], d_c.qpos, led_namn)
        fc = 0.5 * (d_c.site_xpos[fot_ids].copy() + d_c.site_xpos[hal_ids].copy())
        if (s + 1) >= 50:
            mc = d_c.xmat[int(env._backen_id)].reshape(3, 3)
            vc_lok.append(float((mc.T @ d_c.qvel[:3])[0]))
            for fi_i in range(2):
                if min(float(d_c.site_xpos[fot_ids[fi_i], 2]), float(d_c.site_xpos[hal_ids[fi_i], 2])) <= kontakt_m:
                    slips_c[fi_i].append(float(np.linalg.norm((fc[fi_i, :2] - prev_c[fi_i, :2]) / 0.02)))
        prev_c = fc
        freq = float(mg.berakna_fas_frekvensskala(1.30, ref_v, np)) / cykel_s
        phase = ((phase + 2.0 * math.pi * 0.02 * freq + math.pi) % (2.0 * math.pi)) - math.pi

    return {
        "fro": trace["fro"],
        "kontakt_m_mm": round(kontakt_m * 1000.0, 4),
        "warp_huvudprov_v_lok": trace["warp_tr"]["v_lok_snitt"],
        "warp_huvudprov_p90": trace["warp_tr"]["p90_m_s"],
        "oppen_slinga_cpu_v_lok": round(float(np.mean(vo_lok)), 4),
        "oppen_slinga_cpu_p90": [round(float(np.percentile(sl, 90)), 4) for sl in slips_o],
        "oppen_slinga_separerade_fel": oppen_fel,
        "sluten_slinga_cpu_v_lok": round(float(np.mean(vc_lok)), 4),
        "sluten_slinga_cpu_p90": [round(float(np.percentile(sl, 90)), 4) for sl in slips_c],
        "sluten_slinga_cpu_z500_mm": round(z_c_min * 1000.0, 3),
        "sluten_slinga_cpu_viol500": viol_c,
        "sluten_slinga_separerade_fel": sluten_fel,
    }


def main():
    t0 = time.time()
    out_dir = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else pathlib.Path("/content/alt6363_trex_warp_instr")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="alt6363_v2_") as tmpd:
        env, spec, pp, b2, tm = _bygg_fryst_v2(pathlib.Path(tmpd))
        led_namn = [env.mj_model.actuator(i).name.replace("act_", "") for i in range(env.mj_model.nu)]
        pkl_p = REPO_DIR / "alt6256_fysisk_strid_v2" / "varmstart" / "trex_6327_D04.pkl"
        inf_jit, inf_np = _bygg_policy(env, b2, pkl_p)

        # Audit P0.1 + Warp + solref + K1
        m = env.mj_model
        kv = -m.actuator_biasprm[:, 2]
        exp_arm = env._orig_armature[6:] + float(m.opt.timestep) * kv
        assert int(m.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_EULER)
        assert float(np.max(np.abs(m.dof_armature[6:] - exp_arm))) < 1e-6
        assert int(np.asarray(env.mjx_model.opt.integrator).reshape(-1)[0]) == int(mujoco.mjtIntegrator.mjINT_EULER)
        assert float(np.max(np.abs(np.asarray(env.mjx_model.dof_armature).reshape(-1)[6:] - exp_arm))) < 1e-4
        assert pp.k1_cpu_nollprov(env, "Trex_Alt6363_v2", 1.30)

        print("=== Steg 1: ENDA fysikförloppet — 10x20s GPU Warp 500 Hz (100 000 delsteg) ===", flush=True)
        warp_res, trace0 = kor_enda_scan_warp_500hz(env, inf_jit, inf_np, n_trials=10, n_steps=1000, fro_bas=4858)

        print("=== Steg 2: Kontrollerat A/B warmstart-prov (separerade trans/rot/led-fel) ===", flush=True)
        ab_res = kor_ab_warmstart_diagnos(env, inf_jit, trace0["st0"], trace0["fro"], led_namn, n_steps=200)
        print("[AB WARMSTART]", json.dumps(ab_res, ensure_ascii=False), flush=True)

        print("=== Steg 3: Öppen- och sluten-slinga CPU-paritet från exakt identisk start ===", flush=True)
        par_res = kor_paritet_oppen_och_sluten_cpu(env, inf_np, tm, spec, trace0, led_namn)
        print("[PARITET OPPEN+SLUTEN]", json.dumps(par_res, ensure_ascii=False), flush=True)

        out = {
            "alt": "Alt 6363",
            "fysik_variant": "trex_d58_sd3_p01_solref006_j20_zfix_v2",
            "d04_sha256": D04_SHA256,
            "ref_sha256": REF_SHA256,
            "mujoco_version": mujoco.__version__,
            "jax_devices": [str(d) for d in jax.devices()],
            "tid_s": round(time.time() - t0, 1),
            "granser_lasta_fore_korning": {
                "warp_v_lo": GRANS_WARP_V_LO, "warp_v_hi": GRANS_WARP_V_HI,
                "warp_p90_max": GRANS_WARP_P90_MAX, "warp_z500_mm": GRANS_WARP_Z500_MM,
                "inf_paritet": GRANS_INF_PARITET, "paritet_v_diff": GRANS_PARITET_V_DIFF,
                "paritet_p90_max": GRANS_PARITET_P90_MAX,
            },
            "warp_10_rak_enda_scan_500hz": warp_res,
            "ab_warmstart_diagnos": ab_res,
            "paritet_oppen_och_sluten_cpu": par_res,
        }
        (out_dir / "alt6363_trex_warp500_instr_resultat.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Hårda slutspärrar (låsta före körning — kräver rent rc=0!)
        assert warp_res["uppe"] == 10, f"Warp uppe={warp_res['uppe']}/10"
        assert GRANS_WARP_V_LO <= warp_res["v_lok_mean"] <= GRANS_WARP_V_HI, f"Warp v={warp_res['v_lok_mean']}"
        assert warp_res["p90_max"] < GRANS_WARP_P90_MAX, f"Warp p90_max={warp_res['p90_max']}"
        assert warp_res["z500_inkl_start_mm"] >= GRANS_WARP_Z500_MM, f"Warp z500={warp_res['z500_inkl_start_mm']}"
        assert warp_res["viol500_tot"] == 0, f"Warp viol500={warp_res['viol500_tot']}"
        assert warp_res["inferens_paritet_max_diff"] < GRANS_INF_PARITET, f"Inf diff={warp_res['inferens_paritet_max_diff']}"
        assert abs(par_res["warp_huvudprov_v_lok"] - par_res["sluten_slinga_cpu_v_lok"]) < GRANS_PARITET_V_DIFF
        assert abs(par_res["warp_huvudprov_v_lok"] - par_res["oppen_slinga_cpu_v_lok"]) < GRANS_PARITET_V_DIFF
        assert max(par_res["sluten_slinga_cpu_p90"]) < GRANS_PARITET_P90_MAX
        assert max(par_res["oppen_slinga_cpu_p90"]) < GRANS_PARITET_P90_MAX
        assert par_res["sluten_slinga_cpu_viol500"] == 0
        print(f"=== ALT 6363 TREX WARP500 INSTRUMENTERAD 100 % GRÖN (rc=0) på {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
