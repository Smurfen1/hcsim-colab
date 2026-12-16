#!/usr/bin/env python3
"""Alt 4964 (Rorelser): Colab L4-tränare och förregistrerad 500 Hz MuJoCo C-slutgrind för
Tyrannosaurus rex:
  --lage strid   : Fysiskt utfall, bett (0..40°), spegelsymmetrisk slit-skakning & 7-tons knuffparering
                   (obs_dim=120, förlustfri varmstart från gröna Alt 4890 ckpt0).
  --lage res_sig : Resa sig upp från låg vila och fullt sidoläge (±65° V/H) till stadig balans + sömlös
                   överlämning till Alt 4950-gångpolicyn (obs_dim=115, exakt V/H-spegelsymmetri).

Kör ALDRIG på lokal RTX 5080 — enbart CPU-torrprov (--torrprov) lokalt eller drive-fri Google Colab L4!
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
sys.path.insert(0, DIR)
_VERK_LOKAL = "/home/hakan/sandbox/pi-rorelser/n10/varelser-ue/verktyg/trex_traningslager_alt3471"
if os.path.isdir(_VERK_LOKAL):
    sys.path.insert(1, _VERK_LOKAL)

import alt4964_trex_strid_och_res_sig as a4964
import colab_trana_alt4858_trex_p0 as sym_p0
from miljo_gemensam import berakna_fas_frekvensskala, berakna_p0a_styrning, interpolera_q_ref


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


def utvardera_strid_alt4964(env: a4964.Alt4964TrexStridEnv, infer_fn) -> dict:
    """Kör samtliga förregistrerade maskingrinder G_STRID_1..4 i deterministisk 500 Hz MuJoCo C.

    Alt 5227 (Astras P0.1–P0.7): använder exakt samma delade funktioner berakna_strid_obs_130()
    och berakna_strid_styrning_alt5227() som MJX-träningen (< 1e-6 observationsavvikelse),
    behåller alla förregistrerade gränser i ALT4964_GRINDER["strid"] helt oförändrade och
    loggar dessutom bäckrelativ skakkorrelation samt flygfasandel.
    """
    g = a4964.ALT4964_GRINDER["strid"]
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
    dt = float(env.dt)
    substeps = int(env.n_substeps)
    n_steg = int(round(g["tid_s"] / dt))
    cmd_v_norm = float(getattr(env, "_cmd_v_norm", getattr(env._config, "cmd_v_norm", 1.60)))

    # 10 symmetriska stridsscenarier (5 vänster / 5 höger mål i höjd 1,40–2,70 m)
    scenarier = [
        (2.4, +0.9, 1.55, +1.0), (2.4, -0.9, 1.55, -1.0),
        (2.8, +0.5, 2.00, +1.0), (2.8, -0.5, 2.00, -1.0),
        (1.8, +1.1, 2.45, +1.0), (1.8, -1.1, 2.45, -1.0),
        (3.2, +0.2, 1.80, +1.0), (3.2, -0.2, 1.80, -1.0),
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
        mujoco.mj_forward(m, d)
        p_nos0 = d.site_xpos[env._huvud_id].copy()
        mal_pos = np.array([p_nos0[0] + dx0, p_nos0[1] + dy0, z_mal], dtype=np.float64)
        mal_vel = np.zeros(3, dtype=np.float64)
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
        min_kake_bett = 1e9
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
            v_cmd, wz_cmd, d_nos_lok, dist_nos = a4964.berakna_strid_kommand(mal_pos, p_nos, p_pel, mat, np)
            v_nos_w = (p_nos - prev_nos) / dt if s > 0 else np.zeros(3, dtype=np.float64)
            v_rel_lok = mat.T @ (mal_vel - v_nos_w)
            q_kake_now = float(d.qpos[7 + kake_i])

            obs130 = a4964.berakna_strid_obs_130(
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
                q_kake=q_kake_now,
                bett_tid=bett_tid,
                grepp_aktivt=grepp_aktivt,
                v_rel_lok=v_rel_lok,
                skak_quad=skak_quad,
                xp=np,
            )
            act, _ = infer_fn(jp.array(obs130), jax.random.PRNGKey(idx_p))
            last_act = 0.5 * np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0) + 0.5 * last_act

            fas_01 = ((fas[0] + math.pi) / (2.0 * math.pi)) % 1.0
            ctrl, w_walk, _ = a4964.berakna_strid_styrning_alt5227(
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
                dist_nos=float(dist_nos),
                grepp_aktivt=grepp_aktivt,
                xp=np,
            )
            d.ctrl[:] = np.clip(ctrl, lo, hi)

            if idx_p in knuff_prov and s in (250, 550, 800):
                d.qvel[1] += (0.95 if (s % 500 == 250) else -0.95)

            for _ in range(substeps):
                mujoco.mj_step(m, d)

            mat_n = d.xmat[env._backen_id].reshape(3, 3)
            p_nos_n = d.site_xpos[env._huvud_id].copy()
            p_pel_n = d.xpos[env._backen_id].copy()
            dist_n = float(np.linalg.norm(mal_pos - p_nos_n))
            q_kake = float(d.qpos[7 + kake_i])
            min_dist = min(min_dist, dist_n)
            if 0.85 < dist_n < 3.50:
                max_gap = max(max_gap, q_kake)
            if dist_n <= 0.85:
                min_kake_bett = min(min_kake_bett, q_kake)

            # Samma grepp-hysteres och bäckrelativ skakmätning som i MJX-träningen
            utanfor_steg = (utanfor_steg + 1) if dist_n > 1.05 else 0
            grepp_nu = (dist_n <= 0.85 and q_kake <= 0.12) or (grepp_aktivt > 0.5 and utanfor_steg < 10)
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
            if fz[0] >= env._contact_z and fz[1] >= env._contact_z:
                tot_flyg_steg += 1
            for fi in range(2):
                if fz[fi] < 0.025:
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
            and min_kake_bett <= g["max_klamd_kake_rad"]
            and skak_p80 >= g["min_skak_fart_m_s"]
            and glid_p90 <= g["max_stod_glid_p90_m_s"]
            and z_min >= g["min_fot_z_m"]
        )
        prov_res.append({
            "idx": idx_p, "uppratt": uppratt_steg == n_steg, "min_dist_m": round(min_dist, 3),
            "max_gap_rad": round(max_gap, 3), "min_kake_bett_rad": round(min_kake_bett, 3),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lage", choices=["strid", "res_sig"], required=True)
    ap.add_argument("--timesteps", type=int, default=11_796_480)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--num-evals", type=int, default=13)
    ap.add_argument("--lr", type=float, default=5.0e-5)
    ap.add_argument("--ent", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=5227)
    ap.add_argument("--alt-tag", type=str, default="Alt 5227")
    ap.add_argument("--warmstart-pkl", type=str, default="")
    ap.add_argument("--restore-value", action="store_true")
    ap.add_argument("--torrprov", action="store_true")
    args = ap.parse_args()

    xml_path = os.path.join(DIR, "Tyrannosaurus_alt4855_p0.xml")
    map_path = os.path.join(DIR, "Tyrannosaurus_mappning.json")
    ref_ga = os.path.join(DIR, "Tyrannosaurus_ref_ga_balanserad_alt4855.npz")
    if not os.path.isfile(xml_path):
        xml_path = "/home/hakan/varelser-arb/alt4855_p0_fysik_och_grind/Tyrannosaurus/Tyrannosaurus_alt4855_p0.xml"
        map_path = "/home/hakan/varelser-arb/alt4855_p0_fysik_och_grind/Tyrannosaurus/Tyrannosaurus_mappning.json"
        ref_ga = "/home/hakan/varelser-arb/alt4855_p0_fysik_och_grind/Tyrannosaurus/Tyrannosaurus_ref_ga_balanserad_alt4855.npz"

    map_doc = json.load(open(map_path, encoding="utf-8"))
    map_doc["xml"] = xml_path

    if args.lage == "strid":
        env = a4964.Alt4964TrexStridEnv(map_doc, a4964.make_alt4964_strid_config(strid_andel=1.0, aktivera_knuff=True), ref_ga_path=ref_ga)
        eval_env = a4964.Alt4964TrexStridEnv(map_doc, a4964.make_alt4964_strid_config(strid_andel=1.0, aktivera_knuff=False), ref_ga_path=ref_ga)
        o_perm, o_sign, a_perm, a_sign = a4964.bygg_obs_spegel_karta_130(env)
        ep_len = 1000
    else:
        env = a4964.Alt4964TrexResSigEnv(map_doc, a4964.make_alt4964_res_sig_config(svarighetsgrad=1.0), ref_ga_path=ref_ga)
        eval_env = a4964.Alt4964TrexResSigEnv(map_doc, a4964.make_alt4964_res_sig_config(svarighetsgrad=1.0), ref_ga_path=ref_ga)
        o_perm, o_sign, a_perm, a_sign = sym_p0.bygg_obs_spegel_karta(env)
        ep_len = 500

    make_networks = functools.partial(
        sym_p0.make_symmetric_ppo_networks,
        o_perm=o_perm, o_sign=o_sign, a_perm=a_perm, a_sign=a_sign,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )

    if args.torrprov:
        print(f"ALT4964_{args.lage.upper()}_COLAB_TORRPROV_OK | obs={env.observation_size} act={env.action_size}")
        return

    restore_params = None
    restore_value_fn = False
    snap_paths: list[tuple[str, str]] = []
    if args.lage == "strid" and args.warmstart_pkl:
        ws_p = args.warmstart_pkl if os.path.isabs(args.warmstart_pkl) else os.path.join(DIR, args.warmstart_pkl)
        with open(ws_p, "rb") as f:
            p_in = pickle.load(f)
        obs_in = int(p_in[0].mean.shape[0])
        p130 = a4964.utoka_params_till_130(p_in, kake_idx=14)
        restore_params = p130
        restore_value_fn = bool(args.restore_value)
        p0_saved = os.path.join(DIR, "trex_alt4964_strid_ckpt0_params.pkl")
        with open(p0_saved, "wb") as f:
            pickle.dump(p130, f)
        snap_paths.append(("ckpt0", p0_saved))
        print(f"[{args.alt_tag} / Alt 4964] Varmstart {obs_in}->130 laddad från {ws_p} (restore_value_fn={restore_value_fn})", flush=True)

    t0 = time.time()
    out_best = os.path.join(DIR, f"trex_alt4964_{args.lage}_best_params.pkl")
    out_last = os.path.join(DIR, f"trex_alt4964_{args.lage}_last_params.pkl")
    out_vald = os.path.join(DIR, f"trex_alt4964_{args.lage}_vald_grind_params.pkl")
    meta_path = os.path.join(DIR, f"trex_alt4964_{args.lage}_colab_meta.json")
    snap_dir = os.path.join(DIR, f"snapshots_{args.lage}")
    os.makedirs(snap_dir, exist_ok=True)
    best_rew = [-1e9]
    best_step = [0]
    hist = []
    step_to_pkl: dict[int, str] = {}
    eval_cnt = [0]
    snap_evals = {3, 6, 9, 12} if args.num_evals <= 15 else {5, 10, 15, 20}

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
        print(f"  [{args.alt_tag.lower().replace(' ', '')}-{args.lage}] step={step_i:>10,d} ({time.time()-t0:5.0f}s) eval_rew={rew:+8.2f} ep_len={elen:6.1f}", flush=True)
        if rew >= best_rew[0] or not os.path.isfile(out_best):
            best_rew[0] = rew
            best_step[0] = step_i
            src = step_to_pkl.get(step_i, out_last)
            if os.path.isfile(src):
                shutil.copy2(src, out_best)
        json.dump(
            {"alt": f"{args.alt_tag} / Alt 4964 (T. rex {args.lage} 500 Hz symmetrisk P0)", "lage": args.lage,
             "obs_dim": int(env.observation_size), "action_dim": int(env.action_size),
             "restore_value_fn": restore_value_fn, "lr": args.lr, "ent": args.ent, "seed": args.seed,
             "actual_timesteps": step_i, "target_timesteps": args.timesteps,
             "best_step": best_step[0], "best_eval_reward": best_rew[0], "tid_s": round(time.time() - t0, 1), "hist": hist},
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

    if args.lage == "strid":
        kandidater = list(snap_paths) + [("best", out_best), ("last", out_last)]
        utfall = {}
        basta_et, basta_po, basta_p = None, None, None
        for et, pkl_p in kandidater:
            if not os.path.isfile(pkl_p):
                continue
            inf = jax.jit(make_inf(pickle.load(open(pkl_p, "rb")), deterministic=True))
            res = utvardera_strid_alt4964(eval_env, inf)
            utfall[et] = res
            avg_dist = float(np.mean([r["min_dist_m"] for r in res["prov"]]))
            avg_skak = float(np.mean([r["skak_p80_m_s"] for r in res["prov"]]))
            po = (
                int(res["gron"]),
                res["n_ok"],
                res["n_knuff_uppratt"],
                res["n_uppratt"],
                round(-res["glid_p90_snitt"] + 0.5 * res["skak_rel_corr"] - 0.3 * avg_dist, 4),
            )
            print(
                f"  [{args.alt_tag.upper()} STRID {et:8s}] gron={res['gron']} ok={res['n_ok']}/10 "
                f"uppratt={res['n_uppratt']}/10 knuff={res['n_knuff_uppratt']}/5 "
                f"glid={res['glid_p90_snitt']:.3f} dist={avg_dist:.2f}m "
                f"skak={avg_skak:.2f}m/s corr={res['skak_rel_corr']:+.2f} asym={res['skak_asym_kvot']:.3f}",
                flush=True,
            )
            if basta_po is None or po > basta_po:
                basta_po, basta_et, basta_p = po, et, pkl_p
        if basta_p:
            shutil.copy2(basta_p, out_vald)
        utfall["_vald_basta_grind"] = {"etikett": basta_et, "poang": list(basta_po or ())}
        json.dump(utfall, open(os.path.join(DIR, "alt4964_trex_strid_eval.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"[{args.alt_tag.upper()} STRID VALD] {basta_et} -> {out_vald}", flush=True)


if __name__ == "__main__":
    main()
