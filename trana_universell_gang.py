#!/usr/bin/env python3
"""Alt 6965 (Rorelser): Universellt Google Colab-träningsskript för 100 % realistisk gång
på alla Hell Creek-varelser och alla hastigheter (efter Astra 6.3:s ritning 2026-12-28).

Användning:
  python3 trana_universell_gang.py --profil <art>_gang_profil.toml --endast-grind0
  python3 trana_universell_gang.py --profil <art>_gang_profil.toml --auto-stopp

Ersätter ad-hoc-flaggor med deklarativ `gang_profil.toml`, 6 kroppsklasser,
Froude-skalning, Alexander-cykeltid, separat per-fot duty/svinglyft,
mass-skalad solref, levande svans-/nackvåg samt Grind 0, Grind 1 (25/50/75 %) och Grind 2.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import pathlib
import pickle
import shutil
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

REPO_ROOT = pathlib.Path(__file__).resolve().parent
KOD_DIR = REPO_ROOT / "alt6042_trex_last/kod"
sys.path.insert(0, str(KOD_DIR))

import jax
import mujoco
import numpy as np
from brax.training.agents.ppo import train as brax_ppo
from mujoco_playground._src import wrapper as pg_wrapper

import alt4759_art_miljo as am
import colab_trana_alt4890_trex_p0_omg2 as b2
import pilot_playground_alt3716 as pp
import universell_gang_alt6965 as ug


class _Grind1AutoStopp(Exception):
    """Avbryter träningen snyggt vid 50 % om Grind 1 slår larm med --auto-stopp."""


def _bygg_env_fran_profil(profil: dict, mjx_impl: str):
    p_dir = pathlib.Path(profil["_profil_dir"])
    art = profil["art"]
    m_auto = profil["auto_uppmatt_ur_glb"]
    h = profil["_harlett"]
    kl = profil["_klass"]
    fs = profil.get("fartspann", {})
    tr = profil.get("traning", {})

    def _res(rel: str) -> pathlib.Path:
        cand = pathlib.Path(rel)
        if cand.is_absolute():
            return cand
        for base in (p_dir, REPO_ROOT):
            if (base / cand).exists():
                return (base / cand).resolve()
        return (p_dir / cand).resolve()

    xml_path = _res(art["xml"])
    map_path = _res(art["mappning"])
    ref_ga_path = _res(art["ref_ga"])
    assert xml_path.is_file(), f"Saknar XML: {xml_path}"
    assert map_path.is_file(), f"Saknar mappning: {map_path}"
    assert ref_ga_path.is_file(), f"Saknar ref_ga: {ref_ga_path}"

    map_doc = json.loads(map_path.read_text(encoding="utf-8"))
    map_doc["xml"] = str(xml_path)
    map_doc["xml_path"] = str(xml_path)
    map_doc["massa_kg"] = float(m_auto["massa_kg"])
    map_doc["hoft_hojd_m"] = float(m_auto["hoft_hojd_m"])

    ar_fyr = bool(h["ar_fyrbent"])
    sim_dt = float(tr.get("sim_dt", 0.002 if float(m_auto["massa_kg"]) >= 25.0 else 0.001))
    ctrl_dt = float(tr.get("ctrl_dt", 0.02))
    wz_max = float(fs.get("svang_max_rad_s", 0.30))
    v_min = max(0.25, round(0.75 * float(h["v_kryp"]), 3))
    v_max = float(h["v_max"])
    v_skritt = float(h["v_skritt"])
    v_rask = float(h["v_rask"])

    cfg_kw = dict(
        ar_fyrbent=ar_fyr,
        v_min=v_min,
        v_max=v_max,
        sim_dt=sim_dt,
        ctrl_dt=ctrl_dt,
        wz_max=wz_max,
        cmd_v_norm=float(tr.get("cmd_v_norm", max(1.0, round(v_max, 2)))),
        aktivera_knuff=True,
        knuff_min=float(tr.get("knuff_min", 0.30)),
        knuff_max=float(tr.get("knuff_max", 0.65)),
        knuff_prob=float(tr.get("knuff_prob", 0.35)),
        v_rask_cmd=v_rask,
        mjx_impl=mjx_impl,
        naconmax=int(tr.get("naconmax", 32768)),
        njmax=int(tr.get("njmax", 160)),
        bevara_xml_forcerange=True,
        p01_alla_arter=True,
        solref_kontakt_t=float(h["solref_t"]),
        solref_kontakt_zeta=float(h["solref_zeta"]),
        zfix_v2=True,
        feet_slip_mult=float(tr.get("feet_slip_mult", 1.15)),
        jnt_lim_mult=float(tr.get("jnt_lim_mult", 1.35)),
        glid_frekv_w=float(tr.get("glid_frekv_w", 6.0 if ar_fyr else 0.0)),
        glid_kant_w=float(tr.get("glid_kant_w", 0.5 if ar_fyr else 0.0)),
        fyrbent_rak_w=float(tr.get("fyrbent_rak_w", 12.0 if ar_fyr else 0.0)),
        fyrbent_hoft_hojd_w=float(tr.get("fyrbent_hoft_hojd_w", 10.0 if ar_fyr else 0.0)),
        fyrbent_rygg_stod=bool(ar_fyr),
        fyrbent_flyg_kostnad=float(tr.get("fyrbent_flyg_kostnad", 35.0 if ar_fyr else 0.0)),
        alt6712_hals_stab=True,
        alt6712_blick_prob=float(tr.get("blick_prob", 0.25)),
        huvud_blick_stab_w=float(tr.get("huvud_blick_stab_w", 5.0)),
        lugn_rygg_ref_max_rad=float(tr.get("lugn_rygg_ref_max_rad", 0.025)),  # Låser aldrig svansen!
        alt6838_tramp_w=14.0,
        alt6838_stilla_w=6.0,
        alt6842_sving_w=4.0,
        alt6842_hoft_ryck_w=8.0,
        alt6867_enfot_w=float(tr.get("alt6867_enfot_w", 32.0 if ar_fyr else 0.0)),
        alt6867_trefot_w=float(tr.get("alt6867_trefot_w", 14.0 if ar_fyr else 0.0)),
        alt6867_roll_w=float(tr.get("alt6867_roll_w", 14.0 if ar_fyr else 0.0)),
        alt6867_duns_w=float(tr.get("alt6867_duns_w", 12.0 if ar_fyr else 0.0)),
        alt6867_frigang_w=float(tr.get("alt6867_frigang_w", 14.0 if ar_fyr else 0.0)),
        alt6867_elefant_fas=bool(h["elefant_fas"]),
        alt6956_fart_stod=bool(ar_fyr),
        alt6965_universell=True,
        alt6965_v_kryp=float(h["v_kryp"]),
        alt6965_v_skritt=v_skritt,
        alt6965_v_rask=v_rask,
        alt6965_z_lyft_fram=float(h["z_lyft_fram_m"]),
        alt6965_z_lyft_bak=float(h["z_lyft_bak_m"]),
        alt7141_dynamisk_broms=bool(tr.get("dynamisk_broms", False)),
        alt7155_helkroppsbalans=bool(tr.get("helkroppsbalans", False)),
        alt7216_maxformaga=bool(tr.get("maxformaga_alt7216", False)),
    )
    cfg_train = am.make_alt4759_art_config(**cfg_kw)
    cfg_eval_kw = dict(cfg_kw)
    cfg_eval_kw["aktivera_knuff"] = False
    cfg_eval_kw["v_min"] = v_skritt
    cfg_eval_kw["v_max"] = v_skritt
    cfg_eval_kw["wz_max"] = 0.0
    cfg_eval_kw["alt6965_v_kryp"] = v_skritt
    cfg_eval_kw["alt6965_v_rask"] = v_skritt
    cfg_eval = am.make_alt4759_art_config(**cfg_eval_kw)

    env = am.Alt4759ArtEnv(map_doc, cfg_train, ref_ga_path=str(ref_ga_path), anvand_ref_residual=True)
    eval_env = am.Alt4759ArtEnv(map_doc, cfg_eval, ref_ga_path=str(ref_ga_path), anvand_ref_residual=True)
    return env, eval_env, map_doc, xml_path, ref_ga_path


def main():
    ap = argparse.ArgumentParser(description="Alt 6965 — Universell Colab-gångträning (Grind 0/1/2)")
    ap.add_argument("--profil", required=True, help="Sökväg till <art>_gang_profil.toml")
    ap.add_argument("--endast-grind0", action="store_true", help="Kör enbart Grind 0 (5 s förkontroll före Colab)")
    ap.add_argument("--auto-stopp", action="store_true", help="Avbryt tidigt vid 50 % om Grind 1 ger RÖD P0")
    ap.add_argument("--mjx-impl", default="", help="warp eller jax (tom = auto: warp på GPU, jax på CPU)")
    ap.add_argument("--timesteps", type=int, default=0, help="Överskriv totala träningssteg")
    ap.add_argument("--num-envs", type=int, default=0, help="Överskriv parallella miljöer")
    ap.add_argument("--lr", type=float, default=0.0, help="Överskriv inlärningshastighet (t.ex. 6e-5 vid varmstart)")
    ap.add_argument("--seed", type=int, default=0, help="Överskriv slumpfrö")
    ap.add_argument("--warm-start", default="", help="Valfri .pkl-fil för mjuk varmstart (restore_params + restore_value_fn=True)")
    ap.add_argument("--out-dir", default="", help="Utkatalog för snapshots & rapport")
    args = ap.parse_args()

    profil = ug.las_gang_profil(args.profil)
    art_nm = profil["art"]["namn"]
    slug = art_nm.lower()
    h = profil["_harlett"]
    tr = profil.get("traning", {})

    har_gpu = any(d.platform == "gpu" for d in jax.devices())
    mjx_impl = args.mjx_impl.lower() if args.mjx_impl else ("warp" if (har_gpu and not args.endast_grind0) else "jax")
    timesteps = int(args.timesteps) if args.timesteps > 0 else int(tr.get("timesteps", 32_768_000))
    num_envs = int(args.num_envs) if args.num_envs > 0 else int(tr.get("num_envs", 1024))
    lr = float(args.lr) if args.lr > 0.0 else float(tr.get("lr", 1.8e-4))
    ent = float(tr.get("ent", 0.0018))
    num_evals = int(tr.get("num_evals", 12))
    seed = int(args.seed) if args.seed > 0 else int(tr.get("seed", 6965))
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else pathlib.Path(f"/content/work_alt6965_{slug}")
    restore_params = None
    ws_raw = args.warm_start or str(profil.get("art", {}).get("varmstart", "")).strip()
    ws_resolved = ""
    if ws_raw:
        ws_p = pathlib.Path(ws_raw)
        if not ws_p.is_absolute():
            p_dir = pathlib.Path(profil["_profil_dir"])
            ws_p = (p_dir / ws_p).resolve() if (p_dir / ws_p).exists() else (REPO_ROOT / ws_p).resolve()
        assert ws_p.is_file(), f"STOPP VARMSTART-SPÄRR: Saknar warm-start .pkl: {ws_p} (från {ws_raw})"
        ws_resolved = str(ws_p)
        with open(ws_p, "rb") as _wf:
            restore_params = pickle.load(_wf)
        print(f"  [VARMSTART] Laddade {ws_p.name} (lr={lr:.2e}, timesteps={timesteps:,d}, seed={seed})", flush=True)

    print(
        f"=== ALT 6965 UNIVERSELL GÅNG: {art_nm} ({profil['art']['kroppsklass']}) ===\n"
        f"  Froude-farter: kryp={h['v_kryp']:.2f}, skritt={h['v_skritt']:.2f}, rask={h['v_rask']:.2f}, max={h['v_max']:.2f} m/s\n"
        f"  Alexander-takt: skritt={h['cykel_skritt_s']:.2f}s, rask={h['cykel_rask_s']:.2f}s | "
        f"lyft fram/bak={100*h['z_lyft_fram_m']:.1f}/{100*h['z_lyft_bak_m']:.1f}cm | "
        f"solref=[{h['solref_t']}, {h['solref_zeta']}] | impl={mjx_impl}",
        flush=True,
    )

    env, eval_env, map_doc, xml_path, ref_ga_path = _bygg_env_fran_profil(profil, mjx_impl=mjx_impl)

    # ---- GRIND 0 (alltid obligatorisk före Colab!) ----
    g0 = ug.kor_grind0_startkontroll(profil, eval_env, repo_root=REPO_ROOT, kor_jax_roktest=True)
    ok_k1 = pp.k1_cpu_nollprov(env, f"{art_nm}_Alt6965", h["v_skritt"])
    assert ok_k1, f"STOPP: K1 CPU-nollprov RÖD för {art_nm}!"
    assert g0["godkand"], f"STOPP GRIND 0: {g0['fel']}"

    if args.endast_grind0:
        print(f"ALT6965_GRIND0_ALLT_GRONT_OK: {art_nm}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(exist_ok=True)
    (out_dir / "grind0.json").write_text(json.dumps(g0, indent=2, ensure_ascii=False), encoding="utf-8")

    o_perm, o_sign, a_perm, a_sign = b2.bygg_obs_spegel_karta(env)
    make_networks = functools.partial(
        b2.make_symmetric_ppo_networks,
        o_perm=o_perm, o_sign=o_sign, a_perm=a_perm, a_sign=a_sign,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )

    t0 = time.time()
    out_best = str(out_dir / f"{slug}_alt6965_best_params.pkl")
    out_last = str(out_dir / f"{slug}_alt6965_last_params.pkl")
    meta_path = out_dir / f"{slug}_alt6965_meta.json"
    best_rew = [-1e9]
    best_step = [0]
    hist: list[dict] = []
    grind1_log: list[dict] = []
    step_to_pkl: dict[int, str] = {}
    kandidater: list[tuple[str, str]] = []
    grind1_korda: set[int] = set()
    make_inf_ref: list = [None]

    def save_ckpt(current_step, make_policy, params):
        make_inf_ref[0] = make_policy
        step_i = int(current_step)
        with open(out_last + ".tmp", "wb") as f:
            pickle.dump(params, f)
        os.replace(out_last + ".tmp", out_last)
        sp_all = str(snap_dir / f"step_{step_i:09d}.pkl")
        with open(sp_all + ".tmp", "wb") as f:
            pickle.dump(params, f)
        os.replace(sp_all + ".tmp", sp_all)
        step_to_pkl[step_i] = sp_all
        kandidater.append((f"step_{step_i:09d}", sp_all))

        # ---- GRIND 1: Inbyggd mittkontroll vid 25 %, 50 % och 75 % ----
        pct = int(round(100.0 * step_i / max(1, timesteps)))
        for milstolpe in (25, 50, 75):
            if pct >= milstolpe and milstolpe not in grind1_korda:
                grind1_korda.add(milstolpe)
                inf = jax.jit(make_policy(params, deterministic=True))
                g1_res = ug.kor_grind1_mittkontroll(eval_env, inf, profil, milstolpe, auto_stopp=args.auto_stopp)
                grind1_log.append(g1_res)
                (out_dir / "grind1_mittkontroller.json").write_text(
                    json.dumps(grind1_log, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                if g1_res["stoppa_nu"]:
                    raise _Grind1AutoStopp(f"Grind 1 auto-stopp vid {milstolpe}%: {g1_res['p0_fel']}")

    def progress(num_steps, metrics):
        step_i = int(num_steps)
        rew = float(metrics.get("eval/episode_reward", 0.0))
        elen = float(metrics.get("eval/avg_episode_length", 0.0))
        hist.append({"step": step_i, "tid_s": round(time.time() - t0, 1), "eval_reward": round(rew, 3), "avg_ep_len": round(elen, 1)})
        print(f"  [alt6965-{slug}] step={step_i:>10,d} ({time.time()-t0:5.0f}s) eval_rew={rew:+8.2f} ep_len={elen:6.1f}", flush=True)
        if rew >= best_rew[0] or not os.path.isfile(out_best):
            best_rew[0] = rew
            best_step[0] = step_i
            src_pkl = step_to_pkl.get(step_i, out_last)
            if os.path.isfile(src_pkl):
                shutil.copy2(src_pkl, out_best)
        meta_path.write_text(json.dumps({
            "alt": f"Alt 6965 universell gång ({art_nm})",
            "art": art_nm,
            "kroppsklass": profil["art"]["kroppsklass"],
            "harlett": h,
            "mjx_impl": mjx_impl,
            "obs_dim": int(env.observation_size),
            "action_dim": int(env.action_size),
            "actual_timesteps": step_i,
            "target_timesteps": timesteps,
            "best_step": best_step[0],
            "best_eval_reward": best_rew[0],
            "tid_s": round(time.time() - t0, 1),
            "hist": hist,
        }, indent=2, ensure_ascii=False), encoding="utf-8")

    wrap_fn = functools.partial(pg_wrapper.wrap_for_brax_training, full_reset=True)
    avbruten = False
    train_kw = dict(
        environment=env, eval_env=eval_env, wrap_env_fn=wrap_fn,
        num_timesteps=timesteps, num_evals=num_evals, reward_scaling=1.0, episode_length=1000,
        normalize_observations=True, action_repeat=1, unroll_length=20, num_minibatches=32,
        num_updates_per_batch=4, discounting=0.995, learning_rate=lr, entropy_cost=ent,
        num_envs=num_envs, batch_size=256, network_factory=make_networks,
        progress_fn=progress, policy_params_fn=save_ckpt, seed=seed,
    )
    if restore_params is not None:
        train_kw["restore_params"] = restore_params
        train_kw["restore_value_fn"] = True
    try:
        make_inf, params, _ = brax_ppo.train(**train_kw)
        make_inf_ref[0] = make_inf
        with open(out_last + ".tmp", "wb") as f:
            pickle.dump(params, f)
        os.replace(out_last + ".tmp", out_last)
    except _Grind1AutoStopp as exc:
        avbruten = True
        print(f"  [ALT 6965 AUTO-STOPP] {exc}", flush=True)

    # ---- GRIND 2: Multifarts slutval över snapshots ----
    if make_inf_ref[0] is not None and kandidater:
        # Välj de 5 mest intressanta kandidaterna (sista 4 + best + ev. warmstart_0 som säkerhetsgolv)
        val_kand = kandidater[-4:]
        if os.path.isfile(out_best):
            val_kand = [("best", out_best)] + val_kand
        if ws_resolved and os.path.isfile(ws_resolved):
            val_kand = [("warmstart_0", ws_resolved)] + val_kand
        g2 = ug.kor_grind2_multifarts_cgrind(eval_env, make_inf_ref[0], val_kand, profil)
        (out_dir / f"{slug}_alt6965_grind2.json").write_text(json.dumps(g2, indent=2, ensure_ascii=False), encoding="utf-8")
        vinnare = g2.get("vinnare")
        if vinnare and vinnare in g2["kandidater"] and g2.get("grind2_godkand", False):
            v_pkl = g2["kandidater"][vinnare]["pkl"]
            shutil.copy2(v_pkl, out_dir / f"{slug}_alt6965_grind2_vinnare.pkl")
            print(f"  [GRIND 2 VINNARE] {vinnare} ({g2['kandidater'][vinnare]['poang_100']}/100) -> {slug}_alt6965_grind2_vinnare.pkl", flush=True)
        else:
            print("  [GRIND 2 EJ GODKÄND] Ingen kandidat klarade fall- och stoppkraven -> ingen grind2_vinnare.pkl skapad.", flush=True)

    print(f"KLAR_ALT6965_{slug.upper()} (avbruten={avbruten}, tid={time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
