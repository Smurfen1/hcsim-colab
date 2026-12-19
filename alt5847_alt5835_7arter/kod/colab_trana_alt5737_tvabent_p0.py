#!/usr/bin/env python3
"""Alt 5737 (Rorelser): Generell tvåbent 500 Hz P0-tränare med MuJoCo Warp (Impl.WARP)
och Astras P0-A..F (spegelsymmetri, 11-punktsgrind, full_reset=True) för Thescelosaurus_neglectus m.fl."""
from __future__ import annotations

import functools, hashlib, json, os, pickle, shutil, sys, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.training.agents.ppo import train as brax_ppo
from mujoco_playground._src import wrapper as pg_wrapper

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)

import alt4759_art_miljo as am
import colab_trana_alt4890_trex_p0_omg2 as b2
import forlage_koll as fk
import pilot_playground_alt3716 as pp

SIM_DT = 0.002

ART_SPECS = {
    "Thescelosaurus_neglectus": {
        "v_ref": 0.7627, "v_rask": 1.30, "v_min": 0.50, "v_max": 1.55, "cmd_v_norm": 1.20,
        "xml": "Thescelosaurus_neglectus_alt5737_p0.xml",
        "xml_sha256": "5a39cf4379f52366",
        "map": "Thescelosaurus_neglectus_mappning.json",
        "ref": "Thescelosaurus_neglectus_ref_ga_p0_alt5737.npz",
        "ref_sha256": "90c5c7c2be4f923ab4c5f429a04e95ffea80858efad37badba918981ad91336d",
    },
}


def main():
    torrprov = "--torrprov" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    art = args[0] if len(args) > 0 else "Thescelosaurus_neglectus"
    assert art in ART_SPECS, f"Okänd art: {art}"
    sp = ART_SPECS[art]
    timesteps = int(args[1]) if len(args) > 1 else 13_107_200
    num_envs = int(args[2]) if len(args) > 2 else 1024
    lr = 2.0e-4
    ent = 0.002
    num_evals = 10
    knuff_prob = 0.45
    seed = 5737
    mjx_impl = "jax"
    naconmax = 32768
    njmax = 128
    warmstart_path = ""
    restore_value_fn = False
    tvabent_glid_ledbroms = False
    for a in sys.argv[1:]:
        if a.startswith("--lr="): lr = float(a.split("=", 1)[1])
        elif a.startswith("--ent="): ent = float(a.split("=", 1)[1])
        elif a.startswith("--num-evals="): num_evals = int(a.split("=", 1)[1])
        elif a.startswith("--knuff-prob="): knuff_prob = float(a.split("=", 1)[1])
        elif a.startswith("--seed="): seed = int(a.split("=", 1)[1])
        elif a.startswith("--impl="): mjx_impl = a.split("=", 1)[1].lower()
        elif a.startswith("--naconmax="): naconmax = int(a.split("=", 1)[1])
        elif a.startswith("--njmax="): njmax = int(a.split("=", 1)[1])
        elif a.startswith("--warmstart="): warmstart_path = a.split("=", 1)[1]
        elif a == "--restore-value": restore_value_fn = True
        elif a == "--tvabent-glid-ledbroms": tvabent_glid_ledbroms = True

    xml_path = os.path.join(DIR, sp["xml"])
    map_path = os.path.join(DIR, sp["map"])
    ref_ga = os.path.join(DIR, sp["ref"])
    sha_ref = hashlib.sha256(open(ref_ga, "rb").read()).hexdigest()
    sha_xml = hashlib.sha256(open(xml_path, "rb").read()).hexdigest()
    try:
        import warp as _wp
        wp_ver = getattr(_wp, "__version__", "ok")
    except Exception:
        wp_ver = "ej-installerad"
    print(f"=== Alt 5737 (Rorelser): {art} (tvåbent, impl={mjx_impl}, naconmax={naconmax}, njmax={njmax}, full_reset=True) ===", flush=True)
    print(f"JAX devices: {jax.devices()} | mujoco={mujoco.__version__} | jax={jax.__version__} | warp={wp_ver} | xml_sha256={sha_xml[:16]} | ref_sha256={sha_ref[:16]}", flush=True)
    assert sha_ref == sp["ref_sha256"], f"Fel ref sha256: {sha_ref}"
    assert sha_xml.startswith(sp["xml_sha256"]), f"Fel xml sha256: {sha_xml}"

    fk_res = fk.krava_gron_forlaga(art, map_path, xml_path, ref_ga)
    print(f"[SPÄRR 1 GRÖN] forlage_koll 8/8 | p90_max={fk_res['fotglid_p90_max_m_s']:.5f} m/s", flush=True)

    map_doc = json.load(open(map_path, encoding="utf-8"))
    map_doc["xml"] = xml_path
    hoft_m = float(map_doc["hoft_m"])
    cfg_train = am.make_alt4759_art_config(
        ar_fyrbent=False, v_min=sp["v_min"], v_max=sp["v_max"], sim_dt=SIM_DT,
        wz_max=0.35, cmd_v_norm=sp["cmd_v_norm"], aktivera_knuff=True,
        knuff_min=0.40, knuff_max=0.80, knuff_prob=knuff_prob, v_rask_cmd=sp["v_rask"],
        mjx_impl=mjx_impl, naconmax=naconmax, njmax=njmax,
        tvabent_glid_ledbroms=tvabent_glid_ledbroms,
    )
    cfg_eval = am.make_alt4759_art_config(
        ar_fyrbent=False, v_min=sp["v_min"], v_max=sp["v_max"], sim_dt=SIM_DT,
        wz_max=0.35, cmd_v_norm=sp["cmd_v_norm"], aktivera_knuff=False, v_rask_cmd=sp["v_rask"],
        mjx_impl=mjx_impl, naconmax=max(4096, naconmax // 4), njmax=njmax,
        tvabent_glid_ledbroms=tvabent_glid_ledbroms,
    )
    env = am.Alt4759ArtEnv(map_doc, cfg_train, ref_ga_path=ref_ga, anvand_ref_residual=True)
    eval_env = am.Alt4759ArtEnv(map_doc, cfg_eval, ref_ga_path=ref_ga, anvand_ref_residual=True)
    print(f"[MOTOR BEKRÄFTAD] env.mjx_model.impl={env.mjx_model.impl} | eval_env.mjx_model.impl={eval_env.mjx_model.impl}", flush=True)
    assert str(env.mjx_model.impl.value).lower() == mjx_impl
    o_perm, o_sign, a_perm, a_sign = b2.bygg_obs_spegel_karta(env)

    ok_k1 = pp.k1_cpu_nollprov(env, f"{art}_P0_500Hz", sp["v_ref"])
    assert ok_k1, f"STOPP: K1 CPU-nollprov RÖD för {art}!"

    k_b = jax.random.split(jax.random.PRNGKey(seed), 8)
    sb = jax.jit(jax.vmap(env.reset))(k_b)
    step_b = jax.jit(jax.vmap(env.step))
    z_a = jp.zeros((8, env.action_size), dtype=jp.float32)
    for _ in range(5):
        sb = step_b(sb, z_a)
        assert bool(jp.all(jp.isfinite(sb.data.qpos))) and bool(jp.all(jp.isfinite(sb.reward))) and bool(jp.all(jp.isfinite(sb.obs)))

    make_networks = functools.partial(
        b2.make_symmetric_ppo_networks,
        o_perm=o_perm, o_sign=o_sign, a_perm=a_perm, a_sign=a_sign,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )
    test_net = make_networks(env.observation_size, env.action_size)
    p_init = test_net.policy_network.init(jax.random.PRNGKey(0))
    obs_t = jax.random.normal(jax.random.PRNGKey(1), (4, env.observation_size))
    obs_tm = obs_t[:, o_perm] * o_sign
    loc_t = jp.split(test_net.policy_network.apply(None, p_init, obs_t), 2, axis=-1)[0]
    loc_tm = jp.split(test_net.policy_network.apply(None, p_init, obs_tm), 2, axis=-1)[0]
    sym_err = float(jp.max(jp.abs(loc_tm - loc_t[:, a_perm] * a_sign)))
    assert sym_err < 1e-5, f"STOPP: Policyn ej speglingsekvivariant! err={sym_err}"
    print(f"[SPÄRR 3 MJX + SPEGELSYMMETRI GRÖN] obs={env.observation_size} act={env.action_size} sym_err={sym_err:.2e} rew5={float(jp.mean(sb.reward)):+.4f}", flush=True)

    if torrprov:
        if warmstart_path:
            ws_full = warmstart_path if os.path.isabs(warmstart_path) else os.path.join(DIR, warmstart_path)
            assert os.path.isfile(ws_full), f"Saknar warmstart-fil: {ws_full}"
            ws_p = pickle.load(open(ws_full, "rb"))
            assert isinstance(ws_p, tuple) and len(ws_p) == 3, f"Fel warmstart-format: {type(ws_p)}"
            print(f"[SPÄRR 3b WARMSTART GRÖN] {os.path.basename(ws_full)} | len={len(ws_p)} | glid_ledbroms={tvabent_glid_ledbroms}", flush=True)
        r0 = b2.kor_utvardering_p0ef(
            env, lambda o, k: (jp.zeros(env.action_size), None),
            [(sp["v_ref"], 0.0, 0.0, 0.85 * sp["v_ref"], 1.15 * sp["v_ref"])],
            z_min_grans_m=-0.003 * hoft_m, kor_11punktsgrind=True, fro_bas=5737,
        )
        print(f"[SPÄRR 4 RÖDPROV] ok={r0['fron'][0]['ok']} steg={r0['fron'][0]['steg']}", flush=True)
        assert not r0["fron"][0]["ok"], "STOPP: Grinden måste kunna bli RÖD före träning!"
        print(f"ALT5737_{art.upper()}_P0AF_TORRPROV_GRON_OK", flush=True)
        return

    t0 = time.time()
    slug = art.lower()
    out_best = os.path.join(DIR, f"{slug}_alt5737_p0_best_params.pkl")
    out_last = os.path.join(DIR, f"{slug}_alt5737_p0_last_params.pkl")
    meta_path = os.path.join(DIR, f"{slug}_alt5737_p0_colab_meta.json")
    snap_dir = os.path.join(DIR, f"snapshots_{slug}")
    os.makedirs(snap_dir, exist_ok=True)
    best_rew = [-1e9]
    best_step = [0]
    hist = []
    step_to_pkl: dict[int, str] = {}
    snap_paths: list[tuple[str, str]] = []
    eval_cnt = [0]
    last_step_seen = [0]
    snap_evals = {2, 4, 6, 8}

    restore_params = None
    if warmstart_path:
        ws_full = warmstart_path if os.path.isabs(warmstart_path) else os.path.join(DIR, warmstart_path)
        assert os.path.isfile(ws_full), f"Saknar warmstart-fil: {ws_full}"
        with open(ws_full, "rb") as f:
            restore_params = pickle.load(f)
        snap_paths.append(("ckpt0", ws_full))
        print(f"[Alt 5761] Laddade varmstart från {ws_full} (restore_value_fn={restore_value_fn}, glid_ledbroms={tvabent_glid_ledbroms})", flush=True)

    def save_ckpt(current_step, make_policy, params):
        eval_cnt[0] += 1
        step_i = int(current_step)
        last_step_seen[0] = step_i
        with open(out_last + ".tmp", "wb") as f: pickle.dump(params, f)
        os.replace(out_last + ".tmp", out_last)
        sp_all = os.path.join(snap_dir, f"step_{step_i:09d}.pkl")
        with open(sp_all + ".tmp", "wb") as f: pickle.dump(params, f)
        os.replace(sp_all + ".tmp", sp_all)
        step_to_pkl[step_i] = sp_all
        if eval_cnt[0] in snap_evals:
            snap_paths.append((f"snap_{eval_cnt[0]:02d}", sp_all))

    def progress(num_steps, metrics):
        step_i = int(num_steps)
        last_step_seen[0] = step_i
        rew = float(metrics.get("eval/episode_reward", 0.0))
        elen = float(metrics.get("eval/avg_episode_length", 0.0))
        hist.append({"step": step_i, "tid_s": round(time.time() - t0, 1), "eval_reward": round(rew, 3), "avg_ep_len": round(elen, 1)})
        print(f"  [alt5737-{slug}-p0] step={step_i:>10,d} ({time.time()-t0:5.0f}s) eval_rew={rew:+8.2f} ep_len={elen:6.1f}", flush=True)
        if rew >= best_rew[0] or not os.path.isfile(out_best):
            best_rew[0] = rew
            best_step[0] = step_i
            src_pkl = step_to_pkl.get(step_i, out_last)
            if os.path.isfile(src_pkl):
                shutil.copy2(src_pkl, out_best)
        json.dump(
            {"alt": f"Alt 5737 ({art}, tvabent, impl={mjx_impl})", "art": art, "mjx_impl": mjx_impl,
             "obs_dim": int(env.observation_size), "action_dim": int(env.action_size), "sim_dt": SIM_DT,
             "actual_timesteps": step_i, "target_timesteps": timesteps, "num_evals": num_evals,
             "best_step": best_step[0], "best_eval_reward": best_rew[0], "tid_s": round(time.time() - t0, 1), "hist": hist},
            open(meta_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False,
        )

    wrap_fn = functools.partial(pg_wrapper.wrap_for_brax_training, full_reset=True)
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
        train_kw["restore_value_fn"] = restore_value_fn
    make_inf, params, _ = brax_ppo.train(**train_kw)
    with open(out_last + ".tmp", "wb") as f: pickle.dump(params, f)
    os.replace(out_last + ".tmp", out_last)
    if not os.path.isfile(out_best):
        shutil.copy2(out_last, out_best)
    print(f"  [alt5737-{slug}-p0] TRÄNING KLAR på {time.time()-t0:.1f} s | actual_steps={last_step_seen[0]:,d} | best_step={best_step[0]:,d} best_rew={best_rew[0]:+.2f}", flush=True)

    v_ref, v_rask = sp["v_ref"], sp["v_rask"]
    kandidater = list(snap_paths) + [("best", out_best), ("last", out_last)]
    utfall = {}
    basta_etikett, basta_poang, basta_path = None, None, None
    for etikett, pkl_p in kandidater:
        if not os.path.isfile(pkl_p):
            continue
        inf = jax.jit(make_inf(pickle.load(open(pkl_p, "rb")), deterministic=True))
        r_rak = b2.kor_utvardering_p0ef(
            eval_env, inf, [(v_ref, 0.0, 0.0, 0.85 * v_ref, 1.15 * v_ref)] * 10,
            p90_grans=0.12, max_flyg_pct=2.0, z_min_grans_m=-0.003 * hoft_m,
            kor_11punktsgrind=True, fro_bas=5737,
        )
        r_svang = b2.kor_utvardering_p0ef(
            eval_env, inf,
            [(v_ref, +0.25, +180.0, 0.78 * v_ref, 1.25 * v_ref)] * 3 + [(v_ref, -0.25, -180.0, 0.78 * v_ref, 1.25 * v_ref)] * 3,
            p90_grans=0.15, max_flyg_pct=2.5, z_min_grans_m=-0.004 * hoft_m, fro_bas=5750,
        )
        r_rask = b2.kor_utvardering_p0ef(
            eval_env, inf, [(v_rask, 0.0, 0.0, 0.80 * v_rask, 1.25 * v_rask)] * 5,
            p90_grans=0.18, max_flyg_pct=4.0, z_min_grans_m=-0.0045 * hoft_m, fro_bas=5760,
        )
        r_knuff = b2.kor_utvardering_p0ef(
            eval_env, inf, [(v_ref, 0.0, 0.0, 0.75 * v_ref, 1.50 * v_ref)] * 5,
            knuff_tider_dv=[(200, +0.75), (500, -0.75), (800, +0.75)],
            p90_grans=0.18, max_flyg_pct=5.0, z_min_grans_m=-0.005 * hoft_m, fro_bas=5770,
        )
        gron = bool(
            r_rak["klara_allt"] == 10 and r_rak["klara_grind11"] == 10
            and r_svang["klara_allt"] == 6 and r_rask["klara_allt"] == 5 and r_knuff["klara_allt"] == 5
        )
        v_err_rak = float(np.mean([abs(r["v_snitt"] - v_ref) for r in r_rak["fron"]]))
        p90_rak = float(np.mean([max(r["p90_m_s"]) for r in r_rak["fron"]]))
        ov_rak = float(np.mean([float(r["diag_p0e"].get("led_overtramp_pct", 0.0)) for r in r_rak["fron"]]))
        tot_20s = r_rak["klara_20s"] + r_svang["klara_20s"] + r_rask["klara_20s"] + r_knuff["klara_20s"]
        po = (
            int(gron),
            r_rak["klara_allt"], r_svang["klara_allt"], r_rask["klara_allt"], r_knuff["klara_allt"],
            r_rak["klara_grind11"], tot_20s,
            round(-(2.0 * v_err_rak + 2.0 * p90_rak + 0.1 * ov_rak), 4),
        )
        utfall[etikett] = {"rak": r_rak, "svang": r_svang, "rask": r_rask, "knuff": r_knuff, "gron": gron, "poang": list(po)}
        print(
            f"  [ALT5737 {art} {etikett:8s}] rak={r_rak['klara_allt']}/10 (g11={r_rak['klara_grind11']}/10, v_err={v_err_rak:.3f}, p90={p90_rak:.3f}, ov={ov_rak:.2f}%) | "
            f"svang={r_svang['klara_allt']}/6 | rask={r_rask['klara_allt']}/5 | knuff={r_knuff['klara_allt']}/5 | GRÖN={gron}",
            flush=True,
        )
        if basta_poang is None or po > basta_poang:
            basta_poang, basta_etikett, basta_path = po, etikett, pkl_p

    if basta_path and os.path.isfile(basta_path):
        shutil.copy2(basta_path, os.path.join(DIR, f"{slug}_alt5737_p0_vald_grind_params.pkl"))
    utfall["_vald_basta_grind"] = {"etikett": basta_etikett, "poang": list(basta_poang or [])}
    json.dump(utfall, open(os.path.join(DIR, f"alt5737_{slug}_p0_eval.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
