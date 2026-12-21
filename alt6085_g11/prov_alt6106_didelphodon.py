#!/usr/bin/env python3
"""Alt 6106 (Håkans beslut 2026-12-21): Snabbprov av befintliga Alt 6084 Didelphodon-vikter mot 0,43 m/s knuff."""
import functools, json, pickle, sys
from pathlib import Path
import jax, numpy as np

REPO = Path(__file__).resolve().parents[1]
KOD = REPO / "alt6042_trex_last" / "kod"
PKG = REPO / "alt6060_16arter_last"
WS = REPO / "alt6085_g11" / "varmstart"
sys.path.insert(0, str(KOD))

import alt4759_art_miljo as am
import colab_trana_alt4890_trex_p0_omg2 as b2
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

spec = json.loads((PKG / "spec_alt6060_16arter.json").read_text(encoding="utf-8"))["Didelphodon_vorax"]
art_dir = PKG / "arter" / "Didelphodon_vorax"
map_doc = json.loads((art_dir / "Didelphodon_vorax_mappning.json").read_text(encoding="utf-8"))
map_doc["xml"] = str(art_dir / "Didelphodon_vorax_alt3471.xml")
ref_ga = str(art_dir / "Didelphodon_vorax_ref_ga.npz")
cfg = am.make_alt4759_art_config(
    ar_fyrbent=True, v_min=spec["v_min"], v_max=spec["v_max"], sim_dt=spec["sim_dt"],
    ctrl_dt=0.02, wz_max=0.35, cmd_v_norm=spec["cmd_v_norm"], aktivera_knuff=False,
    mjx_impl="jax", naconmax=8192, njmax=160,
)
env = am.Alt4759ArtEnv(map_doc, cfg, ref_ga_path=ref_ga, anvand_ref_residual=True)
o_perm, o_sign, a_perm, a_sign = b2.bygg_obs_spegel_karta(env)
net = b2.make_symmetric_ppo_networks(
    env.observation_size, env.action_size,
    preprocess_observations_fn=running_statistics.normalize,
    o_perm=o_perm, o_sign=o_sign, a_perm=a_perm, a_sign=a_sign,
    policy_hidden_layer_sizes=(256, 256, 128), value_hidden_layer_sizes=(256, 256, 128),
)
make_inf = ppo_networks.make_inference_fn(net)
v_ref = float(spec["v_ref"])
hoft_m = float(map_doc["hoft_m"])
dv = float(spec.get("knuff_eval_dv", 0.43))

out = {}
for label, fn in (("alt6084_best", "didelphodon_vorax_alt6084_best_params.pkl"),
                  ("alt6084_last", "didelphodon_vorax_alt6084_last_params.pkl")):
    params = pickle.load(open(WS / fn, "rb"))
    inf = jax.jit(make_inf(params, deterministic=True))
    r_rak = b2.kor_utvardering_p0ef(
        env, inf, [(v_ref, 0.0, 0.0, 0.80 * v_ref, 1.20 * v_ref)] * 10,
        p90_grans=0.14, max_flyg_pct=4.0, z_min_grans_m=-0.004 * hoft_m,
        kor_11punktsgrind=True, fro_bas=5871,
    )
    r_kn = b2.kor_utvardering_p0ef(
        env, inf, [(v_ref, 0.0, 0.0, 0.70 * v_ref, 1.50 * v_ref)] * 5,
        knuff_tider_dv=[(350, dv)],
        p90_grans=0.25, max_flyg_pct=6.0, z_min_grans_m=-0.008 * hoft_m,
        fro_bas=5880,
    )
    p90s = [max(f["p90_m_s"]) for f in r_rak["fron"] if f["steg"] >= 100 and max(f["p90_m_s"]) < 50]
    p90_m = round(float(np.mean(p90s)), 4) if p90s else 9.9
    out[label] = {"rak20s": r_rak["klara_20s"], "g11": r_rak["klara_grind11"], "knuff_043": r_kn["klara_20s"], "p90": p90_m}
    print(f"[ALT 6106 DIDELPHODON {label}] dv={dv} m/s | rak20s={r_rak['klara_20s']}/10 g11={r_rak['klara_grind11']}/10 knuff={r_kn['klara_20s']}/5 p90={p90_m}", flush=True)

Path("/content/alt6106_didelphodon_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
