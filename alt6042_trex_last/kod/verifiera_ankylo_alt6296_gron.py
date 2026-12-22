#!/usr/bin/env python3
"""Alt 6296 (Rorelser + Astra Omgång 4): Direkt 45-provsreproduktion av vår integrerade
gemensamma styrkod (pilot_playground_alt3716.py + alt4759_art_miljo.py +
colab_trana_alt4890_trex_p0_omg2.py + ankylo_alt6296_motor.py) utan patchar!

Kör 40 rakprov (fröserier 4858, 7280, 9112, 23013) + 5 knuffprov (5880) med fryst
ankylosaurus_alt6296_gron_params.pkl och XML-filens ursprungliga momentgränser.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import pathlib
import sys
from types import SimpleNamespace as NS

import mujoco
import numpy as np

KOD_DIR = pathlib.Path(__file__).resolve().parent
REPO_DIR = KOD_DIR.parent.parent
sys.path.insert(0, str(KOD_DIR))
sys.path.insert(0, str(REPO_DIR / "alt6256_fysisk_strid_v2"))

import grind_symmetri_alt4855 as gs  # noqa: F401
from miljo_gemensam import *  # noqa: F401,F403
import trana_tvakropps_strid as tv

jp = np
pp = NS(berakna_q_grav_ff=berakna_q_grav_ff)


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _ladda_integrerad_kod():
    """Laddar exakt våra egna källfiler utan JAX-krav i ren NumPy/MuJoCo C-miljö."""
    pilot_txt = (KOD_DIR / "pilot_playground_alt3716.py").read_text(encoding="utf-8")
    init_body = pilot_txt.split("        self._map_doc = map_doc", 1)[1]
    init_body = "        self._map_doc = map_doc" + init_body.split("        self._huvud_body_id", 1)[0]
    init_body = init_body.split('        if self._mjx_impl == "warp":', 1)[0] + "        self._hoft_m =" + init_body.split("        self._hoft_m =", 1)[1]
    init_body = init_body.split("                    if self._mjx_impl ==", 1)[0] + "        default_ctrl =" + init_body.split("        default_ctrl =", 1)[1]
    am_lines = (KOD_DIR / "alt4759_art_miljo.py").read_text(encoding="utf-8").splitlines(True)
    am_start = next(i for i, l in enumerate(am_lines) if "m = self._mj_model" in l)
    am_end = next(i for i, l in enumerate(am_lines[am_start:], am_start) if l.startswith("    def "))
    am_body = "".join(am_lines[am_start:am_end]).replace("        import numpy as np", "").replace("        import math", "").replace("        import mujoco", "")
    ns = dict(globals())
    ns["__file__"] = str(KOD_DIR / "pilot_playground_alt3716.py")
    exec("def initialize(self, map_doc, config, ref_ga_path, anvand_ref_residual=True):\n" + init_body + "\n" + am_body, ns)

    ev_txt = (KOD_DIR / "colab_trana_alt4890_trex_p0_omg2.py").read_text(encoding="utf-8")
    b_start = ev_txt.index("def bygg_obs_spegel_karta(")
    b_end = ev_txt.index("def make_symmetric_ppo_networks(")
    e_start = ev_txt.index("def kor_utvardering_p0ef(")
    e_end = ev_txt.index("\n\ndef ", e_start + 10)
    ev_src = ev_txt[b_start:b_end] + "\n" + ev_txt[e_start:e_end].replace("jax.random.PRNGKey(fro_bas + fr)", "None")
    exec("from __future__ import annotations\n" + ev_src, ns)
    return ns["initialize"], ns["bygg_obs_spegel_karta"], ns["kor_utvardering_p0ef"]


def _kor_en_serie(args):
    seed, fas_skift, n_prov, ar_knuff = args
    initialize, bygg_obs_spegel_karta, kor_utvardering_p0ef = _ladda_integrerad_kod()
    pkg16 = REPO_DIR / "alt6060_16arter_last"
    art = "Ankylosaurus_magniventris"
    sp = json.loads((pkg16 / "spec_alt6060_16arter.json").read_text(encoding="utf-8"))[art]
    art_dir = pkg16 / "arter" / art
    doc = json.loads((art_dir / f"{art}_mappning.json").read_text(encoding="utf-8"))
    doc["xml"] = str(art_dir / f"{art}_alt3471.xml")
    cfg6296 = json.loads((KOD_DIR / "ankylo_alt6296_parametrar.json").read_text(encoding="utf-8"))

    cfg = NS(
        ar_fyrbent=True,
        sim_dt=float(sp["sim_dt"]),
        cmd_v_norm=float(sp["cmd_v_norm"]),
        anvand_p0a_styrning=True,
        ledvis_act_scale=True,
        fram_skank_fas=-0.32,
        fram_fot_fas=0.0,
        kake_marginal_rad=float(cfg6296["jaw"]),
        hals_lyft_rad=-0.040,
        yaw_lar_kp=0.0,
        yaw_lar_kd=0.0,
        ankylo_alt6296_motor=True,
        bevara_xml_forcerange=True,
    )
    env = NS(_config=cfg, dt=0.02, n_substeps=10, sp=sp)
    initialize(env, doc, cfg, str(art_dir / f"{art}_ref_ga.npz"))
    env.mj_model = env._mj_model
    env.action_size = env.mj_model.nu
    env.observation_size = int(sp["obs"])

    # Verifiera att ursprungliga XML-momentgränser är 100 % bevarade!
    raw_m = mujoco.MjModel.from_xml_path(doc["xml"])
    assert np.array_equal(env.mj_model.actuator_forcerange, raw_m.actuator_forcerange), "XML-momentgränser ändrades!"

    pkl_path = REPO_DIR / "alt6256_fysisk_strid_v2" / "varmstart" / "ankylosaurus_alt6296_gron_params.pkl"
    assert hashlib.sha256(pkl_path.read_bytes()).hexdigest() == "abbae81c09f8a60573b5a984248fcb4bd492e71b052a4f67ab7f271eb4f7254c"
    par = tv._ladda_pkl_numpy(pkl_path)
    perm = bygg_obs_spegel_karta(env)
    inf = lambda o, k: (tv._numpy_policy_infer(par, o, *perm), None)

    v = 1.0
    lim = (0.7 * v, 1.5 * v) if ar_knuff else (v - 0.15, v + 0.15)
    r = kor_utvardering_p0ef(
        env, inf, [(v, 0.0, 0.0, *lim)] * n_prov,
        knuff_tider_dv=[(350, float(sp.get("knuff_eval_dv", 0.60)))] if ar_knuff else None,
        p90_grans=0.25 if ar_knuff else 0.12,
        max_flyg_pct=6.0 if ar_knuff else 0.5,
        z_min_grans_m=-0.008 * float(doc["hoft_m"]) if ar_knuff else -0.0081,
        kor_11punktsgrind=True,
        fro_bas=seed,
        fas_skift=fas_skift,
    )
    rows = r["fron"]
    kombi = sum(
        1 for f in rows
        if f["ok"] and f["grind11"]["godkand"] and f["huv_pct"] >= 90.0
        and abs(f["kake_max_grad"]) <= 12.0 and f["grind11"]["matt"]["led_overtramp_pct"] == 0.0
    )
    return {
        "seed": seed, "fas_skift": fas_skift, "ar_knuff": ar_knuff, "n": n_prov,
        "klara_20s": r["klara_20s"], "klara_allt": r["klara_allt"], "klara_g11": r["klara_grind11"],
        "kombi": kombi,
        "p90_medel": round(float(np.mean([max(f["p90_m_s"]) for f in rows])), 4),
        "p90_max": round(max(max(f["p90_m_s"]) for f in rows), 4),
        "jac_medel": round(float(np.mean([max(f["grind11"]["matt"]["p90_kontakt_jac_m_s"]) for f in rows])), 4),
        "flyg_max_pct": round(max(f["flyg_pct"] for f in rows), 3),
        "fram_kraft_min_pct": round(100.0 * min(min(f["grind11"]["matt"]["stod_kraft_fram_vh"]) for f in rows), 2),
        "roll_max_grad": round(max(f["grind11"]["matt"]["roll_spann_grad"] for f in rows), 3),
        "yaw_rms_max_grad": round(max(f["grind11"]["matt"]["yaw_rms_grad"] for f in rows), 3),
        "led_overtramp_max_pct": round(max(f["grind11"]["matt"]["led_overtramp_pct"] for f in rows), 4),
        "huv_min_pct": round(min(f["huv_pct"] for f in rows), 2),
    }


def main():
    ut = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("/home/hakan/varelser-arb/alt6295_gronpush/ankylo_alt6296_45prov_bevis.json")
    jobb = [
        (4858, 0.0, 10, False),
        (7280, 0.05, 10, False),
        (9112, 0.034, 10, False),
        (23013, 0.071, 10, False),
        (5880, 0.0, 5, True),
    ]
    with mp.Pool(4) as pool:
        serier = pool.map(_kor_en_serie, jobb, chunksize=1)
    rak_ok = sum(s["kombi"] for s in serier if not s["ar_knuff"])
    knuff_ok = sum(s["klara_allt"] for s in serier if s["ar_knuff"])
    max_ov = max(s["led_overtramp_max_pct"] for s in serier if not s["ar_knuff"])
    res = {
        "art": "Ankylosaurus_magniventris", "alt": "Alt 6296",
        "policy_sha256": "abbae81c09f8a60573b5a984248fcb4bd492e71b052a4f67ab7f271eb4f7254c",
        "xml_momentgranser_bevarade": True,
        "rak_kombi_godkanda": rak_ok, "rak_totalt": 40,
        "knuff_godkanda": knuff_ok, "knuff_totalt": 5,
        "rak_ledovertramp_max_pct": max_ov,
        "serier": serier,
    }
    ut.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    for s in serier:
        typ = "KNUFF" if s["ar_knuff"] else "RAK  "
        print(
            f"  [ALT 6296 {typ} seed={s['seed']:5d}] allt={s['klara_allt']}/{s['n']} g11={s['klara_g11']}/{s['n']} kombi={s['kombi']}/{s['n']} | "
            f"p90 med={s['p90_medel']:.4f} max={s['p90_max']:.4f} jac={s['jac_medel']:.4f} | "
            f"flyg={s['flyg_max_pct']:.2f}% minFram={s['fram_kraft_min_pct']:.1f}% rollMax={s['roll_max_grad']:.2f}° "
            f"yawMax={s['yaw_rms_max_grad']:.2f}° ledOvMax={s['led_overtramp_max_pct']:.2f}% huvMin={s['huv_min_pct']:.1f}%",
            flush=True,
        )
    assert rak_ok == 40 and knuff_ok == 5 and max_ov == 0.0, f"UNDERBETYG: rak={rak_ok}/40 knuff={knuff_ok}/5 over={max_ov}"
    print("ALT6296_ANKYLOSAURUS_100PCT_GRON_40_AV_40_OCH_5_AV_5_OK", flush=True)


if __name__ == "__main__":
    main()
