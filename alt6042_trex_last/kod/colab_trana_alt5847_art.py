#!/usr/bin/env python3
"""Alt 5847 (Rorelser): Generell tvåbent 500–1000 Hz MuJoCo Warp P0-tränare för de 7 nya låsta
Alt 5835-skeletten (Tyrannosaurus_rex 9 146 kg + 6 dromaeosaurider) med upplåsta armar, händer,
klor, kraft_nm och följsam hals-/svansrörlighet (Omgång 1 utan varmstartsbroms)."""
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
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.training.agents.ppo import train as brax_ppo
from mujoco_playground._src import wrapper as pg_wrapper

KOD_DIR = Path(__file__).resolve().parent
PKG_DIR = KOD_DIR.parent
sys.path.insert(0, str(KOD_DIR))

import alt4759_art_miljo as am
import colab_trana_alt4890_trex_p0_omg2 as b2
import pilot_playground_alt3716 as pp


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    art = args[0]
    timesteps = int(args[1]) if len(args) > 1 else 26_214_400
    num_envs = int(args[2]) if len(args) > 2 else 1024
    lr = 2.0e-4
    ent = 0.002
    num_evals = 10
    knuff_prob = 0.45
    seed = 5847
    mjx_impl = "warp"
    naconmax = 32768
    njmax = 160
    warmstart_path = ""
    tvabent_glid_ledbroms = False
    alt6058_rak_andel = 0.0
    knuff_min = 0.40
    knuff_max = 0.80
    aktivera_knuff = True
    restore_value_fn = False
    eval_ws = False
    v_eval_override = None
    rak_v_mal = None
    steg2_granser = False
    fram_skank_fas = 0.0
    fram_fot_fas = 0.0
    fyrbent_flyg_kostnad = 0.0
    kake_marginal_rad = 0.0
    yaw_lar_kp = 0.0
    yaw_lar_kd = 0.0
    yaw_lar_cos = 0.0
    hals_lyft_rad = -0.040
    ankylo_alt6296_motor = False
    bevara_xml_forcerange = False
    p01_alla_arter = False
    solref_kontakt_t = 0.0
    zfix_v2 = False
    feet_slip_mult = 1.0
    jnt_lim_mult = 1.0
    glid_frekv_w = 0.0
    glid_kant_w = 0.0
    arm_skarp = False
    fyrbent_rak_w = 0.0
    fot_svans_marg_10 = False
    fyrbent_rygg_stod = False
    # Håkans fasta krav 2026-12-27: lugnt synfält, balansreflex i halsen och lugn ryggradsmall PÅ som standard i all ny träning!
    alt6712_hals_stab = True
    alt6712_blick_prob = 0.25
    huvud_blick_stab_w = 6.0
    lugn_rygg_ref_max_rad = 0.006
    fyrbent_hoft_hojd_w = 0.0
    # Håkans beslut Alt 6838 + Alt 6842 (2026-12-27): tramp-spärr, stillastående, svingryck och höftsänkning PÅ som standard!
    alt6838_tramp_w = 14.0
    alt6838_stilla_w = 6.0
    alt6842_sving_w = 4.0
    alt6842_hoft_ryck_w = 8.0
    # Håkans beslut Alt 6867 (2026-12-27): trygg elefant-/noshörningsgång för tunga fyrbenta (>= 500 kg, valbart överridbar)
    alt6867_enfot_w = None
    alt6867_trefot_w = None
    alt6867_roll_w = None
    alt6867_duns_w = None
    alt6867_frigang_w = None
    alt6867_elefant_fas = False
    alt6956_fart_stod = False
    glb_forprov = None
    snabb_cgrind = False
    ref_ga_override = None
    tag = "alt5847"
    spec_file = "spec_7arter_alt5847.json"
    pkg_dir = PKG_DIR
    out_dir = Path(f"/content/work_alt5847_{art.lower()}")

    for a in sys.argv[1:]:
        if a.startswith("--lr="): lr = float(a.split("=", 1)[1])
        elif a.startswith("--ent="): ent = float(a.split("=", 1)[1])
        elif a.startswith("--num-evals="): num_evals = int(a.split("=", 1)[1])
        elif a.startswith("--knuff-prob="): knuff_prob = float(a.split("=", 1)[1])
        elif a.startswith("--knuff-min="): knuff_min = float(a.split("=", 1)[1])
        elif a.startswith("--knuff-max="): knuff_max = float(a.split("=", 1)[1])
        elif a == "--ingen-knuff": aktivera_knuff = False
        elif a == "--restore-value-fn": restore_value_fn = True
        elif a == "--eval-ws": eval_ws = True
        elif a.startswith("--v-eval="): v_eval_override = float(a.split("=", 1)[1])
        elif a.startswith("--rak-v-mal="): rak_v_mal = float(a.split("=", 1)[1])
        elif a == "--steg2-granser": steg2_granser = True
        elif a.startswith("--fram-skank-fas="): fram_skank_fas = float(a.split("=", 1)[1])
        elif a.startswith("--fram-fot-fas="): fram_fot_fas = float(a.split("=", 1)[1])
        elif a.startswith("--fyrbent-flyg-kostnad="): fyrbent_flyg_kostnad = float(a.split("=", 1)[1])
        elif a.startswith("--kake-marginal="): kake_marginal_rad = float(a.split("=", 1)[1])
        elif a.startswith("--yaw-lar-kp="): yaw_lar_kp = float(a.split("=", 1)[1])
        elif a.startswith("--yaw-lar-kd="): yaw_lar_kd = float(a.split("=", 1)[1])
        elif a.startswith("--yaw-lar-cos="): yaw_lar_cos = float(a.split("=", 1)[1])
        elif a.startswith("--hals-lyft="): hals_lyft_rad = float(a.split("=", 1)[1])
        elif a == "--ankylo-alt6296-motor": ankylo_alt6296_motor = True
        elif a == "--bevara-xml-forcerange": bevara_xml_forcerange = True
        elif a == "--p01-alla-arter": p01_alla_arter = True
        elif a.startswith("--solref-kontakt="): solref_kontakt_t = float(a.split("=", 1)[1])
        elif a == "--zfix-v2": zfix_v2 = True
        elif a.startswith("--feet-slip-mult="): feet_slip_mult = float(a.split("=", 1)[1])
        elif a.startswith("--jnt-lim-mult="): jnt_lim_mult = float(a.split("=", 1)[1])
        elif a.startswith("--glid-frekv-w="): glid_frekv_w = float(a.split("=", 1)[1])
        elif a.startswith("--glid-kant-w="): glid_kant_w = float(a.split("=", 1)[1])
        elif a == "--arm-skarp": arm_skarp = True
        elif a.startswith("--fyrbent-rak-w="): fyrbent_rak_w = float(a.split("=", 1)[1])
        elif a == "--fot-svans-marg-10": fot_svans_marg_10 = True
        elif a == "--fyrbent-rygg-stod": fyrbent_rygg_stod = True
        elif a == "--alt6712-hals-stab": alt6712_hals_stab = True
        elif a == "--ingen-hals-stab": alt6712_hals_stab = False
        elif a.startswith("--alt6712-blick-prob="): alt6712_blick_prob = float(a.split("=", 1)[1])
        elif a.startswith("--huvud-blick-w="): huvud_blick_stab_w = float(a.split("=", 1)[1])
        elif a.startswith("--lugn-rygg-max-rad="): lugn_rygg_ref_max_rad = float(a.split("=", 1)[1])
        elif a.startswith("--fyrbent-hoft-hojd-w="): fyrbent_hoft_hojd_w = float(a.split("=", 1)[1])
        elif a.startswith("--alt6838-tramp-w="): alt6838_tramp_w = float(a.split("=", 1)[1])
        elif a.startswith("--alt6838-stilla-w="): alt6838_stilla_w = float(a.split("=", 1)[1])
        elif a.startswith("--alt6842-sving-w="): alt6842_sving_w = float(a.split("=", 1)[1])
        elif a.startswith("--alt6842-hoft-ryck-w="): alt6842_hoft_ryck_w = float(a.split("=", 1)[1])
        elif a.startswith("--alt6867-enfot-w="): alt6867_enfot_w = float(a.split("=", 1)[1])
        elif a.startswith("--alt6867-trefot-w="): alt6867_trefot_w = float(a.split("=", 1)[1])
        elif a.startswith("--alt6867-roll-w="): alt6867_roll_w = float(a.split("=", 1)[1])
        elif a.startswith("--alt6867-duns-w="): alt6867_duns_w = float(a.split("=", 1)[1])
        elif a.startswith("--alt6867-frigang-w="): alt6867_frigang_w = float(a.split("=", 1)[1])
        elif a == "--alt6867-elefant-fas": alt6867_elefant_fas = True
        elif a == "--alt6956-fart-stod": alt6956_fart_stod = True
        elif a.startswith("--glb-forprov="): glb_forprov = a.split("=", 1)[1]
        elif a == "--snabb-cgrind": snabb_cgrind = True
        elif a.startswith("--ref-ga="): ref_ga_override = a.split("=", 1)[1]
        elif a.startswith("--seed="): seed = int(a.split("=", 1)[1])
        elif a.startswith("--impl="): mjx_impl = a.split("=", 1)[1].lower()
        elif a.startswith("--naconmax="): naconmax = int(a.split("=", 1)[1])
        elif a.startswith("--njmax="): njmax = int(a.split("=", 1)[1])
        elif a.startswith("--out-dir="): out_dir = Path(a.split("=", 1)[1])
        elif a.startswith("--warmstart="): warmstart_path = a.split("=", 1)[1]
        elif a == "--tvabent-glid-ledbroms": tvabent_glid_ledbroms = True
        elif a.startswith("--alt6058-rak-andel="): alt6058_rak_andel = float(a.split("=", 1)[1])
        elif a.startswith("--tag="): tag = a.split("=", 1)[1]
        elif a.startswith("--spec="): spec_file = a.split("=", 1)[1]
        elif a.startswith("--pkg-dir="): pkg_dir = Path(a.split("=", 1)[1])

    out_dir.mkdir(parents=True, exist_ok=True)
    specs = json.loads((pkg_dir / spec_file).read_text(encoding="utf-8"))
    assert art in specs, f"Okänd art {art}, val: {list(specs.keys())}"
    sp = specs[art]
    sim_dt = float(sp["sim_dt"])
    ar_fyrbent = bool(sp.get("ar_fyrbent", False))

    art_dir = pkg_dir / "arter" / art
    xml_p0 = art_dir / f"{art}_alt5847_p0.xml"
    xml_path = str(xml_p0 if xml_p0.is_file() else (art_dir / f"{art}_alt3471.xml"))
    map_path = str(art_dir / f"{art}_mappning.json")
    ref_ga = str(Path(ref_ga_override)) if ref_ga_override else str(art_dir / f"{art}_ref_ga.npz")
    assert Path(ref_ga).is_file(), f"Saknar ref_ga: {ref_ga}"
    map_doc = json.loads(Path(map_path).read_text(encoding="utf-8"))
    map_doc["xml"] = xml_path
    hoft_m = float(map_doc["hoft_m"])
    _tung_fyr = bool(ar_fyrbent and float(map_doc["massa_kg"]) >= 500.0)
    if alt6867_enfot_w is None: alt6867_enfot_w = 45.0 if _tung_fyr else 0.0
    if alt6867_trefot_w is None: alt6867_trefot_w = 18.0 if _tung_fyr else 0.0
    if alt6867_roll_w is None: alt6867_roll_w = 16.0 if _tung_fyr else 0.0
    if alt6867_duns_w is None: alt6867_duns_w = 12.0 if _tung_fyr else 0.0
    if alt6867_frigang_w is None: alt6867_frigang_w = 10.0 if _tung_fyr else 0.0

    print(f"=== {tag.upper()} (Rorelser): {art} | fyrbent={ar_fyrbent} | massa={map_doc['massa_kg']:.1f} kg | nu={sp['nu']} | sim_dt={sim_dt} | impl={mjx_impl} | glid={tvabent_glid_ledbroms} | ws={bool(warmstart_path)} ===", flush=True)
    print(f"JAX devices: {jax.devices()} | mujoco={mujoco.__version__}", flush=True)

    cfg_train = am.make_alt4759_art_config(
        ar_fyrbent=ar_fyrbent, v_min=sp["v_min"], v_max=sp["v_max"], sim_dt=sim_dt, ctrl_dt=0.02,
        wz_max=0.35, cmd_v_norm=sp["cmd_v_norm"], aktivera_knuff=aktivera_knuff,
        knuff_min=knuff_min, knuff_max=knuff_max, knuff_prob=knuff_prob, v_rask_cmd=sp["v_rask"],
        mjx_impl=mjx_impl, naconmax=naconmax, njmax=njmax, tvabent_glid_ledbroms=tvabent_glid_ledbroms,
        alt6058_rak_andel=alt6058_rak_andel, rak_v_mal=rak_v_mal,
        fram_skank_fas=fram_skank_fas, fram_fot_fas=fram_fot_fas,
        fyrbent_flyg_kostnad=fyrbent_flyg_kostnad, kake_marginal_rad=kake_marginal_rad,
        yaw_lar_kp=yaw_lar_kp, yaw_lar_kd=yaw_lar_kd, yaw_lar_cos=yaw_lar_cos, hals_lyft_rad=hals_lyft_rad,
        ankylo_alt6296_motor=ankylo_alt6296_motor, bevara_xml_forcerange=bevara_xml_forcerange,
        p01_alla_arter=p01_alla_arter, solref_kontakt_t=solref_kontakt_t, zfix_v2=zfix_v2, feet_slip_mult=feet_slip_mult, jnt_lim_mult=jnt_lim_mult,
        glid_frekv_w=glid_frekv_w, glid_kant_w=glid_kant_w, arm_skarp=arm_skarp, fyrbent_rak_w=fyrbent_rak_w, fot_svans_marg_10=fot_svans_marg_10, fyrbent_rygg_stod=fyrbent_rygg_stod,
        alt6712_hals_stab=alt6712_hals_stab, alt6712_blick_prob=alt6712_blick_prob,
        fyrbent_hoft_hojd_w=fyrbent_hoft_hojd_w,
        huvud_blick_stab_w=huvud_blick_stab_w, lugn_rygg_ref_max_rad=lugn_rygg_ref_max_rad,
        alt6838_tramp_w=alt6838_tramp_w, alt6838_stilla_w=alt6838_stilla_w,
        alt6842_sving_w=alt6842_sving_w, alt6842_hoft_ryck_w=alt6842_hoft_ryck_w,
        alt6867_enfot_w=alt6867_enfot_w, alt6867_trefot_w=alt6867_trefot_w,
        alt6867_roll_w=alt6867_roll_w, alt6867_duns_w=alt6867_duns_w, alt6867_frigang_w=alt6867_frigang_w,
        alt6867_elefant_fas=alt6867_elefant_fas,
        alt6956_fart_stod=alt6956_fart_stod,
    )
    # Alt 6291 (Astra Omg3 §5.4): cfg_eval får SAMMA rak_v_mal, alt6058_rak_andel och styrflaggor som cfg_train!
    cfg_eval = am.make_alt4759_art_config(
        ar_fyrbent=ar_fyrbent, v_min=sp["v_min"], v_max=sp["v_max"], sim_dt=sim_dt, ctrl_dt=0.02,
        wz_max=0.35, cmd_v_norm=sp["cmd_v_norm"], aktivera_knuff=False, v_rask_cmd=sp["v_rask"],
        mjx_impl=mjx_impl, naconmax=max(4096, naconmax // 4), njmax=njmax, tvabent_glid_ledbroms=tvabent_glid_ledbroms,
        alt6058_rak_andel=alt6058_rak_andel, rak_v_mal=rak_v_mal,
        fram_skank_fas=fram_skank_fas, fram_fot_fas=fram_fot_fas,
        fyrbent_flyg_kostnad=fyrbent_flyg_kostnad, kake_marginal_rad=kake_marginal_rad,
        yaw_lar_kp=yaw_lar_kp, yaw_lar_kd=yaw_lar_kd, yaw_lar_cos=yaw_lar_cos, hals_lyft_rad=hals_lyft_rad,
        ankylo_alt6296_motor=ankylo_alt6296_motor, bevara_xml_forcerange=bevara_xml_forcerange,
        p01_alla_arter=p01_alla_arter, solref_kontakt_t=solref_kontakt_t, zfix_v2=zfix_v2, feet_slip_mult=feet_slip_mult, jnt_lim_mult=jnt_lim_mult,
        glid_frekv_w=glid_frekv_w, glid_kant_w=glid_kant_w, arm_skarp=arm_skarp, fyrbent_rak_w=fyrbent_rak_w, fot_svans_marg_10=fot_svans_marg_10, fyrbent_rygg_stod=fyrbent_rygg_stod,
        alt6712_hals_stab=alt6712_hals_stab, alt6712_blick_prob=0.0,
        fyrbent_hoft_hojd_w=fyrbent_hoft_hojd_w,
        huvud_blick_stab_w=huvud_blick_stab_w, lugn_rygg_ref_max_rad=lugn_rygg_ref_max_rad,
        alt6838_tramp_w=alt6838_tramp_w, alt6838_stilla_w=alt6838_stilla_w,
        alt6842_sving_w=alt6842_sving_w, alt6842_hoft_ryck_w=alt6842_hoft_ryck_w,
        alt6867_enfot_w=alt6867_enfot_w, alt6867_trefot_w=alt6867_trefot_w,
        alt6867_roll_w=alt6867_roll_w, alt6867_duns_w=alt6867_duns_w, alt6867_frigang_w=alt6867_frigang_w,
        alt6867_elefant_fas=alt6867_elefant_fas,
        alt6956_fart_stod=alt6956_fart_stod,
    )
    if "--trex-d58-motor" in sys.argv or "--trex-motor-alltid" in sys.argv:
        if art != "Tyrannosaurus_rex" or rak_v_mal != 1.30 or not steg2_granser:
            raise ValueError("Motorn kräver T. rex D58 Steg 2 vid 1,30 m/s")
        if hashlib.sha256(Path(ref_ga).read_bytes()).hexdigest() != "8a0e98d23bf196b1ed8fa7afbd9e8fb4c80101e4d5d0d11e5a220d433aaea9b2":
            raise ValueError("Fel referens")
        cfg_train.trex_d58_motor = cfg_eval.trex_d58_motor = True
        if "--trex-motor-alltid" in sys.argv:
            cfg_train.trex_d58_motor_alltid = cfg_eval.trex_d58_motor_alltid = True
    env = am.Alt4759ArtEnv(map_doc, cfg_train, ref_ga_path=ref_ga, anvand_ref_residual=True)
    eval_env = am.Alt4759ArtEnv(map_doc, cfg_eval, ref_ga_path=ref_ga, anvand_ref_residual=True)
    if getattr(cfg_train, "trex_d58_motor", False):
        names = [f"act_bak_{led}_{sida}_{axel}" for sida in ("H","V")
                 for led,axel in (("lar","pitch"),("lar","roll"),("lar","yaw"),("skank","pitch"),("fot","pitch"),("fot","roll"))]
        if [env.mj_model.actuator(i).name for i in range(12)] != names:
            raise ValueError("Fel ledordning för D58")
    assert str(env.mjx_model.impl.value).lower() == mjx_impl
    if ar_fyrbent or p01_alla_arter:
        _kv_chk = -env.mj_model.actuator_biasprm[:, 2]
        _exp_arm = env._orig_armature[6:] + float(env.mj_model.opt.timestep) * _kv_chk
        assert int(env.mj_model.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_EULER), "P0.1 integrator saknas i MjModel!"
        assert float(np.max(np.abs(env.mj_model.dof_armature[6:] - _exp_arm))) < 1e-6, "P0.1 armature fel i MjModel!"
        assert int(np.asarray(env.mjx_model.opt.integrator).reshape(-1)[0]) == int(mujoco.mjtIntegrator.mjINT_EULER), "P0.1 integrator saknas i Warp!"
        assert float(np.max(np.abs(np.asarray(env.mjx_model.dof_armature).reshape(-1)[6:] - _exp_arm))) < 1e-4, "P0.1 armature fel i Warp!"
        print(f"  [AUDIT P0.1+Warp] {art}: integrator=EULER, armature 1x GRÖN (max_diff_warp={float(np.max(np.abs(np.asarray(env.mjx_model.dof_armature).reshape(-1)[6:] - _exp_arm))):.2e})", flush=True)
    if solref_kontakt_t > 0.0:
        _gids_s = [int(mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "mark_plan"))] + [int(g) for g in np.where(env.mj_model.geom_contype == 2)[0]]
        assert np.allclose(env.mj_model.geom_solref[_gids_s], np.array([[solref_kontakt_t, 1.0]] * len(_gids_s)), atol=1e-9), "solref fel i MjModel!"
        _msol = np.asarray(env.mjx_model.geom_solref)
        if _msol.ndim == 3:
            _msol = _msol[0]
        assert np.allclose(_msol[_gids_s], np.array([[solref_kontakt_t, 1.0]] * len(_gids_s)), atol=1e-6), "solref fel i Warp!"
        print(f"  [AUDIT solref+Warp] {art}: {len(_gids_s)} kontaktgeometrier=[{solref_kontakt_t}, 1.0] GRÖN", flush=True)
    if bevara_xml_forcerange:
        _raw_m = mujoco.MjModel.from_xml_path(xml_path)
        assert np.array_equal(env.mj_model.actuator_forcerange, _raw_m.actuator_forcerange), "XML forcerange ändrades!"
    o_perm, o_sign, a_perm, a_sign = b2.bygg_obs_spegel_karta(env)

    ok_k1 = pp.k1_cpu_nollprov(env, f"{art}_Alt5847", sp["v_ref"])
    assert ok_k1, f"STOPP: K1 CPU-nollprov RÖD för {art}!"

    # Alt 6842 (#6 + #7): automatisk vikt-fysik-audit + valfri 5-sekunders GLB-modellkoll FÖRE GPU-start
    import alt6842_skyddsstandard as _s6842
    _res_vikt = _s6842.validera_vikt_anpassad_xml(xml_path)
    assert _res_vikt["godkand"], _res_vikt.get("fel", "STOPP Alt 6842 #7")
    print(f"  [AUDIT Alt6842 #7 vikt-fysik] {art}: massa={_res_vikt['massa_kg']}kg dt={_res_vikt['sim_dt']} kp_med/mgh={_res_vikt['kp_med_per_mgh']} GRÖN", flush=True)
    if glb_forprov:
        _res_glb = _s6842.forprov_modell_5s(glb_forprov, map_doc)
        assert _res_glb["godkand"], _res_glb.get("fel", "STOPP Alt 6842 #6")
        print(f"  [AUDIT Alt6842 #6 5s-modell] {art}: ben={_res_glb['antal_ben']} oviktade={_res_glb['oviktade_horn']} sula={_res_glb['sula_avvik_mm']}mm GRÖN", flush=True)

    make_networks = functools.partial(
        b2.make_symmetric_ppo_networks,
        o_perm=o_perm, o_sign=o_sign, a_perm=a_perm, a_sign=a_sign,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )

    t0 = time.time()
    slug = art.lower()
    out_best = str(out_dir / f"{slug}_{tag}_best_params.pkl")
    out_last = str(out_dir / f"{slug}_{tag}_last_params.pkl")
    meta_path = str(out_dir / f"{slug}_{tag}_meta.json")
    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(exist_ok=True)

    restore_params = None
    if warmstart_path:
        ws_p = Path(warmstart_path)
        if not ws_p.is_absolute():
            ws_p = PKG_DIR / warmstart_path
        assert ws_p.is_file(), f"Saknar warmstart-fil: {ws_p}"
        with open(ws_p, "rb") as f:
            restore_params = pickle.load(f)
        print(f"  [{tag}-{slug}] Laddade varmstart från {ws_p}", flush=True)

    best_rew = [-1e9]
    best_step = [0]
    hist = []
    step_to_pkl: dict[int, str] = {}
    snap_paths: list[tuple[str, str]] = []
    eval_cnt = [0]
    last_step_seen = [0]
    snap_evals = ({4, 7, 9} if snabb_cgrind else set(range(2, num_evals + 1))) if steg2_granser else {4, 6, 8}

    def save_ckpt(current_step, make_policy, params):
        eval_cnt[0] += 1
        step_i = int(current_step)
        last_step_seen[0] = step_i
        with open(out_last + ".tmp", "wb") as f: pickle.dump(params, f)
        os.replace(out_last + ".tmp", out_last)
        sp_all = str(snap_dir / f"step_{step_i:09d}.pkl")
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
        print(f"  [{tag}-{slug}] step={step_i:>10,d} ({time.time()-t0:5.0f}s) eval_rew={rew:+8.2f} ep_len={elen:6.1f}", flush=True)
        if rew >= best_rew[0] or not os.path.isfile(out_best):
            best_rew[0] = rew
            best_step[0] = step_i
            src_pkl = step_to_pkl.get(step_i, out_last)
            if os.path.isfile(src_pkl):
                shutil.copy2(src_pkl, out_best)
        Path(meta_path).write_text(json.dumps({
            "alt": f"Alt 5847 / Alt 5835 ({art}, med upplåsta armar+kraft_nm)",
            "art": art, "mjx_impl": mjx_impl, "obs_dim": int(env.observation_size),
            "action_dim": int(env.action_size), "sim_dt": sim_dt,
            "actual_timesteps": step_i, "target_timesteps": timesteps,
            "best_step": best_step[0], "best_eval_reward": best_rew[0],
            "tid_s": round(time.time() - t0, 1), "hist": hist,
        }, indent=2, ensure_ascii=False), encoding="utf-8")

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
    print(f"  [{tag}-{slug}] TRÄNING KLAR på {time.time()-t0:.1f}s | best_rew={best_rew[0]:+.2f}", flush=True)

    # C-utvärdering på ev. varmstart (step0), snap_*, best och last (10 rak + 5 knuffar)
    v_ref = float(v_eval_override) if v_eval_override is not None else (float(rak_v_mal) if rak_v_mal is not None else float(sp["v_ref"]))
    p90_g = 0.12 if steg2_granser else 0.14
    flyg_g = 0.5 if steg2_granser else 4.0
    zmin_g = -0.0081 if steg2_granser else (-0.004 * hoft_m)
    v_lo_g = (v_ref - 0.15) if steg2_granser else (0.80 * v_ref)
    v_hi_g = (v_ref + 0.15) if steg2_granser else (1.20 * v_ref)
    fro_rak = 4858 if steg2_granser else 5871
    kake_stangd_grad = math.degrees(float(eval_env._p0a_idx.get("kake_stangd_rad", 0.0)))
    utfall = {}
    kand_list = ([("ws0", warmstart_path)] if (eval_ws and warmstart_path) else []) + snap_paths + [("best", out_best), ("last", out_last)]
    for etikett, pkl_p in kand_list:
        if not os.path.isfile(pkl_p):
            continue
        inf = jax.jit(make_inf(pickle.load(open(pkl_p, "rb")), deterministic=True))
        r_rak = b2.kor_utvardering_p0ef(
            eval_env, inf, [(v_ref, 0.0, 0.0, v_lo_g, v_hi_g)] * 10,
            p90_grans=p90_g, max_flyg_pct=flyg_g, z_min_grans_m=zmin_g,
            kor_11punktsgrind=True, fro_bas=fro_rak,
        )
        r_knuff = b2.kor_utvardering_p0ef(
            eval_env, inf, [(v_ref, 0.0, 0.0, 0.70 * v_ref, 1.50 * v_ref)] * 5,
            knuff_tider_dv=[(350, float(sp.get("knuff_eval_dv", 0.60)))],
            p90_grans=0.25, max_flyg_pct=6.0, z_min_grans_m=-0.008 * hoft_m,
            fro_bas=5880,
        )
        p90s = [max(f["p90_m_s"]) for f in r_rak["fron"] if f["steg"] >= 100 and max(f["p90_m_s"]) < 50]
        p90_m = round(float(np.mean(p90s)), 4) if p90s else 9.9
        v_snitt_m = round(float(np.mean([f.get("v_snitt", 0.0) for f in r_rak["fron"]])), 3)
        arm_m = round(float(max((f.get("arm_max_spann_grad", 0.0) for f in r_rak["fron"]), default=0.0)), 2)
        huv_m = round(float(np.mean([f.get("huv_pct", 0.0) for f in r_rak["fron"]])), 1)
        kake_m = round(float(max((f.get("kake_max_grad", 0.0) for f in r_rak["fron"]), default=0.0)), 2)
        # Alt 6218 (Astra 6.3): artspecifikt käkkrav + redovisa både klara_allt och kombi!
        def _kake_ok(kg):
            if kake_stangd_grad < -5.0:
                return kg <= (kake_stangd_grad + 3.0)
            return abs(kg) <= 12.0
        kombi = sum(
            1 for f in r_rak["fron"]
            if f["ok"] and f["grind11"]["godkand"] and f.get("huv_pct", 0.0) >= 90.0
            and f["grind11"]["matt"].get("led_overtramp_pct", 99.0) == 0.0
            and (ar_fyrbent or f.get("arm_max_spann_grad", 99.0) <= 12.0)
            and _kake_ok(f.get("kake_max_grad", 0.0))
        )
        p90_max_m = round(float(max((max(f["p90_m_s"]) for f in r_rak["fron"]), default=9.9)), 4)
        ov_max_m = round(float(max((f["grind11"]["matt"].get("led_overtramp_pct", 99.0) for f in r_rak["fron"]), default=99.0)), 4)
        # Alt 6504 (Astra P4): strikt fullgodkännandevillkor inkl. samtliga 5 knuffar + p90_max + noll ledövertramp
        gron_allt = bool(
            kombi == 10
            and int(r_knuff["klara_allt"]) == 5
            and p90_max_m <= p90_g
            and ov_max_m == 0.0
        )
        utfall[etikett] = {
            "rak": r_rak, "knuff": r_knuff, "p90_snitt": p90_m, "p90_max": p90_max_m,
            "led_overtramp_max_pct": ov_max_m, "v_snitt": v_snitt_m,
            "arm_max_grad": arm_m, "huv_snitt_pct": huv_m, "kake_max_grad": kake_m,
            "klara_allt": r_rak["klara_allt"], "kombi_godkanda": kombi, "gron": gron_allt,
        }
        print(
            f"  [{art} {etikett:7s}] rak20s={r_rak['klara_20s']}/10 allt={r_rak['klara_allt']}/10 "
            f"g11={r_rak['klara_grind11']}/10 kombi={kombi}/10 knuff={r_knuff['klara_20s']}/5(ok={r_knuff['klara_allt']}/5) "
            f"v={v_snitt_m} p90={p90_m}(max={p90_max_m}) ovMax={ov_max_m}% huv={huv_m}% arm={arm_m}° kake={kake_m}° gron={gron_allt}",
            flush=True,
        )
    # Alt 6311 + Alt 6504 (Astra P4): rangordna fullgodkända först, sedan kombi, sedan godkända knuffar!
    c_kand = [(et, p) for et, p in kand_list if et in utfall and et != "ws0" and os.path.isfile(p)]
    if c_kand:
        def _c_score(item):
            u = utfall[item[0]]
            return (
                int(u.get("gron", False)),
                int(u["kombi_godkanda"]),
                int(u["knuff"]["klara_allt"]),
                int(u["klara_allt"]),
                int(u["rak"]["klara_20s"]),
                int(u["rak"]["klara_grind11"]),
                -float(u["p90_max"]),
            )
        b_et, b_pkl = max(c_kand, key=_c_score)
        out_cbest = str(out_dir / f"{slug}_{tag}_cgrind_best_params.pkl")
        shutil.copy2(b_pkl, out_cbest)
        utfall["_cgrind_vinnare"] = b_et
        print(f"  [{art}] C-GRIND VINNARE: {b_et} -> {out_cbest} (kombi={utfall[b_et]['kombi_godkanda']}/10, allt={utfall[b_et]['klara_allt']}/10, g11={utfall[b_et]['rak']['klara_grind11']}/10, p90={utfall[b_et]['p90_snitt']})", flush=True)
    (out_dir / f"{slug}_{tag}_eval.json").write_text(json.dumps(utfall, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"KLAR_{tag.upper()}_{art.upper()}", flush=True)


if __name__ == "__main__":
    main()
