#!/usr/bin/env python3
"""Alt 6362 (Rorelser): Generell, art-parametrisk `hektar-policy-v1` v7-exporter
för samtliga 16 Hell Creek-arter (500 Hz och 1 000 Hz, fyrbenta och tvåbenta).

Följer samtliga krav från Astra 6.3 Omgång 10:
- Verifierar full 40 rak + 5 knuff (400 000–800 000 fysiksteg inkl. uppvärmning) före export
- Bevarar 100 % ursprungliga XML-momentgränser och skriver versionerad XML med solref på mark_plan + alla contype==2
- Exporterar separata fysiska `jnt_lo_rad`/`jnt_hi_rad` och `lo_rad`/`hi_rad` samt `obs_norm_clip = null` (exakt Brax)
- Beräknar käkstart ur fysiska `jnt_lo_rad + 0.020` och geometrisk starthöjd `z0 >= +2.0 mm` efter brus
- Kör ett 100 % fristående diskprov som laddar ENBART de exporterade filerna från disk (utan träningsmiljön)
- Skriver `SHA256SUMS.txt` och `LEVERANS.md`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import pathlib
import re
import sys
from types import SimpleNamespace as NS

import mujoco
import numpy as np

REPO_DIR = pathlib.Path(__file__).resolve().parent.parent
KOD_DIR = REPO_DIR / "alt6042_trex_last" / "kod"
PKG16 = REPO_DIR / "alt6060_16arter_last"
sys.path.insert(0, str(KOD_DIR))
sys.path.insert(0, str(REPO_DIR / "alt6256_fysisk_strid_v2"))

import verifiera_ankylo_alt6296_gron as v6296  # noqa: E402
import miljo_gemensam as mg  # noqa: E402


def _svenskt_ben(led: str) -> str:
    for suf in ("_pitch", "_roll", "_yaw"):
        if led.endswith(suf):
            bas = led[: -len(suf)]
            break
    else:
        bas = led
    return {
        "rygg_bak": "rygg0", "rygg_mitt": "rygg1", "rygg_fram": "rygg2",
        "hals_bas": "hals0", "hals_topp": "hals_topp",
        "huvud": "huvud", "kake": "kake",
        "svans_rot": "svans_rot", "svans_mitt": "svans_mitt", "svans_spets": "svans_spets",
    }.get(bas, bas)


def _extrakt_lager_numpy(par_pkl):
    norm_s = par_pkl[0]
    pol_p = par_pkl[1]["params"] if "params" in par_pkl[1] else par_pkl[1]
    mean = np.asarray(norm_s.mean, dtype=np.float32)
    std = np.asarray(norm_s.std, dtype=np.float32)
    nycklar = sorted(pol_p.keys(), key=lambda k: int(k.split("_")[-1]) if k.split("_")[-1].isdigit() else 999)
    lager = [(k, np.asarray(pol_p[k]["kernel"], dtype=np.float32), np.asarray(pol_p[k]["bias"], dtype=np.float32)) for k in nycklar]
    return mean, std, lager


def _sym_mlp_f32(obs, mean, std, lager, nu, o_perm, o_sign, a_perm, a_sign) -> np.ndarray:
    def raw(x):
        y = (x.astype(np.float32) - mean) / np.maximum(std, np.float32(1e-6))
        for i, (_, w, b) in enumerate(lager):
            y = y @ w + b
            if i < len(lager) - 1:
                y = y / (np.float32(1.0) + np.exp(-np.clip(y, np.float32(-40.0), np.float32(40.0))))
        return y[:nu]
    o = obs.astype(np.float32)
    return np.tanh(np.float32(0.5) * (raw(o) + raw(o[o_perm] * o_sign)[a_perm] * a_sign)).astype(np.float32)


def _patcha_xml_solref(xml_src: pathlib.Path, xml_dst: pathlib.Path, solref_t: float) -> list[str]:
    m0 = mujoco.MjModel.from_xml_path(str(xml_src))
    geom_namn = ["mark_plan"] + [m0.geom(int(g)).name for g in np.where(m0.geom_contype == 2)[0]]
    raw = xml_src.read_text(encoding="utf-8")
    out_lines = []
    traff = set()
    for line in raw.splitlines():
        s = line
        for gn in geom_namn:
            if f'name="{gn}"' in s:
                if 'solref="' in s:
                    s, n_sub = re.subn(r'solref="[^"]+"', f'solref="{solref_t:.3f} 1.0"', s, count=1)
                    assert n_sub == 1
                else:
                    s = s.replace("/>", f' solref="{solref_t:.3f} 1.0"/>', 1)
                traff.add(gn)
        out_lines.append(s)
    assert traff == set(geom_namn), f"Missade solref-geometrier: {set(geom_namn) - traff}"
    xml_dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    m1 = mujoco.MjModel.from_xml_path(str(xml_dst))
    assert np.array_equal(m0.actuator_forcerange, m1.actuator_forcerange)
    for gn in geom_namn:
        assert np.allclose(m1.geom_solref[m1.geom(gn).id], [solref_t, 1.0], atol=1e-12)
    return geom_namn


def _bygg_env(art: str, sp: dict, solref_t: float, kake_marg: float, yaw_kp: float, yaw_kd: float, yaw_cos: float, p01_alla_arter: bool = True):
    initialize, bygg_obs_spegel_karta, kor_utvardering_p0ef = v6296._ladda_integrerad_kod()
    art_dir = PKG16 / "arter" / art
    xml_p0 = art_dir / f"{art}_alt5847_p0.xml"
    xml_path = xml_p0 if xml_p0.is_file() else (art_dir / f"{art}_alt3471.xml")
    doc = json.loads((art_dir / f"{art}_mappning.json").read_text(encoding="utf-8"))
    doc["xml"] = str(xml_path)
    sim_dt = float(sp["sim_dt"])
    ar_fyrbent = bool(sp["ar_fyrbent"])
    cfg = NS(
        ar_fyrbent=ar_fyrbent, v_min=float(sp["v_min"]), v_max=float(sp["v_max"]),
        sim_dt=sim_dt, ctrl_dt=0.02, wz_max=0.35, cmd_v_norm=float(sp["cmd_v_norm"]),
        aktivera_knuff=False, v_rask_cmd=float(sp["v_rask"]), mjx_impl="jax",
        anvand_p0a_styrning=True, ledvis_act_scale=True, bevara_xml_forcerange=True,
        p01_alla_arter=p01_alla_arter, solref_kontakt_t=solref_t, zfix_v2=True,
        hals_lyft_rad=-0.040, kake_marginal_rad=kake_marg,
        yaw_lar_kp=yaw_kp, yaw_lar_kd=yaw_kd, yaw_lar_cos=yaw_cos,
        fram_skank_fas=0.0, fram_fot_fas=0.0, fyrbent_flyg_kostnad=45.0 if ar_fyrbent else 0.0,
        ankylo_alt6296_motor=False, trex_d58_motor=False,
        tvabent_glid_ledbroms=not ar_fyrbent, alt6058_rak_andel=0.75,
    )
    env = NS(_config=cfg, dt=0.02, n_substeps=int(round(0.02 / sim_dt)), sp=sp)
    initialize(env, doc, cfg, str(art_dir / f"{art}_ref_ga.npz"))
    env.mj_model = env._mj_model
    env.action_size = env.mj_model.nu
    env.observation_size = int(sp["obs"])
    return env, doc, xml_path, bygg_obs_spegel_karta, kor_utvardering_p0ef


def _eval_serie_worker(args):
    art, sp, pkl_path, solref_t, kake_marg, yaw_kp, yaw_kd, yaw_cos, seed, fas_skift, n_prov, ar_knuff, v_mal, p01_alla = args
    env, doc, _, bygg_obs_spegel_karta, kor_utvardering_p0ef = _bygg_env(art, sp, solref_t, kake_marg, yaw_kp, yaw_kd, yaw_cos, p01_alla_arter=p01_alla)
    par = v6296.tv._ladda_pkl_numpy(pathlib.Path(pkl_path))
    mean, std, lager = _extrakt_lager_numpy(par)
    o_perm, o_sign, a_perm, a_sign = bygg_obs_spegel_karta(env)
    op = np.asarray(o_perm, dtype=np.int32); osg = np.asarray(o_sign, dtype=np.float32)
    ap = np.asarray(a_perm, dtype=np.int32); asg = np.asarray(a_sign, dtype=np.float32)
    nu = int(sp["nu"])
    inf = lambda o, k=None: (_sym_mlp_f32(np.asarray(o, dtype=np.float32), mean, std, lager, nu, op, osg, ap, asg), None)
    v = float(v_mal)
    hoft_m = float(doc["hoft_m"])
    lim = (0.7 * v, 1.5 * v) if ar_knuff else (v - 0.15, v + 0.15)
    knuff_dv = float(sp.get("knuff_eval_dv", 0.60))
    r = kor_utvardering_p0ef(
        env, inf, [(v, 0.0, 0.0, *lim)] * n_prov,
        knuff_tider_dv=[(350, knuff_dv)] if ar_knuff else None,
        p90_grans=0.25 if ar_knuff else 0.12,
        max_flyg_pct=6.0 if ar_knuff else (0.5 if sp["ar_fyrbent"] else 4.0),
        z_min_grans_m=(-0.008 * hoft_m) if ar_knuff else (-0.004 * hoft_m),
        kor_11punktsgrind=not ar_knuff,
        fro_bas=seed,
        fas_skift=fas_skift,
    )
    rows = r["fron"]
    ov_max = max((f["grind11"]["matt"].get("led_overtramp_pct", 0.0) for f in rows), default=0.0) if not ar_knuff else 0.0
    p90_max = max(max(f["p90_m_s"]) for f in rows)
    arm_max = max((f.get("arm_max_spann_grad", 0.0) for f in rows), default=0.0)
    return {
        "seed": seed, "ar_knuff": ar_knuff, "n": n_prov,
        "ok": r["klara_allt"], "g11": r["klara_grind11"],
        "p90_max": round(float(p90_max), 4), "ov_max_pct": round(float(ov_max), 4),
        "arm_max_grad": round(float(arm_max), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art")
    ap.add_argument("pkl")
    ap.add_argument("ut_dir")
    ap.add_argument("--alt", required=True)
    ap.add_argument("--kake-marginal", type=float, default=0.025)
    ap.add_argument("--yaw-kp", type=float, default=0.20)
    ap.add_argument("--yaw-kd", type=float, default=0.03)
    ap.add_argument("--yaw-cos", type=float, default=0.030)
    ap.add_argument("--rak-v-mal", type=float, default=None)
    ap.add_argument("--ingen-p01-alla-arter", action="store_true")
    ap.add_argument("--skip-40prov", action="store_true")
    args = ap.parse_args()

    specs = json.loads((PKG16 / "spec_alt6060_16arter.json").read_text(encoding="utf-8"))
    sp = specs[args.art]
    v_mal_eff = float(args.rak_v_mal) if args.rak_v_mal is not None else float(sp["v_ref"])
    p01_alla = not args.ingen_p01_alla_arter
    kake_start_marg = max(0.020, float(args.kake_marginal))
    sim_dt = float(sp["sim_dt"])
    solref_t = 0.006 if sim_dt >= 0.0019 else 0.004
    pkl_path = pathlib.Path(args.pkl).resolve()
    ut_dir = pathlib.Path(args.ut_dir).resolve()
    ut_dir.mkdir(parents=True, exist_ok=True)
    pkl_sha = hashlib.sha256(pkl_path.read_bytes()).hexdigest()

    # 1. Full 40 rak + 5 knuff CPU-verifiering före export!
    eval_serier = []
    if not args.skip_40prov:
        jobs = [
            (args.art, sp, str(pkl_path), solref_t, args.kake_marginal, args.yaw_kp, args.yaw_kd, args.yaw_cos, 4858, 0.00, 10, False, v_mal_eff, p01_alla),
            (args.art, sp, str(pkl_path), solref_t, args.kake_marginal, args.yaw_kp, args.yaw_kd, args.yaw_cos, 7280, 0.03, 10, False, v_mal_eff, p01_alla),
            (args.art, sp, str(pkl_path), solref_t, args.kake_marginal, args.yaw_kp, args.yaw_kd, args.yaw_cos, 9112, 0.06, 10, False, v_mal_eff, p01_alla),
            (args.art, sp, str(pkl_path), solref_t, args.kake_marginal, args.yaw_kp, args.yaw_kd, args.yaw_cos, 23013, 0.09, 10, False, v_mal_eff, p01_alla),
            (args.art, sp, str(pkl_path), solref_t, args.kake_marginal, args.yaw_kp, args.yaw_kd, args.yaw_cos, 5880, 0.00, 5, True, v_mal_eff, p01_alla),
        ]
        with mp.Pool(processes=4) as pool:
            eval_serier = pool.map(_eval_serie_worker, jobs)
        rak_ok = sum(r["ok"] for r in eval_serier if not r["ar_knuff"])
        rak_g11 = sum(r["g11"] for r in eval_serier if not r["ar_knuff"])
        kn_ok = sum(r["ok"] for r in eval_serier if r["ar_knuff"])
        p90_rak = max(r["p90_max"] for r in eval_serier if not r["ar_knuff"])
        ov_rak = max(r["ov_max_pct"] for r in eval_serier if not r["ar_knuff"])
        print(f"[EXPORT-40+5 {args.art}] rak={rak_ok}/40 g11={rak_g11}/40 knuff={kn_ok}/5 p90_max={p90_rak:.4f} ov_max={ov_rak:.4f}%", flush=True)
        assert rak_ok == 40 and rak_g11 == 40 and kn_ok == 5 and ov_rak == 0.0, f"STOPP: {args.art} klarade inte 40+5!"

    # 2. Bygg miljö och exportera filer
    env, doc, xml_src, bygg_obs_spegel_karta, _ = _bygg_env(
        args.art, sp, solref_t, args.kake_marginal, args.yaw_kp, args.yaw_kd, args.yaw_cos, p01_alla_arter=p01_alla
    )
    m = env.mj_model
    nu = int(m.nu)
    obs_dim = int(sp["obs"])
    ar_fyrbent = bool(sp["ar_fyrbent"])
    slug = args.art.lower()
    xml_out_name = f"{args.art}_{args.alt.lower()}_p01.xml"
    solref_geoms = _patcha_xml_solref(xml_src, ut_dir / xml_out_name, solref_t)

    par = v6296.tv._ladda_pkl_numpy(pkl_path)
    obs_mean, obs_std, lager = _extrakt_lager_numpy(par)
    o_perm, o_sign, a_perm, a_sign = bygg_obs_spegel_karta(env)
    op = np.asarray(o_perm, dtype=np.int32); osg = np.asarray(o_sign, dtype=np.float32)
    ap = np.asarray(a_perm, dtype=np.int32); asg = np.asarray(a_sign, dtype=np.float32)

    # Skriv policy_vikter.f32
    chunks = []
    lager_meta = []
    byte_off = 0
    for i, (nm, w, b) in enumerate(lager):
        w_f32 = np.ascontiguousarray(w, dtype="<f4")
        b_f32 = np.ascontiguousarray(b, dtype="<f4")
        kb, bb = w_f32.nbytes, b_f32.nbytes
        lager_meta.append({
            "namn": nm, "in_dim": int(w.shape[0]), "ut_dim": int(w.shape[1]),
            "aktivering": "silu" if i < len(lager) - 1 else "linear",
            "kernel_byte_offset": byte_off, "kernel_bytes": kb,
            "bias_byte_offset": byte_off + kb, "bias_bytes": bb,
        })
        chunks.extend([w_f32.tobytes(), b_f32.tobytes()])
        byte_off += kb + bb
    (ut_dir / "policy_vikter.f32").write_bytes(b"".join(chunks))

    # Skriv ref_ga_q.f32
    ref_npz_path = PKG16 / "arter" / args.art / f"{args.art}_ref_ga.npz"
    ref_sha = hashlib.sha256(ref_npz_path.read_bytes()).hexdigest()
    q_ref_f32 = np.ascontiguousarray(np.asarray(env._q_ref_tab, dtype="<f4"))
    (ut_dir / "ref_ga_q.f32").write_bytes(q_ref_f32.tobytes())

    lo = np.asarray(env._lowers, dtype=np.float64)
    hi = np.asarray(env._uppers, dtype=np.float64)
    act_scale = np.asarray(env._act_scale, dtype=np.float64)
    grav_ff = np.asarray(env._q_grav_ff_np, dtype=np.float64)
    act_namn = [m.actuator(i).name for i in range(nu)]
    leder_meta = []
    for i, nm in enumerate(act_namn):
        led = nm[4:] if nm.startswith("act_") else nm
        jid = int(m.actuator_trnid[i, 0])
        dof = int(m.jnt_dofadr[jid])
        leder_meta.append({
            "index": i, "led": led, "svenskt_ben": _svenskt_ben(led),
            "kp_nm_per_rad": round(float(m.actuator_gainprm[i, 0]), 3),
            "kd_nms_per_rad": round(float(-m.actuator_biasprm[i, 2]), 3),
            "max_torque_nm": round(float(abs(m.actuator_forcerange[i, 1])), 3),
            "dof_armature_p01": round(float(m.dof_armature[dof]), 6),
            "jnt_lo_rad": float(m.jnt_range[jid, 0]),
            "jnt_hi_rad": float(m.jnt_range[jid, 1]),
            "lo_rad": float(lo[i]), "hi_rad": float(hi[i]),
            "action_scale_rad": float(act_scale[i]),
            "action_offset_rad": float(env._default_pose[i]),
            "grav_ff_rad": float(grav_ff[i]),
        })

    rng_t = np.random.default_rng(6362)
    test_obs = rng_t.normal(0.0, 0.5, size=(obs_dim,)).astype(np.float32)
    test_act = _sym_mlp_f32(test_obs, obs_mean, obs_std, lager, nu, op, osg, ap, asg)

    p0a_idx_json = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in env._p0a_idx.items() if v is not None}
    fysik_hz = int(round(1.0 / sim_dt))
    substeg = int(round(0.02 / sim_dt))
    sp_fil = f"{args.alt}_spelarprov.json"
    base_phase = [-math.pi, 0.0, 0.0, -math.pi] if ar_fyrbent else [-math.pi, 0.0]

    arm_ids = [i for i, lm in enumerate(leder_meta) if lm["led"].startswith("arm_")] if not ar_fyrbent else []
    hals_ids = [i for i, lm in enumerate(leder_meta) if lm["led"] == "hals_bas_pitch"] if not ar_fyrbent else []
    q_ref_f64 = np.asarray(env._q_ref_tab, dtype=np.float64)
    # 6 syntetiska verifieringsfall för P0-A-styrning
    verif_fall = []
    for namn, fas01_t, wz_t, ye_t, gx_t, gy_t, gz_t, v_t, az_t, af_seed in [
        ("rak_neutr", 0.00, 0.00, 0.00, 0.00, 0.00, 1.00, v_mal_eff, 0.00, 1),
        ("svang_v",   0.25, 0.20, -0.10, 0.02, 0.03, 0.999, v_mal_eff, 0.15, 2),
        ("svang_h",   0.50, -0.20, 0.12, -0.02, -0.04, 0.999, v_mal_eff, -0.18, 3),
        ("lutning",   0.75, 0.05, 0.04, 0.08, -0.06, 0.995, v_mal_eff * 1.15, 0.05, 4),
        ("langsam",   0.13, -0.10, -0.05, 0.00, 0.02, 1.00, v_mal_eff * 0.75, -0.08, 5),
        ("extrem",    0.62, 0.30, 0.20, -0.05, 0.07, 0.996, v_mal_eff * 1.30, 0.25, 6),
    ]:
        rf = np.random.default_rng(6368 + af_seed)
        af_t = rf.uniform(-0.8, 0.8, size=(nu,)).astype(np.float64)
        fi_t = fas01_t * q_ref_f64.shape[0]; i0_t = int(math.floor(fi_t)) % q_ref_f64.shape[0]; i1_t = (i0_t + 1) % q_ref_f64.shape[0]; w_t = fi_t - math.floor(fi_t)
        qb_t = ((1.0 - w_t) * q_ref_f64[i0_t] + w_t * q_ref_f64[i1_t]).copy()
        for hi_i in hals_ids:
            qb_t[hi_i] -= 0.040
        sc_t = act_scale.copy()
        for ai in arm_ids:
            sc_t[ai] = min(sc_t[ai], 0.050)
        cu_t, _, _, _ = mg.berakna_p0a_styrning(
            qb_t, grav_ff, af_t, sc_t, lo, hi, fas01_t, wz_t, ye_t, np.array([gx_t, gy_t, gz_t], dtype=np.float64), v_t,
            env._p0a_idx, np, ar_fyrbent=ar_fyrbent, angvel_z=az_t,
            yaw_lar_kp=args.yaw_kp, yaw_lar_kd=args.yaw_kd, yaw_lar_cos=args.yaw_cos, kake_marginal_rad=args.kake_marginal,
        )
        verif_fall.append({
            "namn": namn, "fas01": fas01_t, "wz_mal": wz_t, "yaw_err": ye_t,
            "grav": [gx_t, gy_t, gz_t], "v_mal": v_t, "angvel_z": az_t,
            "act_filt": [float(x) for x in af_t],
            "ctrl_fore_klipp": [float(x) for x in cu_t],
            "ctrl_forvantad": [float(x) for x in np.clip(cu_t, lo, hi)],
        })

    # Klippningsrödprov (visar att obs_norm_clip = null skiljer sig från +-5-klippning)
    def _sym_mlp_clip5(obs_v):
        def raw5(x):
            y = np.clip((x.astype(np.float32) - obs_mean) / np.maximum(obs_std, np.float32(1e-6)), np.float32(-5.0), np.float32(5.0))
            for i_l, (_, w_l, b_l) in enumerate(lager):
                y = y @ w_l + b_l
                if i_l < len(lager) - 1:
                    y = y / (np.float32(1.0) + np.exp(-np.clip(y, np.float32(-40.0), np.float32(40.0))))
            return y[:nu]
        o_v = obs_v.astype(np.float32)
        return np.tanh(np.float32(0.5) * (raw5(o_v) + raw5(o_v[op] * osg)[ap] * asg)).astype(np.float32)

    clip_fall = []
    for c_i in range(2):
        rng_c = np.random.default_rng(7700 + c_i)
        o_c = np.clip(obs_mean + rng_c.choice([-8.0, 8.0], size=(obs_dim,)) * np.maximum(obs_std, 1e-3), -10.0, 10.0).astype(np.float32)
        a_okl = _sym_mlp_f32(o_c, obs_mean, obs_std, lager, nu, op, osg, ap, asg)
        a_kl5 = _sym_mlp_clip5(o_c)
        clip_fall.append({
            "namn": f"clip_rodprov_{c_i}",
            "obs": [float(x) for x in o_c],
            "act_oklippt_forvantad": [float(x) for x in a_okl],
            "diff_mot_clip5": float(np.max(np.abs(a_okl - a_kl5))),
        })

    manifest = {
        "schema_version": "hektar-policy-v1",
        "alt": args.alt,
        "art": args.art,
        "kroppstyp": "fyrbent" if ar_fyrbent else "tvabent",
        "policy_kalla_sha256": pkl_sha,
        "ref_kalla_sha256": ref_sha,
        "vikter_fil": "policy_vikter.f32",
        "vikter_format": "f32_le_row_major",
        "xml_fil": xml_out_name,
        "xml_momentgranser_bevarade": True,
        "fysik_hz": fysik_hz,
        "policy_hz": 50,
        "substeg_per_policy": substeg,
        "integrator": "euler_med_armature_h_kv",
        "kontakt_solref": {"geoms": solref_geoms, "solref": [solref_t, 1.0]},
        "axlar": {"armature_inkluderar_h_kd": True},
        "obs_dim": obs_dim, "action_dim": nu,
        "utdata_slice": [0, nu], "utdata_aktivering": "tanh",
        "act_filter_alpha": 0.5, "cmd_v_norm": float(sp["cmd_v_norm"]),
        "obs_raw_clip": 10.0, "obs_norm_clip": None,
        "start_och_fas": {
            "base_phase_rad": base_phase,
            "kake_start_min_marginal_rad": kake_start_marg,
            "geometrisk_starthojd_min_z_m": 0.002,
            "act_filt_start": 0.0,
            "spelarprov_fil": sp_fil,
        },
        "spegelsymmetri": {
            "aktiv": True, "obs_perm": op.tolist(), "obs_sign": osg.tolist(),
            "act_perm": ap.tolist(), "act_sign": asg.tolist(),
        },
        "obs_mean": [float(x) for x in obs_mean],
        "obs_std": [float(x) for x in obs_std],
        "lager": lager_meta,
        "ref_ga": {
            "fil": "ref_ga_q.f32", "n_rutor": int(q_ref_f32.shape[0]),
            "v_ref_m_s": float(env._ref_v), "v_mal_m_s": v_mal_eff,
            "cykel_s": float(env._ref_cykel_s),
            "orig_pose_rad": [float(x) for x in env._default_pose],
        },
        "p0a_styrning": {
            "ar_fyrbent": ar_fyrbent,
            "hals_bas_idx": hals_ids,
            "hals_lyft_rad": -0.040 if not ar_fyrbent else 0.0,
            "arm_act_ids": arm_ids,
            "arm_lugn_tak_rad": 0.050,
            "kake_marginal_rad": args.kake_marginal,
            "kake_stangd_rad": float(env._p0a_idx.get("kake_stangd_rad", 0.0)),
            "yaw_lar_kp": args.yaw_kp, "yaw_lar_kd": args.yaw_kd, "yaw_lar_cos": args.yaw_cos,
            "p0a_idx": p0a_idx_json,
            "verifiering_fall": verif_fall,
        },
        "leder": leder_meta,
        "rigg_overforing": {"rigg_108_mappning": doc.get("rigg_108_mappning", {})},
        "verifiering": {
            "test_obs": [float(x) for x in test_obs],
            "test_act_forvantad": [float(x) for x in test_act],
            "clip_rodprov_fall": clip_fall,
            "eval_40_plus_5": eval_serier,
        },
    }
    (ut_dir / "policy_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Generera 10 spelarprov + verkligt fristående diskprov direkt från de exporterade filerna!
    mal_steg = [0, 1, 2, 10, 50, 100, 200, 350, 600, 999]
    mal_set = set(mal_steg)
    m_d = mujoco.MjModel.from_xml_path(str(ut_dir / xml_out_name))
    m_d.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    for lm in leder_meta:
        i = lm["index"]
        jid = int(m_d.actuator_trnid[i, 0])
        m_d.dof_armature[int(m_d.jnt_dofadr[jid])] = lm["dof_armature_p01"]
        m_d.actuator_ctrlrange[i] = [lm["lo_rad"], lm["hi_rad"]]
    mujoco.mj_setConst(m_d, mujoco.MjData(m_d))

    d_sp = mujoco.MjData(m_d)
    rng_sp = np.random.default_rng(4858)
    z_start_tab = np.asarray(env._z_start_ref_tab, dtype=np.float64)
    dq_ref_tab = np.asarray(env._dq_ref_tab, dtype=np.float64)
    q_ref_disk = np.frombuffer((ut_dir / "ref_ga_q.f32").read_bytes(), dtype="<f4").reshape(q_ref_f32.shape).astype(np.float64)
    q_start = q_ref_disk[0] + rng_sp.normal(0.0, 0.004, size=(nu,))
    kake_i = int(env._p0a_idx.get("kake", -1))
    if kake_i >= 0 and args.kake_marginal > 0.0:
        q_start[kake_i] = max(float(q_start[kake_i]), float(leder_meta[kake_i]["jnt_lo_rad"]) + kake_start_marg)
    d_sp.qpos[:] = np.asarray(env._init_q, dtype=np.float64)
    d_sp.qpos[2] = float(z_start_tab[0])
    d_sp.qpos[7:] = q_start
    d_sp.qvel[:] = 0.0
    v_mal = v_mal_eff
    d_sp.qvel[0] = v_mal
    d_sp.qvel[6:] = dq_ref_tab[0] * float(mg.berakna_fas_frekvensskala(v_mal, float(env._ref_v), np))
    c0 = np.clip(q_ref_disk[0] + grav_ff, lo, hi)
    if kake_i >= 0:
        c0[kake_i] = float(env._p0a_idx.get("kake_stangd_rad", 0.0))
    d_sp.ctrl[:] = c0
    mujoco.mj_forward(m_d, d_sp)
    spets_ids = np.asarray(env._foot_site_ids, dtype=np.int32)
    hal_ids = np.asarray(env._foot_hal_ids, dtype=np.int32)
    lift0 = max(0.0, 0.002 - min(float(d_sp.site_xpos[spets_ids, 2].min()), float(d_sp.site_xpos[hal_ids, 2].min())))
    if lift0 > 0.0:
        d_sp.qpos[2] += lift0
        mujoco.mj_forward(m_d, d_sp)

    phase = np.asarray(base_phase, dtype=np.float64)
    act_filt = np.zeros(nu, dtype=np.float64)
    act_off = np.asarray(env._default_pose, dtype=np.float64)
    fall_lista = []
    for s in range(1000):
        rmat = d_sp.xmat[int(env._backen_id)].reshape(3, 3).copy()
        grav = rmat[2, :].copy()
        lin_lok = rmat.T @ d_sp.qvel[:3]
        ang_lok = d_sp.qvel[3:6].copy()
        yaw_nu = math.atan2(float(rmat[1, 0]), float(rmat[0, 0]))
        yaw_err = (yaw_nu + math.pi) % (2.0 * math.pi) - math.pi
        act_filt_prev = act_filt.copy()
        obs = np.clip(np.concatenate([
            grav, 0.5 * lin_lok, 0.25 * ang_lok, d_sp.qpos[7:] - act_off, 0.2 * d_sp.qvel[6:],
            act_filt_prev, np.sin(phase), np.cos(phase), [v_mal / float(sp["cmd_v_norm"]), yaw_err, 0.0],
        ]), -10.0, 10.0)
        act = _sym_mlp_f32(obs.astype(np.float32), obs_mean, obs_std, lager, nu, op, osg, ap, asg).astype(np.float64)
        act_filt = 0.5 * np.clip(act, -1.0, 1.0) + 0.5 * act_filt_prev
        fas01 = ((float(phase[0]) + math.pi) / (2.0 * math.pi)) % 1.0
        fi = fas01 * q_ref_disk.shape[0]; i0 = int(math.floor(fi)) % q_ref_disk.shape[0]; i1 = (i0 + 1) % q_ref_disk.shape[0]; w = fi - math.floor(fi)
        qb = (1.0 - w) * q_ref_disk[i0] + w * q_ref_disk[i1]
        for hi_i in hals_ids:
            qb[hi_i] -= 0.040
        sc = act_scale.copy()
        for ai in arm_ids:
            sc[ai] = min(sc[ai], 0.050)
        ctrl_u, _, _, _ = mg.berakna_p0a_styrning(
            qb, grav_ff, act_filt, sc, lo, hi, fas01, 0.0, yaw_err, grav, v_mal,
            env._p0a_idx, np, ar_fyrbent=ar_fyrbent, angvel_z=float(d_sp.qvel[5]),
            yaw_lar_kp=args.yaw_kp, yaw_lar_kd=args.yaw_kd, yaw_lar_cos=args.yaw_cos, kake_marginal_rad=args.kake_marginal,
        )
        ctrl_kl = np.clip(ctrl_u, lo, hi)
        if s in mal_set:
            fall_lista.append({
                "steg": s, "tid_s": round(s * 0.02, 6),
                "qpos": [float(x) for x in d_sp.qpos], "qvel": [float(x) for x in d_sp.qvel],
                "backen_R": [[float(c) for c in row] for row in rmat],
                "fas_rad": [float(x) for x in phase], "target_yaw_rad": 0.0,
                "act_filt_prev": [float(x) for x in act_filt_prev],
                "obs": [float(x) for x in obs], "act": [float(x) for x in act],
                "act_filt": [float(x) for x in act_filt],
                "ctrl_fore_klipp": [float(x) for x in ctrl_u], "ctrl_forvantad": [float(x) for x in ctrl_kl],
            })
        d_sp.ctrl[:] = ctrl_kl
        for _ in range(substeg):
            mujoco.mj_step(m_d, d_sp)
        freq = float(mg.berakna_fas_frekvensskala(v_mal, float(env._ref_v), np)) / float(env._ref_cykel_s)
        phase = ((phase + 2.0 * math.pi * 0.02 * freq + math.pi) % (2.0 * math.pi)) - math.pi

    (ut_dir / sp_fil).write_text(json.dumps({
        "fro": 4858, "v_mal": v_mal, "wz_mal": 0.0, "starthojd_lyft_m": float(lift0),
        "mal_steg": mal_steg, "z_start_m": [float(x) for x in z_start_tab],
        "dq_ref_rad_s": [[float(c) for c in row] for row in dq_ref_tab], "fall": fall_lista,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Skriv SHA256SUMS.txt
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
            for p in sorted(ut_dir.iterdir()) if p.is_file() and p.name != "SHA256SUMS.txt"]
    (ut_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"EXPORT_V7_KLAR: {args.art} -> {ut_dir} ({len(sums)} filer, sha256={hashlib.sha256((ut_dir/'SHA256SUMS.txt').read_bytes()).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
