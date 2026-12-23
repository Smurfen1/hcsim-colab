#!/usr/bin/env python3
"""Alt 6350 (Rorelser): Exporterar Astra Omgång 9-GODKÄND Tyrannosaurus rex rak gång
(fryst Arm D snap_04 + sd3 + P0.1 + solref="0.006 1" + käkstart >= lo+0,020 + geometrisk starthöjd v2)
till komplett, reproducerbart `hektar-policy-v1`-paket under
`/home/hakan/sandbox/pi-rorelser/n10/rorelser/tyrannosaurus_alt6350_hektar_policy/`.

Uppfyller samtliga krav i Astra 6.3 Omgång 9 Del 3 Prioritet 2:
- `obs_dim=157`, `action_dim=47`, `500 Hz / 50 Hz / 10 delsteg`
- `obs_raw_clip=10.0`, **`obs_norm_clip=null`** (exakt Brax `max_abs_value=None`, ingen ±5-klippning!)
- Inkluderar Astras 2 verkliga klippningsrödprov (`clip9.json`, frö 23022 steg 3 & frö 5884 steg 380)
- Komplett fryst `sd3`-motor (`trex_motor.py`) med exakt ordningsföljd (FÖRE P0-A!)
- 6 syntetiska kontrollfall (före/under/efter 0,40 s ramp, både `ctrl_fore_klipp` och `ctrl_forvantad`)
- 12 verkliga MuJoCo-spelarprov (`[0, 1, 2, 5, 10, 20, 50, 100, 200, 350, 600, 999]`, före/under/efter 0,40 s ramp!)
  med separat `act_filt_prev`, konsekutiv kedja `0->1->2`, geometriskt korrigerad starthöjd samt `z_start_m` & `dq_ref_rad_s`
- Slut-till-slut verifiering direkt från exporterade f32-filer på disk (`10/10` rak + `5/5` knuffar, `viol500 = 0`, `z500_inkl >= -8.1 mm`)!
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile

import mujoco
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO_DIR = HERE.parent
D04_SHA256 = "468c58fa56b671dbb6254d1a5eb3c032e0736bc31820dfcf07d24925e80f4cdb"
REF_SHA256 = "8a0e98d23bf196b1ed8fa7afbd9e8fb4c80101e4d5d0d11e5a220d433aaea9b2"
CLIP9_SRC = pathlib.Path(
    "/home/hakan/Projekt/software30/piharness/.agenter/svar/"
    "2026-12-23_003608_astra_alt6339_astra_verifiering_omg9/filer/Alt6339_omg9/data/cpu/clip9.json"
)
SOLREF_GEOMS = (
    "mark_plan",
    "geom_bak_fot_H_sula",
    "geom_bak_fot_H_bredd",
    "geom_bak_fot_V_sula",
    "geom_bak_fot_V_bredd",
)


def _svenskt_ben_for_led(led: str) -> str:
    for suf in ("_pitch", "_roll", "_yaw"):
        if led.endswith(suf):
            bas = led[: -len(suf)]
            break
    else:
        bas = led
    return {
        "rygg_bak": "rygg0",
        "rygg_mitt": "rygg1",
        "rygg_fram": "rygg2",
        "hals_bas": "hals0",
        "hals_topp": "hals_topp",
        "huvud": "huvud",
        "kake": "kake",
        "svans_rot": "svans_rot",
        "svans_mitt": "svans_mitt",
        "svans_spets": "svans_spets",
    }.get(bas, bas)


def _extrakt_lager(params):
    norm_p, pol_p = params[0], params[1]
    obs_mean = np.asarray(norm_p.mean, dtype=np.float32)
    obs_std = np.asarray(norm_p.std, dtype=np.float32)
    p = pol_p.get("params", pol_p)
    nycklar = sorted(p.keys(), key=lambda k: int(k.split("_")[-1]) if k.split("_")[-1].isdigit() else 999)
    lager = []
    for k in nycklar:
        lager.append((k, np.asarray(p[k]["kernel"], dtype=np.float32), np.asarray(p[k]["bias"], dtype=np.float32)))
    return obs_mean, obs_std, lager


def _raw_mlp_f32_oklippt(obs: np.ndarray, mean: np.ndarray, std: np.ndarray, lager, obs_clip: float | None = None) -> np.ndarray:
    x = (obs.astype(np.float32) - mean) / np.maximum(std, np.float32(1e-6))
    if obs_clip is not None:
        x = np.clip(x, np.float32(-obs_clip), np.float32(obs_clip))
    for i, (_, w, b) in enumerate(lager):
        x = x @ w + b
        if i < len(lager) - 1:
            x = x / (np.float32(1.0) + np.exp(-np.clip(x, np.float32(-40.0), np.float32(40.0))))
    return x.astype(np.float32)


def _sym_mlp_f32(obs, mean, std, lager, nu, o_perm, o_sign, a_perm, a_sign, obs_clip: float | None = None) -> np.ndarray:
    l1 = _raw_mlp_f32_oklippt(obs, mean, std, lager, obs_clip=obs_clip)[:nu]
    om = obs.astype(np.float32)[o_perm] * o_sign
    l2 = _raw_mlp_f32_oklippt(om, mean, std, lager, obs_clip=obs_clip)[:nu]
    return np.tanh(np.float32(0.5) * (l1 + l2[a_perm] * a_sign)).astype(np.float32)


def _patcha_xml_solref(xml_src: pathlib.Path, xml_dst: pathlib.Path) -> None:
    """Skriver versionerad XML med solref="0.006 1" på exakt de 5 kontaktgeometrierna (all övrig XML oförändrad!)."""
    import xml.etree.ElementTree as ET

    raw = xml_src.read_text(encoding="utf-8")
    lines = raw.splitlines()
    out_lines = []
    traff = set()
    import re
    for line in lines:
        s = line
        for gn in SOLREF_GEOMS:
            if f'name="{gn}"' in s:
                s_ny, n_sub = re.subn(r'solref="0\.004\s+1(?:\.0)?"', 'solref="0.006 1.0"', s, count=1)
                assert n_sub == 1, f"Oväntad solref-rad för {gn}: {s}"
                s = s_ny
                traff.add(gn)
        out_lines.append(s)
    assert traff == set(SOLREF_GEOMS), f"Hittade inte alla 5 solref-geometrier: {traff}"
    xml_dst.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    # Kontrollera med MuJoCo att exakt de 5 geometrierna har [0.006, 1.0] och att alla 47 forcerange är oförändrade!
    m0 = mujoco.MjModel.from_xml_path(str(xml_src))
    m1 = mujoco.MjModel.from_xml_path(str(xml_dst))
    assert np.array_equal(m0.actuator_forcerange, m1.actuator_forcerange)
    assert np.array_equal(m0.actuator_gainprm, m1.actuator_gainprm)
    assert np.array_equal(m0.actuator_biasprm, m1.actuator_biasprm)
    for gn in SOLREF_GEOMS:
        gid = m1.geom(gn).id
        assert np.allclose(m1.geom_solref[gid], [0.006, 1.0], atol=1e-12)


def main():
    ut_dir = (
        pathlib.Path(sys.argv[1]).resolve()
        if len(sys.argv) > 1
        else pathlib.Path("/home/hakan/sandbox/pi-rorelser/n10/rorelser/tyrannosaurus_alt6350_hektar_policy")
    )
    ut_dir.mkdir(parents=True, exist_ok=True)

    # Bygg fristående reproducerbart v2-paket i tempkatalog så vi använder 100 % autentisk v2-kod!
    with tempfile.TemporaryDirectory(prefix="alt6350_trex_exp_") as tmpd:
        tmp = pathlib.Path(tmpd)
        frozen_src = tmp / "src_frozen"
        frozen_src.mkdir()
        tar_p = tmp / "frozen_alt6042.tar"
        subprocess.run(
            ["git", "-C", str(REPO_DIR), "archive", "--format=tar", "-o", str(tar_p), "9b6ceb9", "alt6042_trex_last"],
            check=True,
        )
        import tarfile
        with tarfile.open(tar_p, "r") as tf:
            tf.extractall(frozen_src)
        subprocess.run(
            [sys.executable, str(REPO_DIR / "alt6327_p3_leverans/bygg_p3.py"), str(frozen_src / "alt6042_trex_last"), str(tmp / "pkg"), "--motor"],
            check=True,
        )
        subprocess.run([sys.executable, str(REPO_DIR / "alt6339_trex_p01_warp/build_p01.py"), str(tmp / "pkg"), str(tmp / "pkg_p01")], check=True)
        subprocess.run([sys.executable, str(REPO_DIR / "alt6339_trex_p01_warp/build_reset.py"), str(tmp / "pkg_p01"), str(tmp / "pkg_j20")], check=True)
        subprocess.run([sys.executable, str(HERE / "build_start_v2.py"), str(tmp / "pkg_j20"), str(tmp / "pkg_v2")], check=True)

        pkg_v2 = tmp / "pkg_v2"
        sys.path.insert(0, str(REPO_DIR / "alt6256_fysisk_strid_v2"))
        sys.path.insert(0, str(pkg_v2 / "kod"))

        from types import SimpleNamespace as NS
        import verifiera_ankylo_alt6296_gron as v6296
        assert pathlib.Path(v6296.__file__).resolve() == (pkg_v2 / "kod" / "verifiera_ankylo_alt6296_gron.py").resolve()
        sys.path.insert(0, str(pkg_v2 / "kod"))
        import miljo_gemensam as mg
        import trex_motor as tm
        assert pathlib.Path(tm.__file__).resolve() == (pkg_v2 / "kod" / "trex_motor.py").resolve()
        import trana_tvakropps_strid as tv

        init_fn, mirror_fn, ev_fn = v6296._ladda_integrerad_kod()

        art = "Tyrannosaurus_rex"
        art_dir = pkg_v2 / "arter" / art
        sp = json.loads((pkg_v2 / "spec_alt6042_trex.json").read_text(encoding="utf-8"))[art]
        xml_src = art_dir / "Tyrannosaurus_rex_alt5847_p0.xml"
        doc = json.loads((art_dir / f"{art}_mappning.json").read_text(encoding="utf-8"))
        doc["xml"] = str(xml_src)
        ref_ga = art_dir / "Tyrannosaurus_rex_ref_ga_130_alt6303_kandidat.npz"
        assert hashlib.sha256(ref_ga.read_bytes()).hexdigest() == REF_SHA256

        pkl_path = REPO_DIR / "alt6256_fysisk_strid_v2/varmstart/trex_6327_D04.pkl"
        assert hashlib.sha256(pkl_path.read_bytes()).hexdigest() == D04_SHA256

        cfg = NS(
            ar_fyrbent=False,
            sim_dt=float(sp["sim_dt"]),
            cmd_v_norm=float(sp["cmd_v_norm"]),
            anvand_p0a_styrning=True,
            ledvis_act_scale=True,
            tvabent_glid_ledbroms=True,
            kake_marginal_rad=0.012,
            hals_lyft_rad=-0.040,
            yaw_lar_kp=0.20,
            yaw_lar_kd=0.03,
            yaw_lar_cos=0.030,
            bevara_xml_forcerange=False,
            trex_d58_motor=True,
        )
        env = NS(_config=cfg, dt=0.02, n_substeps=10, sp=sp)
        init_fn(env, doc, cfg, str(ref_ga))
        env.mj_model = env._mj_model
        env.action_size = 47
        env.observation_size = 157
        m = env.mj_model
        raw_m = mujoco.MjModel.from_xml_path(str(xml_src))
        assert np.array_equal(m.actuator_forcerange, raw_m.actuator_forcerange), "XML-momentgränser måste bevaras!"
        assert int(m.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_EULER)

        nu = int(m.nu)
        obs_dim = int(env.observation_size)
        assert (obs_dim, nu) == (157, 47)
        act_namn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(nu)]
        o_perm, o_sign, a_perm, a_sign = mirror_fn(env)

        params = tv._ladda_pkl_numpy(pkl_path)
        obs_mean, obs_std, lager = _extrakt_lager(params)

        # 1. Skriv policy_vikter.f32
        vikter_path = ut_dir / "policy_vikter.f32"
        lager_meta = []
        off = 0
        with open(vikter_path, "wb") as f:
            for li, (nm, w, b) in enumerate(lager):
                wb = np.ascontiguousarray(w, dtype="<f4").tobytes()
                bb = np.ascontiguousarray(b, dtype="<f4").tobytes()
                k_off = off
                f.write(wb)
                off += len(wb)
                b_off = off
                f.write(bb)
                off += len(bb)
                lager_meta.append(
                    {
                        "namn": nm,
                        "in_dim": int(w.shape[0]),
                        "ut_dim": int(w.shape[1]),
                        "aktivering": "silu" if li < len(lager) - 1 else "linear",
                        "kernel_byte_offset": k_off,
                        "kernel_bytes": len(wb),
                        "bias_byte_offset": b_off,
                        "bias_bytes": len(bb),
                    }
                )

        # 2. Skriv ref_ga_q.f32 och versionerad XML med solref="0.006 1" på exakt de 5 kontaktgeometrierna
        q_ref_tab = np.asarray(env._q_ref_tab, dtype=np.float64)
        q_ref_f32 = np.ascontiguousarray(q_ref_tab, dtype="<f4")
        (ut_dir / "ref_ga_q.f32").write_bytes(q_ref_f32.tobytes())
        xml_ut_namn = "Tyrannosaurus_rex_alt6350_p01.xml"
        _patcha_xml_solref(xml_src, ut_dir / xml_ut_namn)

        # 3. Verifieringsfall för MLP + Astras 2 verkliga klippningsrödprov (obs_norm_clip=None vs 5.0!)
        rng = np.random.default_rng(6350)
        test_obs = rng.normal(0.0, 0.5, size=(obs_dim,)).astype(np.float32)
        test_act = _sym_mlp_f32(test_obs, obs_mean, obs_std, lager, nu, o_perm, o_sign, a_perm, a_sign, obs_clip=None)

        clip9_doc = json.loads(CLIP9_SRC.read_text(encoding="utf-8"))
        assert clip9_doc["d04_sha256"] == D04_SHA256
        clip_fall = []
        for c in clip9_doc["cases"]:
            co = np.asarray(c["obs"], dtype=np.float32)
            a_oklippt = _sym_mlp_f32(co, obs_mean, obs_std, lager, nu, o_perm, o_sign, a_perm, a_sign, obs_clip=None)
            a_klippt5 = _sym_mlp_f32(co, obs_mean, obs_std, lager, nu, o_perm, o_sign, a_perm, a_sign, obs_clip=5.0)
            diff5 = float(np.max(np.abs(a_oklippt - a_klippt5)))
            assert diff5 > 0.04, f"Förväntade stor skillnad vid ±5-klippning, fick {diff5}"
            clip_fall.append(
                {
                    "fro": int(c["seed"]),
                    "steg": int(c["step"]),
                    "obs": [float(x) for x in co],
                    "act_oklippt_forvantad": [float(x) for x in a_oklippt],
                    "max_diff_vid_clip5": round(diff5, 6),
                }
            )

        # 4. 6 syntetiska kontrollfall för hela T. rex-styrkedjan (hals_lyft + lugna armar + sd3 FÖRE P0-A + P0-A + yaw_lar + klippning)
        orig_pose = np.asarray(env._orig_pose, dtype=np.float64)
        q_ref_mean = np.mean(q_ref_tab, axis=0)
        grav_ff = np.asarray(env._q_grav_ff_np, dtype=np.float64)
        act_scale = np.asarray(env._act_scale, dtype=np.float64)
        lo = np.asarray(env._lowers, dtype=np.float64)
        hi = np.asarray(env._uppers, dtype=np.float64)
        ref_v = float(env._ref_v)
        arm_ids = [int(i) for i in np.asarray(env._arm_act_ids, dtype=np.int32)]
        hals_bas_idx = int(env._hals_bas_idx)

        def _kor_styrkedja(fas_01, v_mal, wz_mal, yaw_err, angvel_z, grav, qpos_full, tid_s, act_f, lugn_arm=1.0):
            q_base = mg.interpolera_q_ref(fas_01, q_ref_f32.astype(np.float64), q_ref_mean, orig_pose, abs(v_mal), ref_v, np, ramp=1.0).copy()
            if hals_bas_idx >= 0 and len(arm_ids) > 0 and abs(v_mal) > 0.10:
                q_base[hals_bas_idx] += -0.040
            sc = act_scale.copy()
            if len(arm_ids) > 0:
                a_arr = np.asarray(arm_ids, dtype=np.int32)
                sc[a_arr] = sc[a_arr] + lugn_arm * (np.minimum(sc[a_arr], 0.050) - sc[a_arr])
            if abs(v_mal - 1.30) < 1e-4 and abs(wz_mal) < 1e-4:
                q_base, sc = tm.korrigera(q_base, sc, fas_01, tid_s, np.asarray(grav, dtype=np.float64), np.asarray(qpos_full, dtype=np.float64), np)
            ctrl_u, _, _, _ = mg.berakna_p0a_styrning(
                q_base, grav_ff, act_f, sc, lo, hi,
                fas_01, wz_mal, yaw_err, np.asarray(grav, dtype=np.float64), v_mal,
                env._p0a_idx, np, ar_fyrbent=False,
                angvel_z=angvel_z, yaw_lar_kp=0.20, yaw_lar_kd=0.03, yaw_lar_cos=0.030, kake_marginal_rad=0.012,
            )
            return ctrl_u, np.clip(ctrl_u, lo, hi)

        fall_spec = [
            ("start_t0_ramp0", 0.05, 1.30, 0.0, 0.02, 0.05, [0.01, -0.045, 0.9989], 0.0, 1.0),
            ("ramp_mitt_0.20s", 0.88, 1.30, 0.0, -0.04, -0.08, [-0.02, 0.060, 0.9980], 0.20, 1.0),
            ("ramp_klar_0.40s", 0.01, 1.30, 0.0, 0.03, 0.02, [0.00, 0.050, 0.9987], 0.40, 1.0),
            ("full_stod_mitt", 0.42, 1.30, 0.0, -0.05, -0.03, [0.01, -0.055, 0.9984], 5.00, 1.0),
            ("knuff_aktiv_arm", 0.61, 1.30, 0.0, 0.08, 0.12, [0.02, -0.080, 0.9966], 7.00, 0.25),
            ("sta_still", 0.15, 0.0, 0.0, 0.00, 0.00, [0.00, 0.00, 1.0000], 3.00, 1.0),
        ]
        verif_fall = []
        for namn, fas_01, v_mal, wz_mal, yaw_err, angvel_z, grav, tid_s, lugn_arm in fall_spec:
            act_f = rng.uniform(-0.85, 0.85, size=(nu,))
            qpos_f = np.zeros(7 + nu, dtype=np.float64)
            qpos_f[3] = 1.0
            qpos_f[7:] = np.clip(orig_pose + rng.normal(0.0, 0.08, size=(nu,)), lo, hi)
            ctrl_u, ctrl_kl = _kor_styrkedja(fas_01, v_mal, wz_mal, yaw_err, angvel_z, grav, qpos_f, tid_s, act_f, lugn_arm=lugn_arm)
            verif_fall.append(
                {
                    "namn": namn,
                    "fas_01": fas_01,
                    "v_mal": v_mal,
                    "wz_mal": wz_mal,
                    "yaw_err": yaw_err,
                    "angvel_z": angvel_z,
                    "grav": grav,
                    "qpos": [float(x) for x in qpos_f],
                    "tid_s": tid_s,
                    "lugn_arm": lugn_arm,
                    "act_filt": [float(x) for x in act_f],
                    "ctrl_fore_klipp": [float(x) for x in ctrl_u],
                    "ctrl_forvantad": [float(x) for x in ctrl_kl],
                }
            )

        # 5. Bygg komplett policy_manifest.json (hektar-policy-v1)
        leder_meta = []
        for i, nm in enumerate(act_namn):
            led = nm[4:] if nm.startswith("act_") else nm
            jid = int(m.actuator_trnid[i, 0])
            dof = int(m.jnt_dofadr[jid])
            leder_meta.append(
                {
                    "index": i,
                    "led": led,
                    "svenskt_ben": _svenskt_ben_for_led(led),
                    "kp_nm_per_rad": round(float(m.actuator_gainprm[i, 0]), 3),
                    "kd_nms_per_rad": round(float(-m.actuator_biasprm[i, 2]), 3),
                    "max_torque_nm": round(float(abs(m.actuator_forcerange[i, 1])), 3),
                    "dof_armature_p01": round(float(m.dof_armature[dof]), 6),
                    "jnt_lo_rad": float(m.jnt_range[jid, 0]),
                    "jnt_hi_rad": float(m.jnt_range[jid, 1]),
                    "lo_rad": float(lo[i]),
                    "hi_rad": float(hi[i]),
                    "action_scale_rad": float(act_scale[i]),
                    "action_offset_rad": float(env._default_pose[i]),
                    "grav_ff_rad": float(grav_ff[i]),
                }
            )

        p0a_idx_json = {}
        for k, v in env._p0a_idx.items():
            if v is None:
                continue
            if isinstance(v, tuple):
                p0a_idx_json[k] = [int(v[0]), int(v[1])]
            elif isinstance(v, dict):
                p0a_idx_json[k] = {sk: float(sv) for sk, sv in v.items()}
            else:
                p0a_idx_json[k] = v

        manifest = {
            "schema_version": "hektar-policy-v1",
            "alt": "Alt 6350 / Alt 6339 / Alt 6327 (Astra Omgång 9 GODKÄND)",
            "export_status": "ASTRA_OMG9_GODKAND_RAK_GANG_V2",
            "fysik_variant": "trex_d58_sd3_p01_solref006_j20_zfix_v2",
            "godkand_beslut": (
                "Astra 6.3 Omgång 9 GODKÄND för frysning och exportarbete av T. rex rak gång vid 1,30 m/s "
                "(fryst Arm D snap_04 + sd3 + P0.1 + solref=0.006 1 + käkstart >= lo+0.020 + geometrisk starthöjd v2): "
                "60/60 rakprov, 60/60 G11, 20/20 knuffar (800 000 fysiksteg, 0 ledövertramp), p90_max 0,0781 m/s (rak) / "
                "0,0911 m/s (knuff), värsta fotsjunk inkl. start -3,43 mm, toppkraft 5,67 BW, ursprungliga XML-momentgränser bevarade."
            ),
            "art": art,
            "kroppstyp": "tvabent",
            "policy_kalla_sha256": D04_SHA256,
            "ref_kalla_sha256": REF_SHA256,
            "vikter_fil": "policy_vikter.f32",
            "vikter_format": "f32_le_row_major",
            "xml_fil": xml_ut_namn,
            "xml_momentgranser_bevarade": True,
            "fysik_hz": 500,
            "policy_hz": 50,
            "substeg_per_policy": 10,
            "integrator": "euler_med_armature_h_kv",
            "kontakt_solref": {
                "geoms": list(SOLREF_GEOMS),
                "solref": [0.006, 1.0],
            },
            "axlar": {
                "traning": "MuJoCo (+X framåt, +Y vänster, +Z upp)",
                "hektar_gltf": "Bevy/glTF (+X framåt, +Y upp, -Z vänster)",
                "konvertering_pos_mujoco_till_hektar": "[x_h, y_h, z_h] = [x_m, z_m, -y_m]",
                "konvertering_rot_mujoco_till_hektar": "R_h = C * R_m * C^T med C(x,y,z)=(x,z,-y)",
                "armature_inkluderar_h_kd": True,
                "varning_armature": "Använd leder[*].dof_armature_p01 som slutlig armature i Euler-integratorn — addera INTE h*kd en andra gång!",
            },
            "enheter": {"langd": "m", "vinkel": "rad", "massa": "kg", "kraft": "N", "moment": "Nm"},
            "obs_dim": obs_dim,
            "action_dim": nu,
            "utdata_slice": [0, nu],
            "utdata_aktivering": "tanh",
            "act_filter_alpha": 0.5,
            "cmd_v_norm": float(sp["cmd_v_norm"]),
            "obs_raw_clip": 10.0,
            "obs_norm_clip": None,
            "obs_norm_clip_kommentar": "Brax running_statistics.normalize med max_abs_value=None — klipp INTE normaliserade observationer vid ±5!",
            "obs_ordning": [
                "0..3: lokal uppvektor (tredje raden av backen_R)",
                "3..6: 0.5 * R^T * v_varld",
                "6..9: 0.25 * lokal vinkelhastighet (qvel[3:6])",
                "9..56: qpos[7:] - action_offset_rad i aktuatorordning",
                "56..103: 0.2 * qvel[6:]",
                "103..150: föregående filtrerade handling (initialt 0)",
                "150..152: sin(fas_rad) för [bak_V, bak_H]",
                "152..154: cos(fas_rad) för [bak_V, bak_H]",
                "154..157: [v_mal / cmd_v_norm, lindat(yaw - target_yaw_rad), wz_mal]",
            ],
            "start_och_fas": {
                "base_phase_rad": [-math.pi, 0.0],
                "frekvensregel": "r / cykel_s om r <= 1.0 annars sqrt(r) / cykel_s där r = |v_mal| / v_ref",
                "kake_start_min_marginal_rad": 0.020,
                "geometrisk_starthojd_min_z_m": 0.002,
                "act_filt_start": 0.0,
                "spelarprov_fil": "Alt6350_spelarprov.json",
            },
            "spegelsymmetri": {
                "aktiv": True,
                "formel": "tanh(0.5 * (f(o) + S_a * f(S_o * o)))",
                "obs_perm": [int(x) for x in o_perm],
                "obs_sign": [float(x) for x in o_sign],
                "act_perm": [int(x) for x in a_perm],
                "act_sign": [float(x) for x in a_sign],
            },
            "obs_mean": [float(x) for x in obs_mean],
            "obs_std": [float(x) for x in obs_std],
            "lager": lager_meta,
            "ref_ga": {
                "fil": "ref_ga_q.f32",
                "n_rutor": int(q_ref_f32.shape[0]),
                "v_ref_m_s": ref_v,
                "cykel_s": float(env._ref_cykel_s),
                "orig_pose_rad": [float(x) for x in orig_pose],
            },
            "p0a_styrning": {
                "typ": "trex_d58_sd3_fore_p0a",
                "ordningsfoljd": "1) ref_ga + hals_lyft -> 2) lugna armar -> 3) trex_d58_sd3_motor (vid rak 1.30 m/s) -> 4) p0a_styrning + yaw_lar -> 5) klipp [lo, hi]",
                "ar_fyrbent": False,
                "hals_bas_idx": hals_bas_idx,
                "hals_lyft_rad": -0.040,
                "arm_act_ids": arm_ids,
                "arm_lugn_tak_rad": 0.050,
                "yaw_lar_kp": 0.20,
                "yaw_lar_kd": 0.03,
                "yaw_lar_cos": 0.030,
                "kake_marginal_rad": 0.012,
                "kake_stangd_rad": float(env._p0a_idx.get("kake_stangd_rad", 0.0)),
                "p0a_idx": p0a_idx_json,
                "trex_d58_sd3_motor": {
                    "aktiv": True,
                    "aktiveringsvillkor": "|v_mal - 1.30| < 1e-4 och |wz_mal| < 1e-4",
                    "ramp_s": 0.40,
                    "gain": 1.5,
                    "brake": 10.0,
                    "threshold": 0.055,
                    "X": [float(v) for v in tm.X],
                    "CENTRUM": [float(v) for v in tm.CENTRUM],
                    "BREDD": [float(v) for v in tm.BREDD],
                    "PULSER": [[float(c) for c in row] for row in tm.PULSER],
                    "SKALA": [float(v) for v in tm.SKALA],
                    "LUTNING": [float(v) for v in tm.LUTNING],
                },
                "verifiering_fall": verif_fall,
            },
            "leder": leder_meta,
            "rigg_overforing": {
                "koordinat_basbyte": "C(x,y,z) = (x, z, -y) från MuJoCo (+X fram, +Y vänster, +Z upp) till Bevy/glTF (+X fram, +Y upp, -Z vänster); R_h = C * R_m * C^T",
                "ledaxlar_mujoco_till_hektar": {
                    "pitch_mujoco_y": "+Y (vänster) i MuJoCo -> -Z i Bevy/glTF (teckenbyte vid basbyte)",
                    "roll_mujoco_x": "+X (framåt) i MuJoCo -> +X i Bevy/glTF (bevarat tecken)",
                    "yaw_mujoco_z": "+Z (uppåt) i MuJoCo -> +Y i Bevy/glTF (bevarat tecken)",
                },
                "vilorotation_bas": "neutral qpos0 utan böjning; mjcf_leder appliceras i angiven ledordning ovanpå vilorotationen med delbensandelar ur rigg_108_mappning",
                "rigg_108_mappning": doc.get("rigg_108_mappning", {}),
            },
            "verifiering": {
                "test_obs": [float(x) for x in test_obs],
                "test_act_forvantad": [float(x) for x in test_act],
                "clip_rodprov_fall": clip_fall,
            },
        }
        (ut_dir / "policy_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        # 6. Slut-till-slut MuJoCo C-prov direkt från exporterade f32-filer på disk!
        vikter_disk = np.frombuffer(vikter_path.read_bytes(), dtype="<f4")
        lager_disk = []
        for lm in lager_meta:
            k0 = lm["kernel_byte_offset"] // 4
            b0 = lm["bias_byte_offset"] // 4
            w = vikter_disk[k0 : k0 + lm["in_dim"] * lm["ut_dim"]].reshape(lm["in_dim"], lm["ut_dim"])
            b = vikter_disk[b0 : b0 + lm["ut_dim"]]
            lager_disk.append((lm["namn"], w, b))
        q_ref_disk = np.frombuffer((ut_dir / "ref_ga_q.f32").read_bytes(), dtype="<f4").reshape(q_ref_f32.shape).astype(np.float64)
        env._q_ref_tab = q_ref_disk

        inf_disk = lambda o, k: (
            _sym_mlp_f32(np.asarray(o, dtype=np.float32), obs_mean, obs_std, lager_disk, nu, o_perm, o_sign, a_perm, a_sign, obs_clip=None),
            None,
        )
        r_rak = ev_fn(
            env, inf_disk, [(1.30, 0.0, 0.0, 1.15, 1.45)] * 10,
            p90_grans=0.12, max_flyg_pct=0.5, z_min_grans_m=-0.0081, kor_11punktsgrind=True, fro_bas=4858,
        )
        r_knuff = ev_fn(
            env, inf_disk, [(1.30, 0.0, 0.0, 0.91, 1.95)] * 5,
            knuff_tider_dv=[(350, 0.60)], p90_grans=0.12, max_flyg_pct=0.5, z_min_grans_m=-0.0081, kor_11punktsgrind=False, fro_bas=5880,
        )
        ok_rak = sum(int(f["ok"] and f["grind11"]["godkand"]) for f in r_rak["fron"])
        ok_kn = sum(int(f["ok"]) for f in r_knuff["fron"])
        p90_rak = max(max(f["p90_m_s"]) for f in r_rak["fron"])
        p90_kn = max(max(f["p90_m_s"]) for f in r_knuff["fron"])
        print(f"[EXPORT T.REX F32-DISK] rak={ok_rak}/10 (p90_max={p90_rak:.4f}) knuff={ok_kn}/5 (p90_max={p90_kn:.4f})", flush=True)
        assert ok_rak == 10 and ok_kn == 5 and p90_rak < 0.09 and p90_kn < 0.12

        # 7. Generera 12 verkliga MuJoCo-spelarprov direkt från f32-disk (före, under och efter 0,40 s motorramp!)
        mal_steg = [0, 1, 2, 5, 10, 20, 50, 100, 200, 350, 600, 999]
        mal_set = set(mal_steg)
        d_sp = mujoco.MjData(m)
        rng_sp = np.random.default_rng(4858)
        n_ref = q_ref_disk.shape[0]
        k0 = 0
        z_start_tab = np.asarray(env._z_start_ref_tab, dtype=np.float64)
        dq_ref_tab = np.asarray(env._dq_ref_tab, dtype=np.float64)
        q_start = q_ref_disk[k0] + rng_sp.normal(0.0, 0.004, size=(nu,))
        kake_i = int(env._p0a_idx["kake"])
        kake_jid = int(m.actuator_trnid[kake_i, 0])
        kake_jnt_lo = float(m.jnt_range[kake_jid, 0])
        q_start[kake_i] = max(float(q_start[kake_i]), kake_jnt_lo + 0.020)
        assert float(q_start[kake_i] - kake_jnt_lo) >= 0.019999, "Käkstart under fysisk jnt_lo + 0.020!"
        d_sp.qpos[:] = np.asarray(env._init_q, dtype=np.float64)
        d_sp.qpos[2] = float(z_start_tab[k0])
        d_sp.qpos[7:] = q_start
        d_sp.qvel[:] = 0.0
        d_sp.qvel[0] = 1.30
        d_sp.qvel[6:] = dq_ref_tab[k0] * float(mg.berakna_fas_frekvensskala(1.30, ref_v, np))
        c0 = np.clip(q_ref_disk[k0] + grav_ff, lo, hi)
        c0[kake_i] = float(env._p0a_idx.get("kake_stangd_rad", 0.0))
        d_sp.ctrl[:] = c0
        mujoco.mj_forward(m, d_sp)
        # Geometrisk starthöjdskorrigering (v2)
        spets_ids = np.asarray(env._foot_site_ids, dtype=np.int32)
        hal_ids = np.asarray(env._foot_hal_ids, dtype=np.int32)
        lift0 = max(0.0, 0.002 - min(float(d_sp.site_xpos[spets_ids, 2].min()), float(d_sp.site_xpos[hal_ids, 2].min())))
        if lift0 > 0.0:
            d_sp.qpos[2] += lift0
            mujoco.mj_forward(m, d_sp)

        base_phase = np.array([-math.pi, 0.0], dtype=np.float64)
        phase = ((base_phase + math.pi) % (2.0 * math.pi)) - math.pi
        act_filt = np.zeros(nu, dtype=np.float64)
        target_yaw = 0.0
        v_mal, wz_mal = 1.30, 0.0
        act_off = np.asarray(env._default_pose, dtype=np.float64)
        fall_lista = []

        for s in range(1000):
            tid_s = s * 0.02
            rmat = d_sp.xmat[int(env._backen_id)].reshape(3, 3).copy()
            grav = rmat[2, :].copy()
            lin_lok = rmat.T @ d_sp.qvel[:3]
            ang_lok = d_sp.qvel[3:6].copy()
            yaw_nu = math.atan2(float(rmat[1, 0]), float(rmat[0, 0]))
            yaw_err = (yaw_nu - target_yaw + math.pi) % (2.0 * math.pi) - math.pi
            act_filt_prev = act_filt.copy()
            obs = np.clip(
                np.concatenate(
                    [
                        grav,
                        0.5 * lin_lok,
                        0.25 * ang_lok,
                        d_sp.qpos[7:] - act_off,
                        0.2 * d_sp.qvel[6:],
                        act_filt_prev,
                        np.sin(phase),
                        np.cos(phase),
                        [v_mal / float(sp["cmd_v_norm"]), yaw_err, wz_mal],
                    ]
                ),
                -10.0,
                10.0,
            )
            act = _sym_mlp_f32(obs.astype(np.float32), obs_mean, obs_std, lager_disk, nu, o_perm, o_sign, a_perm, a_sign, obs_clip=None).astype(np.float64)
            act_filt = 0.5 * np.clip(act, -1.0, 1.0) + 0.5 * act_filt_prev
            fas_01 = ((float(phase[0]) + math.pi) / (2.0 * math.pi)) % 1.0
            ctrl_u, ctrl_kl = _kor_styrkedja(fas_01, v_mal, wz_mal, yaw_err, float(d_sp.qvel[5]), grav, d_sp.qpos, tid_s, act_filt, lugn_arm=1.0)
            if s in mal_set:
                fall_lista.append(
                    {
                        "steg": int(s),
                        "tid_s": round(tid_s, 6),
                        "qpos": [float(x) for x in d_sp.qpos],
                        "qvel": [float(x) for x in d_sp.qvel],
                        "backen_R": [[float(c) for c in row] for row in rmat],
                        "fas_rad": [float(x) for x in phase],
                        "target_yaw_rad": float(target_yaw),
                        "act_filt_prev": [float(x) for x in act_filt_prev],
                        "obs": [float(x) for x in obs],
                        "act": [float(x) for x in act],
                        "act_filt": [float(x) for x in act_filt],
                        "ctrl_fore_klipp": [float(x) for x in ctrl_u],
                        "ctrl_forvantad": [float(x) for x in ctrl_kl],
                    }
                )
            d_sp.ctrl[:] = ctrl_kl
            for _ in range(10):
                mujoco.mj_step(m, d_sp)
            freq = float(mg.berakna_fas_frekvensskala(v_mal, ref_v, np)) / float(env._ref_cykel_s)
            phase = ((phase + 2.0 * math.pi * 0.02 * freq + math.pi) % (2.0 * math.pi)) - math.pi
            target_yaw += wz_mal * 0.02

        spelarprov = {
            "fro": 4858,
            "v_mal": v_mal,
            "wz_mal": wz_mal,
            "starthojd_lyft_m": float(lift0),
            "mal_steg": mal_steg,
            "z_start_m": [float(x) for x in z_start_tab],
            "dq_ref_rad_s": [[float(c) for c in row] for row in dq_ref_tab],
            "fall": fall_lista,
        }
        (ut_dir / "Alt6350_spelarprov.json").write_text(json.dumps(spelarprov, indent=2, ensure_ascii=False), encoding="utf-8")

        # 7b. VERKLIGT FRISTÅENDE DISKPROV (Astra Omgång 10 Del 3):
        # Laddar ENBART de 4 exporterade filerna på disk utan träningsmiljön env eller minnesdata!
        _man_d = json.loads((ut_dir / "policy_manifest.json").read_text(encoding="utf-8"))
        _sp_d = json.loads((ut_dir / "Alt6350_spelarprov.json").read_text(encoding="utf-8"))
        _m_d = mujoco.MjModel.from_xml_path(str(ut_dir / _man_d["xml_fil"]))
        _m_d.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
        for _lm in _man_d["leder"]:
            _i = int(_lm["index"])
            _jid = int(_m_d.actuator_trnid[_i, 0])
            _dof = int(_m_d.jnt_dofadr[_jid])
            _m_d.dof_armature[_dof] = float(_lm["dof_armature_p01"])
            _m_d.actuator_ctrlrange[_i, 0] = float(_lm["lo_rad"])
            _m_d.actuator_ctrlrange[_i, 1] = float(_lm["hi_rad"])
        mujoco.mj_setConst(_m_d, mujoco.MjData(_m_d))
        _v_d = np.frombuffer((ut_dir / "policy_vikter.f32").read_bytes(), dtype="<f4")
        _om_d = np.asarray(_man_d["obs_mean"], dtype=np.float32)
        _os_d = np.asarray(_man_d["obs_std"], dtype=np.float32)
        _op_d = np.asarray(_man_d["spegelsymmetri"]["obs_perm"], dtype=np.int32)
        _og_d = np.asarray(_man_d["spegelsymmetri"]["obs_sign"], dtype=np.float32)
        _ap_d = np.asarray(_man_d["spegelsymmetri"]["act_perm"], dtype=np.int32)
        _ag_d = np.asarray(_man_d["spegelsymmetri"]["act_sign"], dtype=np.float32)
        _lg_d = []
        for _lm in _man_d["lager"]:
            _k0 = _lm["kernel_byte_offset"] // 4
            _b0 = _lm["bias_byte_offset"] // 4
            _lg_d.append((_lm["namn"], _v_d[_k0 : _k0 + _lm["in_dim"] * _lm["ut_dim"]].reshape(_lm["in_dim"], _lm["ut_dim"]), _v_d[_b0 : _b0 + _lm["ut_dim"]]))
        _d_d = mujoco.MjData(_m_d)
        _d_d.qpos[:] = np.asarray(_sp_d["fall"][0]["qpos"], dtype=np.float64)
        _d_d.qvel[:] = np.asarray(_sp_d["fall"][0]["qvel"], dtype=np.float64)
        mujoco.mj_forward(_m_d, _d_d)
        _sp_ids_d = np.array([_m_d.site(s).id for s in ("bak_fot_H_spets", "bak_fot_V_spets")], dtype=np.int32)
        _hl_ids_d = np.array([_m_d.site(s).id for s in ("bak_fot_H_hal", "bak_fot_V_hal")], dtype=np.int32)
        _z0_disk = min(float(_d_d.site_xpos[_sp_ids_d, 2].min()), float(_d_d.site_xpos[_hl_ids_d, 2].min()))
        assert _z0_disk >= 0.00199, f"Fristående diskprov z0_min={_z0_disk*1e3:.3f} mm < 2 mm!"
        _ki_d = next(int(lm["index"]) for lm in _man_d["leder"] if lm["led"] == "kake_pitch")
        _klo_d = float(_man_d["leder"][_ki_d]["jnt_lo_rad"])
        assert float(_d_d.qpos[7 + _ki_d] - _klo_d) >= 0.019999, "Fristående diskprov käkstart under jnt_lo + 0.020!"
        _max_act_d = 0.0
        for _f in _sp_d["fall"]:
            _a_d = _sym_mlp_f32(np.asarray(_f["obs"], dtype=np.float32), _om_d, _os_d, _lg_d, len(_man_d["leder"]), _op_d, _og_d, _ap_d, _ag_d, obs_clip=None)
            _max_act_d = max(_max_act_d, float(np.max(np.abs(_a_d.astype(np.float64) - np.asarray(_f["act"], dtype=np.float64)))))
        assert _max_act_d < 1e-6, f"Fristående diskprov MLP diff={_max_act_d}"
        # Verifiera även 10 steg i ren disk-MjModel från fall[0] -> fall[1] -> fall[2]!
        _d_d.ctrl[:] = np.asarray(_sp_d["fall"][0]["ctrl_forvantad"], dtype=np.float64)
        for _ in range(10):
            mujoco.mj_step(_m_d, _d_d)
        _q1_diff = float(np.max(np.abs(_d_d.qpos - np.asarray(_sp_d["fall"][1]["qpos"], dtype=np.float64))))
        assert _q1_diff < 1e-9, f"Fristående diskprov qpos[1] diff={_q1_diff}"
        print(f"[FRISTÅENDE DISKPROV] z0={_z0_disk*1e3:.3f}mm kake_marg={(_sp_d['fall'][0]['qpos'][7+_ki_d]-_klo_d):.5f}rad mlp_diff={_max_act_d:.2e} q1_diff={_q1_diff:.2e} GRÖN", flush=True)

        # 8. Skriv LEVERANS_ALT6350.md och SHA256SUMS.txt
        (ut_dir / "LEVERANS_ALT6350.md").write_text(
            f"""# Leverans Alt 6350 — `Tyrannosaurus_rex` rak gång 1,30 m/s (`hektar-policy-v1`, v2)

- **Datum:** 2026-12-23
- **Fysikvariant:** `trex_d58_sd3_p01_solref006_j20_zfix_v2` (fryst `Arm D snap_04`, SHA-256 `{D04_SHA256}`)
- **Underlag:** Astra 6.3 Omgång 9 GODKÄND för frysning och exportarbete (`60/60` rakprov, `60/60` G11, `20/20` knuffar, `0/800 000` ledövertramp, `p90_max = 0,0781 m/s` rak / `0,0911 m/s` knuff, lägsta z inkl. start `-3,43 mm`, toppkraft `5,67 BW`, ursprungliga XML-momentgränser bevarade).
- **Slut-till-slut från exporterad `policy_vikter.f32` + `ref_ga_q.f32`:** `10/10` rakprov (`p90_max = {p90_rak:.4f} m/s`) + `5/5` knuffar (`p90_max = {p90_kn:.4f} m/s`).
- **Kroppstyp:** `tvabent` | `obs_dim = {obs_dim}` | `action_dim = {nu}` | `500 Hz / 50 Hz` | `obs_raw_clip = 10.0` | `obs_norm_clip = null`
- **Styrkedja:** `ref_ga` (`1,30 m/s`, `1,15 s`) + `hals_lyft = -0,040 rad` + lugna armar (`≤ 0,050 rad`) + fryst `trex_d58_sd3_motor` (`0,40 s` ramp, FÖRE P0-A) + P0-A (`yaw_lar_kp=0,20, kd=0,03, cos=0,030, kake_marginal=0,012`).
- **Ren Rust-verifierare (v6-standard):** `n10/rorelser/verif_alt6350_trex_hektar.rs` (strikt RFC-8259 JSON- & XML-trädparser, default-arv, `solref="0.006 1"` på 5 geometrier, exakt 3D-FK på `z_start_m`, Astras 2 verkliga klippningsrödprov, 12 spelarprov före/under/efter `0,40 s`-rampen samt inbyggd ren Rust SHA-256 `--pin-sha256`).
""",
            encoding="utf-8",
        )
        sums = []
        for fn in sorted(p for p in ut_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt"):
            sums.append(f"{hashlib.sha256(fn.read_bytes()).hexdigest()}  {fn.name}")
        (ut_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
        print(f"ALT6350_TREX_EXPORT_KLAR: {ut_dir} ({len(sums)} filer)", flush=True)


if __name__ == "__main__":
    main()
