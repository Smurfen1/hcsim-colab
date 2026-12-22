#!/usr/bin/env python3
"""Alt 6301 (Rorelser): Exporterar 100 % GRÖN Ankylosaurus magniventris (Alt 6296 / Astra Omgång 4,
40/40 rakprov + 5/5 knuffar med ursprungliga XML-momentgränser) till hektar-policy-v1 för GRAFIK/Hektar,
inkl. kontrollfall med både ctrl_fore_klipp och ctrl_efter_klipp samt slut-till-slut MuJoCo C-verifiering
direkt från det exporterade f32/JSON-paketet!"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import shutil
import struct
import sys
from types import SimpleNamespace as NS

import mujoco
import numpy as np

KOD_DIR = pathlib.Path(__file__).resolve().parent
REPO_DIR = KOD_DIR.parent.parent
sys.path.insert(0, str(KOD_DIR))
sys.path.insert(0, str(REPO_DIR / "alt6256_fysisk_strid_v2"))

import ankylo_alt6296_motor as m6296
import miljo_gemensam as mg
import trana_tvakropps_strid as tv
from verifiera_ankylo_alt6296_gron import _ladda_integrerad_kod


def _svenskt_ben_for_led(led: str) -> str:
    """Mappar lednamn till exakt samma svenskt_ben-konvention som kamp_fysik.rs & triceratops_alt5551."""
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


def _extrakt_lager(params) -> tuple[np.ndarray, np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]:
    norm_p, pol_p = params[0], params[1]
    obs_mean = np.asarray(norm_p.mean, dtype=np.float32)
    obs_std = np.asarray(norm_p.std, dtype=np.float32)
    p = pol_p.get("params", pol_p)
    nycklar = sorted(p.keys(), key=lambda k: int(k.split("_")[-1]) if k.split("_")[-1].isdigit() else 999)
    lager = []
    for k in nycklar:
        w = np.asarray(p[k]["kernel"], dtype=np.float32)
        b = np.asarray(p[k]["bias"], dtype=np.float32)
        lager.append((k, w, b))
    return obs_mean, obs_std, lager


def _raw_mlp_f32(obs: np.ndarray, mean: np.ndarray, std: np.ndarray, lager, obs_clip: float = 5.0) -> np.ndarray:
    x = (obs.astype(np.float32) - mean) / np.maximum(std, np.float32(1e-6))
    x = np.clip(x, np.float32(-obs_clip), np.float32(obs_clip))
    for i, (_, w, b) in enumerate(lager):
        x = x @ w + b
        if i < len(lager) - 1:
            x = x / (np.float32(1.0) + np.exp(-np.clip(x, np.float32(-40.0), np.float32(40.0))))
    return x.astype(np.float32)


def _sym_mlp_f32(obs, mean, std, lager, nu, o_perm, o_sign, a_perm, a_sign) -> np.ndarray:
    l1 = _raw_mlp_f32(obs, mean, std, lager)[:nu]
    om = obs.astype(np.float32)[o_perm] * o_sign
    l2 = _raw_mlp_f32(om, mean, std, lager)[:nu]
    return np.tanh(np.float32(0.5) * (l1 + l2[a_perm] * a_sign)).astype(np.float32)


def main():
    ut_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("/home/hakan/sandbox/pi-rorelser/n10/rorelser/ankylosaurus_alt6301_hektar_policy")
    ut_dir.mkdir(parents=True, exist_ok=True)

    initialize, bygg_obs_spegel_karta, kor_utvardering_p0ef = _ladda_integrerad_kod()
    pkg16 = REPO_DIR / "alt6060_16arter_last"
    art = "Ankylosaurus_magniventris"
    sp = json.loads((pkg16 / "spec_alt6060_16arter.json").read_text(encoding="utf-8"))[art]
    art_dir = pkg16 / "arter" / art
    xml_src = art_dir / f"{art}_alt3471.xml"
    doc = json.loads((art_dir / f"{art}_mappning.json").read_text(encoding="utf-8"))
    doc["xml"] = str(xml_src)
    cfg6296 = json.loads((KOD_DIR / "ankylo_alt6296_parametrar.json").read_text(encoding="utf-8"))
    pkl_path = REPO_DIR / "alt6256_fysisk_strid_v2" / "varmstart" / "ankylosaurus_alt6296_gron_params.pkl"
    sha_pkl = hashlib.sha256(pkl_path.read_bytes()).hexdigest()
    assert sha_pkl == "abbae81c09f8a60573b5a984248fcb4bd492e71b052a4f67ab7f271eb4f7254c"

    cfg = NS(
        ar_fyrbent=True, sim_dt=float(sp["sim_dt"]), cmd_v_norm=float(sp["cmd_v_norm"]),
        anvand_p0a_styrning=True, ledvis_act_scale=True,
        fram_skank_fas=-0.32, fram_fot_fas=0.0,
        kake_marginal_rad=float(cfg6296["jaw"]), hals_lyft_rad=-0.040,
        yaw_lar_kp=0.0, yaw_lar_kd=0.0, yaw_lar_cos=0.0,
        ankylo_alt6296_motor=True, bevara_xml_forcerange=True,
    )
    env = NS(_config=cfg, dt=0.02, n_substeps=10, sp=sp)
    initialize(env, doc, cfg, str(art_dir / f"{art}_ref_ga.npz"))
    env.mj_model = env._mj_model
    env.action_size = env.mj_model.nu
    env.observation_size = int(sp["obs"])
    m = env.mj_model
    raw_m = mujoco.MjModel.from_xml_path(str(xml_src))
    assert np.array_equal(m.actuator_forcerange, raw_m.actuator_forcerange), "XML-momentgränser måste bevaras!"

    nu = int(m.nu)
    obs_dim = int(env.observation_size)
    act_namn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(nu)]
    idx_map = {nm: i for i, nm in enumerate(act_namn)}
    o_perm, o_sign, a_perm, a_sign = bygg_obs_spegel_karta(env)

    params = tv._ladda_pkl_numpy(pkl_path)
    obs_mean, obs_std, lager = _extrakt_lager(params)

    # 1. Skriv policy_vikter.f32 (ren little-endian float32)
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
            lager_meta.append({
                "namn": nm,
                "in_dim": int(w.shape[0]),
                "ut_dim": int(w.shape[1]),
                "aktivering": "silu" if li < len(lager) - 1 else "linear",
                "kernel_byte_offset": k_off,
                "kernel_bytes": len(wb),
                "bias_byte_offset": b_off,
                "bias_bytes": len(bb),
            })

    # 2. Skriv ref_ga_q.f32 och kopiera XML
    q_ref_tab = np.asarray(env._q_ref_tab, dtype=np.float64)
    q_ref_f32 = np.ascontiguousarray(q_ref_tab, dtype="<f4")
    (ut_dir / "ref_ga_q.f32").write_bytes(q_ref_f32.tobytes())
    shutil.copy2(xml_src, ut_dir / xml_src.name)

    # 3. Verifieringstest för MLP (exakt f32-referens + spegelsymmetri)
    rng = np.random.default_rng(6301)
    test_obs = rng.normal(0.0, 0.5, size=(obs_dim,)).astype(np.float32)
    test_act = _sym_mlp_f32(test_obs, obs_mean, obs_std, lager, nu, o_perm, o_sign, a_perm, a_sign)
    test_act_ref = tv._numpy_policy_infer(params, test_obs, o_perm, o_sign, a_perm, a_sign).astype(np.float32)
    mlp_diff = float(np.max(np.abs(test_act - test_act_ref)))
    assert mlp_diff < 1e-5, f"MLP-avvikelse för stor: {mlp_diff}"

    # 4. 6 kontrollfall för hela styrkedjan (P0-A + -0,32 framskenben + 0,012 käkmarginal + ankylo_alt6296_motor med 0,40s ramp)
    # Inkluderar BÅDE ctrl_fore_klipp och ctrl_forvantad efter klippning (Astra Omg4 §7 steg 4)!
    orig_pose = np.asarray(env._orig_pose, dtype=np.float64)
    q_ref_mean = np.mean(q_ref_tab, axis=0)
    grav_ff = np.asarray(env._q_grav_ff_np, dtype=np.float64)
    act_scale = np.asarray(env._act_scale, dtype=np.float64)
    lo = np.asarray(env._lowers, dtype=np.float64)
    hi = np.asarray(env._uppers, dtype=np.float64)
    ref_v = float(env._ref_v)
    sv_i, sh_i = env._p0a_idx["fram_skank_pitch"]
    fall_spec = [
        ("start_t0_ramp0", 0.05, 1.0, 0.0, 0.02, [0.01, -0.02, 0.9997], 0.0),
        ("ramp_mitt_0.2s", 0.94, 1.0, 0.0, -0.05, [-0.02, 0.03, 0.9993], 0.20),
        ("full_stod_tidigt", 0.02, 1.0, 0.0, 0.04, [0.00, 0.01, 0.9999], 1.50),
        ("full_stod_mitt", 0.525, 1.0, 0.0, -0.03, [0.01, -0.01, 0.9999], 5.00),
        ("svang_vanster", 0.37, 1.0, 0.20, 0.06, [0.02, -0.04, 0.9990], 2.00),
        ("sta_still", 0.15, 0.0, 0.0, 0.00, [0.00, 0.00, 1.0000], 3.00),
    ]
    verif_fall = []
    for namn, fas_01, v_mal, wz_mal, yaw_err, grav, tid_s in fall_spec:
        act_f = rng.uniform(-0.85, 0.85, size=(nu,))
        q_base = mg.interpolera_q_ref(fas_01, q_ref_f32.astype(np.float64), q_ref_mean, orig_pose, abs(v_mal), ref_v, np, ramp=1.0).copy()
        qf = mg.interpolera_q_ref((fas_01 - 0.32) % 1.0, q_ref_f32.astype(np.float64), q_ref_mean, orig_pose, abs(v_mal), ref_v, np, ramp=1.0)
        q_base[sv_i] = qf[sv_i]
        q_base[sh_i] = qf[sh_i]
        ctrl_u, _, _, _ = mg.berakna_p0a_styrning(
            q_base, grav_ff, act_f, act_scale, lo, hi,
            fas_01, wz_mal, yaw_err, np.array(grav, dtype=np.float64), v_mal,
            env._p0a_idx, np, ar_fyrbent=True, kake_marginal_rad=float(cfg6296["jaw"]),
        )
        ctrl_u = m6296.korrigera(ctrl_u, fas_01, idx_map, cfg6296["coef"], tid_s, ramp=float(cfg6296["ramp"]), xp=np)
        ctrl_kl = np.clip(ctrl_u, lo, hi)
        verif_fall.append({
            "namn": namn, "fas_01": fas_01, "v_mal": v_mal, "wz_mal": wz_mal,
            "yaw_err": yaw_err, "grav": grav, "tid_s": tid_s,
            "act_filt": [float(x) for x in act_f],
            "ctrl_fore_klipp": [float(x) for x in ctrl_u],
            "ctrl_forvantad": [float(x) for x in ctrl_kl],
        })

    # 5. Bygg komplett policy_manifest.json (hektar-policy-v1)
    leder_meta = []
    for i, nm in enumerate(act_namn):
        led = nm[4:] if nm.startswith("act_") else nm
        jid = int(m.actuator_trnid[i, 0])
        dof = int(m.jnt_dofadr[jid])
        leder_meta.append({
            "index": i,
            "led": led,
            "svenskt_ben": _svenskt_ben_for_led(led),
            "kp_nm_per_rad": round(float(m.actuator_gainprm[i, 0]), 3),
            "kd_nms_per_rad": round(float(-m.actuator_biasprm[i, 2]), 3),
            "max_torque_nm": round(float(abs(m.actuator_forcerange[i, 1])), 3),
            "dof_armature_p01": round(float(m.dof_armature[dof]), 6),
            "lo_rad": float(lo[i]),
            "hi_rad": float(hi[i]),
            "action_scale_rad": float(act_scale[i]),
            "action_offset_rad": float(env._default_pose[i]),
            "grav_ff_rad": float(grav_ff[i]),
        })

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
        "alt": "Alt 6301 / Alt 6296 / Alt 6295 (Astra Omgång 4 GODKÄND)",
        "export_status": "ASTRA_OMG4_GODKAND_40_AV_40",
        "godkand_beslut": "Astra 6.3 Omgång 4 + Alt 6296 integrerad 45-provsreproduktion (2026-12-22): 40/40 kombinerat godkända rakprov (4 oberoende fröserier), 5/5 knuffar, 0,00 % flygfas, 0,00 % ledövertramp i samtliga 45 prov, fotmitt p90 max 0,1179 (< 0,12 m/s), belastat kontaktglid 0,0058 m/s, framstöd >= 51,8 %, roll <= 3,98°, ursprungliga XML-momentgränser bevarade.",
        "art": art,
        "kroppstyp": "fyrbent",
        "policy_kalla_sha256": sha_pkl,
        "vikter_fil": "policy_vikter.f32",
        "vikter_format": "f32_le_row_major",
        "xml_fil": xml_src.name,
        "xml_momentgranser_bevarade": True,
        "fysik_hz": 500,
        "policy_hz": 50,
        "substeg_per_policy": 10,
        "integrator": "euler_med_armature_h_kv",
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
        "obs_ordning": [
            "0..3: lokal uppvektor (tredje raden av backen_R)",
            "3..6: 0.5 * R^T * v_varld",
            "6..9: 0.25 * lokal vinkelhastighet (qvel[3:6])",
            "9..54: qpos[7:] - action_offset_rad i aktuatorordning",
            "54..99: 0.2 * qvel[6:]",
            "99..144: föregående filtrerade handling (initialt 0)",
            "144..148: sin(fas_rad) för [fram_H, fram_V, bak_H, bak_V]",
            "148..152: cos(fas_rad) för [fram_H, fram_V, bak_H, bak_V]",
            "152..155: [v_mal / cmd_v_norm, lindat(yaw - target_yaw_rad), wz_mal]",
        ],
        "start_och_fas": {
            "base_phase_rad": [-math.pi, 0.0, 0.0, -math.pi],
            "frekvensregel": "r / cykel_s om r <= 1.0 annars sqrt(r) / cykel_s där r = |v_mal| / v_ref",
            "kake_start_abs_efter_brus": True,
            "kake_start_ctrl_rad": 0.0,
            "act_filt_start": 0.0,
            "spelarprov_fil": "Alt6301_spelarprov.json",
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
        "obs_norm_clip": 5.0,
        "lager": lager_meta,
        "ref_ga": {
            "fil": "ref_ga_q.f32",
            "n_rutor": int(q_ref_f32.shape[0]),
            "v_ref_m_s": ref_v,
            "cykel_s": float(env._ref_cykel_s),
            "fram_skank_fas": -0.32,
            "orig_pose_rad": [float(x) for x in orig_pose],
        },
        "p0a_styrning": {
            "typ": "p0a_plus_ankylo_alt6296_motor",
            "ar_fyrbent": True,
            "kake_marginal_rad": float(cfg6296["jaw"]),
            "spegla_kakstart": True,
            "p0a_idx": p0a_idx_json,
            "ankylo_alt6296_motor": {
                "aktiv": True,
                "ramp_s": float(cfg6296["ramp"]),
                "coef": [float(x) for x in cfg6296["coef"]],
                "idx_h": {
                    "fram_lar_H_yaw": idx_map["act_fram_lar_H_yaw"],
                    "fram_lar_H_roll": idx_map["act_fram_lar_H_roll"],
                    "fram_lar_H_pitch": idx_map["act_fram_lar_H_pitch"],
                    "fram_skank_H_pitch": idx_map["act_fram_skank_H_pitch"],
                    "fram_fot_H_roll": idx_map["act_fram_fot_H_roll"],
                    "fram_fot_H_pitch": idx_map["act_fram_fot_H_pitch"],
                    "bak_lar_H_pitch": idx_map["act_bak_lar_H_pitch"],
                    "bak_skank_H_pitch": idx_map["act_bak_skank_H_pitch"],
                    "bak_fot_H_pitch": idx_map["act_bak_fot_H_pitch"],
                },
                "idx_v": {
                    "fram_lar_V_yaw": idx_map["act_fram_lar_V_yaw"],
                    "fram_lar_V_roll": idx_map["act_fram_lar_V_roll"],
                    "fram_lar_V_pitch": idx_map["act_fram_lar_V_pitch"],
                    "fram_skank_V_pitch": idx_map["act_fram_skank_V_pitch"],
                    "fram_fot_V_roll": idx_map["act_fram_fot_V_roll"],
                    "fram_fot_V_pitch": idx_map["act_fram_fot_V_pitch"],
                    "bak_lar_V_pitch": idx_map["act_bak_lar_V_pitch"],
                    "bak_skank_V_pitch": idx_map["act_bak_skank_V_pitch"],
                    "bak_fot_V_pitch": idx_map["act_bak_fot_V_pitch"],
                },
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
            "max_abs_diff_f32_mot_pkl": mlp_diff,
            "test_obs": [float(x) for x in test_obs],
            "test_act_forvantad": [float(x) for x in test_act],
        },
    }
    (ut_dir / "policy_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. Slut-till-slut MuJoCo C-prov: kör 10 rakprov (seed 4858) + 5 knuffprov (seed 5880) med vikter/q_ref
    #    laddade DIREKT från den exporterade f32-filen (policy_vikter.f32 + ref_ga_q.f32)!
    vikter_disk = np.frombuffer(vikter_path.read_bytes(), dtype="<f4")
    lager_disk = []
    for lm in lager_meta:
        k0 = lm["kernel_byte_offset"] // 4
        b0 = lm["bias_byte_offset"] // 4
        w = vikter_disk[k0:k0 + lm["in_dim"] * lm["ut_dim"]].reshape(lm["in_dim"], lm["ut_dim"])
        b = vikter_disk[b0:b0 + lm["ut_dim"]]
        lager_disk.append((lm["namn"], w, b))
    q_ref_disk = np.frombuffer((ut_dir / "ref_ga_q.f32").read_bytes(), dtype="<f4").reshape(q_ref_f32.shape).astype(np.float64)
    env._q_ref_tab = q_ref_disk
    inf_disk = lambda o, k: (_sym_mlp_f32(np.asarray(o, dtype=np.float32), obs_mean, obs_std, lager_disk, nu, o_perm, o_sign, a_perm, a_sign), None)
    r_rak = kor_utvardering_p0ef(env, inf_disk, [(1.0, 0.0, 0.0, 0.85, 1.15)] * 10, p90_grans=0.12, max_flyg_pct=0.5, z_min_grans_m=-0.0081, kor_11punktsgrind=True, fro_bas=4858)
    r_knuff = kor_utvardering_p0ef(env, inf_disk, [(1.0, 0.0, 0.0, 0.70, 1.50)] * 5, knuff_tider_dv=[(350, 0.60)], p90_grans=0.25, max_flyg_pct=6.0, z_min_grans_m=-0.008 * float(doc["hoft_m"]), kor_11punktsgrind=True, fro_bas=5880)
    kombi = sum(
        1 for f in r_rak["fron"]
        if f["ok"] and f["grind11"]["godkand"] and f["huv_pct"] >= 90.0
        and abs(f["kake_max_grad"]) <= 12.0 and f["grind11"]["matt"]["led_overtramp_pct"] == 0.0
    )
    p90_max = max(max(f["p90_m_s"]) for f in r_rak["fron"])
    print(f"[EXPORT SLUT-TILL-SLUT FRÅN F32-DISK] rak={kombi}/10 (p90_max={p90_max:.4f}) knuff={r_knuff['klara_allt']}/5", flush=True)
    assert kombi == 10 and r_knuff["klara_allt"] == 5, f"Exportpaket höll ej gränsen: kombi={kombi}/10 knuff={r_knuff['klara_allt']}/5"

    # 7. Generera 10 verkliga MuJoCo-spelarprov direkt under exporten (100 % reproducerbart, ingen extern sökväg!)
    #    Inkluderar 3 konsekutiva startsteg (0, 1, 2) + spridda steg upp till 999 samt explicit act_filt_prev!
    def _generera_spelarprov() -> dict:
        d_sp = mujoco.MjData(m)
        rng_sp = np.random.default_rng(4858)
        fas_start = 0.0
        n_ref = q_ref_disk.shape[0]
        k0 = int(round(fas_start * n_ref)) % n_ref
        z_start_tab = np.asarray(env._z_start_ref_tab, dtype=np.float64)
        dq_ref_tab = np.asarray(env._dq_ref_tab, dtype=np.float64)
        q_noise = rng_sp.normal(0.0, 0.004, size=(nu,))
        q_start = q_ref_disk[k0] + q_noise
        kake_i = int(env._p0a_idx["kake"])
        q_start[kake_i] = abs(float(q_start[kake_i]))
        d_sp.qpos[:] = np.asarray(env._init_q, dtype=np.float64)
        d_sp.qpos[2] = float(z_start_tab[k0])
        d_sp.qpos[7:] = q_start
        d_sp.qvel[:] = 0.0
        d_sp.qvel[0] = 1.0
        d_sp.qvel[6:] = dq_ref_tab[k0]
        d_sp.ctrl[:] = np.clip(q_ref_disk[k0] + grav_ff, lo, hi)
        d_sp.ctrl[kake_i] = 0.0
        mujoco.mj_forward(m, d_sp)

        base_phase = np.array([-math.pi, 0.0, 0.0, -math.pi], dtype=np.float64)
        phase = ((base_phase + 2.0 * math.pi * fas_start + math.pi) % (2.0 * math.pi)) - math.pi
        act_filt = np.zeros(nu, dtype=np.float64)
        target_yaw = 0.0
        v_mal, wz_mal = 1.0, 0.0
        mal_steg = [0, 1, 2, 10, 50, 100, 200, 350, 600, 999]
        mal_set = set(mal_steg)
        q_ref_mean_d = np.mean(q_ref_disk, axis=0)
        act_off = np.asarray(env._default_pose, dtype=np.float64)
        fall_lista = []
        for s in range(1000):
            tid_s = s * 0.02
            rmat = d_sp.xmat[1].reshape(3, 3).copy()
            grav = rmat[2, :].copy()
            lin_lok = rmat.T @ d_sp.qvel[:3]
            ang_lok = d_sp.qvel[3:6].copy()
            yaw_nu = math.atan2(float(rmat[1, 0]), float(rmat[0, 0]))
            yaw_err = (yaw_nu - target_yaw + math.pi) % (2.0 * math.pi) - math.pi
            act_filt_prev = act_filt.copy()
            obs = np.concatenate([
                grav,
                0.5 * lin_lok,
                0.25 * ang_lok,
                d_sp.qpos[7:] - act_off,
                0.2 * d_sp.qvel[6:],
                act_filt_prev,
                np.sin(phase),
                np.cos(phase),
                [v_mal / float(sp["cmd_v_norm"]), yaw_err, wz_mal],
            ])
            obs = np.clip(obs, -10.0, 10.0)
            act = _sym_mlp_f32(obs.astype(np.float32), obs_mean, obs_std, lager_disk, nu, o_perm, o_sign, a_perm, a_sign).astype(np.float64)
            act_filt = 0.5 * act + 0.5 * act_filt_prev
            fas_01 = ((float(phase[0]) + math.pi) / (2.0 * math.pi)) % 1.0
            q_base = mg.interpolera_q_ref(fas_01, q_ref_disk, q_ref_mean_d, orig_pose, abs(v_mal), ref_v, np, ramp=1.0).copy()
            qf = mg.interpolera_q_ref((fas_01 - 0.32) % 1.0, q_ref_disk, q_ref_mean_d, orig_pose, abs(v_mal), ref_v, np, ramp=1.0)
            q_base[sv_i] = qf[sv_i]
            q_base[sh_i] = qf[sh_i]
            ctrl_u, _, _, _ = mg.berakna_p0a_styrning(
                q_base, grav_ff, act_filt, act_scale, lo, hi,
                fas_01, wz_mal, yaw_err, grav, v_mal,
                env._p0a_idx, np, ar_fyrbent=True, kake_marginal_rad=float(cfg6296["jaw"]),
            )
            ctrl_u = m6296.korrigera(ctrl_u, fas_01, idx_map, cfg6296["coef"], tid_s, ramp=float(cfg6296["ramp"]), xp=np)
            ctrl_kl = np.clip(ctrl_u, lo, hi)
            if s in mal_set:
                fall_lista.append({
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
                })
            d_sp.ctrl[:] = ctrl_kl
            for _ in range(10):
                mujoco.mj_step(m, d_sp)
            r_v = abs(v_mal) / max(0.3, ref_v)
            freq = (r_v if r_v <= 1.0 else math.sqrt(r_v)) / float(env._ref_cykel_s)
            phase = ((phase + 2.0 * math.pi * 0.02 * freq + math.pi) % (2.0 * math.pi)) - math.pi
            target_yaw += wz_mal * 0.02
        return {
            "fro": 4858,
            "v_mal": v_mal,
            "wz_mal": wz_mal,
            "mal_steg": mal_steg,
            "z_start_m": [float(x) for x in z_start_tab],
            "dq_ref_rad_s": [[float(c) for c in row] for row in dq_ref_tab],
            "fall": fall_lista,
        }

    spelarprov = _generera_spelarprov()
    (ut_dir / "Alt6301_spelarprov.json").write_text(json.dumps(spelarprov, indent=2, ensure_ascii=False), encoding="utf-8")

    # 8. Skriv LEVERANS_ALT6301.md och SHA256SUMS.txt
    (ut_dir / "LEVERANS_ALT6301.md").write_text(
        f"""# Leverans Alt 6301 — `Ankylosaurus_magniventris` 100 % GRÖN 500 Hz gångpolicy (`hektar-policy-v1`)

- **Datum:** 2026-12-22
- **Underlag:** Astra 6.3 Omgång 4 GODKÄND + Alt 6296 integrerad 45-provsreproduktion (`40/40` kombinerat godkända rakprov + `5/5` knuffar, `0,00 %` flygfas, `0,00 %` ledövertramp i samtliga 45 prov, fotmitt `p90 ≤ 0,1179 < 0,12 m/s`, belastat kontaktglid `0,0058 m/s`, framstöd `≥ 51,8 %`, rollspann `≤ 3,98°`, ursprungliga XML-momentgränser bevarade).
- **Slut-till-slut från exporterad `policy_vikter.f32` + `ref_ga_q.f32`:** `10/10` kombinerat godkända rakprov (`p90_max = {p90_max:.4f} m/s`) + `5/5` knuffar.
- **Kroppstyp:** `fyrbent` | `obs_dim = {obs_dim}` | `action_dim = {nu}` | `500 Hz / 50 Hz`
- **Styrkedja:** P0-A + `fram_skank_fas = -0,32` + `kake_marginal_rad = 0,012` + speglad käkstart + `ankylo_alt6296_motor` (25 koefficienter, `0,40 s` kubisk ramp).
- **Ren Rust-verifierare:** `n10/rorelser/verif_alt6301_ankylo_hektar.rs` (verifierar MLP `< 1e-5`, spegelsymmetri `< 1e-6`, både `ctrl_fore_klipp` och `ctrl_forvantad` på 6 kontrollfall `< 1e-5`, plus rödprov).
""",
        encoding="utf-8",
    )
    sums = []
    for fn in sorted(p for p in ut_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt"):
        sums.append(f"{hashlib.sha256(fn.read_bytes()).hexdigest()}  {fn.name}")
    (ut_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"ALT6301_EXPORT_KLAR: {ut_dir} ({len(sums)} filer)", flush=True)


if __name__ == "__main__":
    main()
