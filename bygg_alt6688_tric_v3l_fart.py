#!/usr/bin/env python3
"""Bygger Alt 6688 (drive-fri Google Colab L4-finputsning av Triceratops horridus V3L/V3M med 48 ställdon):
  - Behåller 100 % oförändrat 48-ställdons V3L-skelett & 1:1 sulmått (så triceratops_alt6672_v3m.glb passar rakt på!).
  - Uppgraderar ref_ga.npz till full Alt 6515-kalibrerad knä-/armbågs-/vriströrlighet + cykel_s=1,38 s (v_ref=1,15 m/s)
    kombinerat med aktiva rörliga skulderblad (skulderblad_H/V pitch +-6°, roll 3,3°).
  - Varmstartar direkt från Alt 6672 best_params.pkl med --yaw-lar-kp=0.20 --yaw-lar-kd=0.03 --yaw-lar-cos=0.03
    och --fyrbent-rak-w=18.0 för full gång-/travfart (~1,15–2,30 m/s) och grind11 = 10/10!
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import pickle
import shutil
import sys

import mujoco
import numpy as np

REPO = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
SRC_PKG = REPO / "alt6672_tric_v3l_pkg"
DST_PKG = REPO / "alt6688_tric_v3l_pkg"
WS_PKL = pathlib.Path(
    "/home/hakan/varelser-arb/alt6672_v3l_resultat/work_alt6672_tric_v3l_fas2/"
    "triceratops_horridus_alt6672_v3l_f2_best_params.pkl"
)
sys.path.insert(0, str(REPO / "alt6042_trex_last/kod"))


def bygg_paket():
    art_src = SRC_PKG / "arter/Triceratops_horridus"
    art_dst = DST_PKG / "arter/Triceratops_horridus"
    ws_dst = DST_PKG / "varmstart"
    art_dst.mkdir(parents=True, exist_ok=True)
    ws_dst.mkdir(parents=True, exist_ok=True)

    # Kopiera 1:1 XML, mappning och spec (oförändrad geometri & 48 ställdon -> 100 % kompatibel med V3M!)
    for fn in ("Triceratops_horridus_alt3471.xml", "Triceratops_horridus_mappning.json"):
        shutil.copy2(art_src / fn, art_dst / fn)
    shutil.copy2(WS_PKL, ws_dst / "tric_v3l_alt6672_best_ws.pkl")

    # Uppgradera ref_ga.npz: full Alt 6515-matchad steglängd/frigång (cykel_s=1,38 s, 66 % stöd) + rörliga skulderblad!
    xml_path = art_dst / "Triceratops_horridus_alt3471.xml"
    m_final = mujoco.MjModel.from_xml_path(str(xml_path))
    mapp = json.loads((art_dst / "Triceratops_horridus_mappning.json").read_text(encoding="utf-8"))
    qpos_stand = np.array(mapp["qpos_stand"], dtype=np.float64)
    fot_sites = list(mapp["fot_sites"])
    act_namn = [mujoco.mj_id2name(m_final, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m_final.nu)]
    idx_a = {nm: i for i, nm in enumerate(act_namn)}

    N = 128
    duty = 0.66
    cykel_s = 1.38
    v_ref = 1.15
    q_ref = np.zeros((N, m_final.nu), dtype=np.float64)

    def asym_stride(phi01: float, d: float) -> float:
        if phi01 < d:
            u = phi01 / d
            return 1.0 - 2.0 * u
        u = (phi01 - d) / (1.0 - d)
        return -math.cos(math.pi * u)

    def asym_swing(phi01: float, d: float) -> float:
        if phi01 < d:
            return 0.0
        u = (phi01 - d) / (1.0 - d)
        return math.sin(math.pi * u)

    def asym_load(phi01: float, d: float) -> float:
        if phi01 >= d:
            return 0.0
        u = phi01 / d
        return math.sin(math.pi * u)

    phases_leg = {"fram_H": 0.0, "fram_V": 0.5, "bak_H": 0.5, "bak_V": 0.0}
    for k in range(N):
        f0 = k / float(N)
        for side, sgn in (("H", -1.0), ("V", +1.0)):
            # Bakben: Alt 6515-matchat fullt steg (span ~0,52 rad lår, ~0,48 rad knä, ~0,52 rad vrist)
            pb = (f0 + phases_leg[f"bak_{side}"]) % 1.0
            st_b = asym_stride(pb, duty)
            sw_b = asym_swing(pb, duty)
            ld_b = asym_load(pb, duty)
            q_ref[k, idx_a[f"act_bak_lar_{side}_pitch"]]   = -0.08 - 0.26 * st_b - 0.09 * sw_b
            q_ref[k, idx_a[f"act_bak_skank_{side}_pitch"]] = +0.26 + 0.16 * ld_b + 0.46 * sw_b
            q_ref[k, idx_a[f"act_bak_fot_{side}_pitch"]]   = -0.22 + 0.20 * st_b - 0.28 * sw_b
            q_ref[k, idx_a[f"act_bak_lar_{side}_roll"]]    = sgn * (0.03 * ld_b)

            # Framben + RÖRLIGT SKULDERBLAD (full 1,15 m/s gång & mjuk 4:51-skulderglidning!)
            pf = (f0 + phases_leg[f"fram_{side}"]) % 1.0
            st_f = asym_stride(pf, duty)
            sw_f = asym_swing(pf, duty)
            ld_f = asym_load(pf, duty)
            q_ref[k, idx_a[f"act_skulderblad_{side}_pitch"]] = -0.105 * st_f
            q_ref[k, idx_a[f"act_skulderblad_{side}_roll"]]  = sgn * (0.055 * ld_f)
            q_ref[k, idx_a[f"act_fram_lar_{side}_pitch"]]    = +0.04 - 0.24 * st_f - 0.10 * sw_f
            q_ref[k, idx_a[f"act_fram_lar_{side}_roll"]]     = sgn * (0.03 * ld_f - 0.015 * sw_f)
            q_ref[k, idx_a[f"act_fram_skank_{side}_pitch"]]  = -0.14 - 0.20 * ld_f - 0.36 * sw_f
            q_ref[k, idx_a[f"act_fram_fot_{side}_pitch"]]    = +0.07 + 0.18 * st_f + 0.22 * sw_f

        # Rak och lugn bål/nacke + motfas-svans
        s_lat = math.sin(2.0 * math.pi * f0)
        q_ref[k, idx_a["act_rygg_mitt_yaw"]]   = +0.025 * s_lat
        q_ref[k, idx_a["act_rygg_fram_yaw"]]   = -0.022 * s_lat
        q_ref[k, idx_a["act_hals_bas_yaw"]]    = +0.015 * s_lat
        q_ref[k, idx_a["act_svans_rot_yaw"]]   = -0.080 * s_lat
        q_ref[k, idx_a["act_svans_mitt_yaw"]]  = -0.125 * math.sin(2.0 * math.pi * (f0 - 0.10))
        q_ref[k, idx_a["act_svans_spets_yaw"]] = -0.160 * math.sin(2.0 * math.pi * (f0 - 0.20))

    # Säkerhetsmarginal 10 % innanför jnt_range på samtliga 48 leder
    for i_a in range(m_final.nu):
        jid = int(m_final.actuator_trnid[i_a, 0])
        j_lo, j_hi = float(m_final.jnt_range[jid, 0]), float(m_final.jnt_range[jid, 1])
        marg = 0.10 * (j_hi - j_lo)
        q_ref[:, i_a] = np.clip(q_ref[:, i_a], j_lo + marg, j_hi - marg)

    d_k = mujoco.MjData(m_final)
    root_z_rel = np.zeros(N, dtype=np.float32)
    z0_stand = float(qpos_stand[2])
    s_ids_f = [mujoco.mj_name2id(m_final, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]
    for k in range(N):
        d_k.qpos[:] = qpos_stand
        d_k.qpos[7:] = q_ref[k]
        mujoco.mj_forward(m_final, d_k)
        min_z = min(float(d_k.site_xpos[i, 2]) for i in s_ids_f)
        root_z_rel[k] = float((z0_stand - min_z) - z0_stand)

    np.savez(
        art_dst / "Triceratops_horridus_ref_ga.npz",
        q_ref=q_ref.astype(np.float32),
        v_ref=np.float32(v_ref),
        cykel_s=np.float32(cykel_s),
        duty_factor=np.float32(duty),
        root_z_rel=root_z_rel,
        act_namn=np.array(act_namn),
    )

    spec_src = json.loads((SRC_PKG / "spec_tric_v3l_alt6672.json").read_text(encoding="utf-8"))
    spec_src["Triceratops_horridus"]["alt"] = "Alt 6688"
    spec_src["Triceratops_horridus"]["cykel_s"] = cykel_s
    (DST_PKG / "spec_tric_v3l_alt6688.json").write_text(json.dumps(spec_src, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALT 6688 PAKET BYGGT: {DST_PKG} (cykel={cykel_s}s, v_ref={v_ref}, nu={m_final.nu})", flush=True)


def torrtesta():
    import alt4759_art_miljo as am
    import colab_trana_alt4890_trex_p0_omg2 as b2
    import pilot_playground_alt3716 as pp

    sp = json.loads((DST_PKG / "spec_tric_v3l_alt6688.json").read_text(encoding="utf-8"))["Triceratops_horridus"]
    art_dir = DST_PKG / "arter/Triceratops_horridus"
    doc = json.loads((art_dir / "Triceratops_horridus_mappning.json").read_text(encoding="utf-8"))
    doc["xml"] = str(art_dir / "Triceratops_horridus_alt3471.xml")
    cfg = am.make_alt4759_art_config(
        ar_fyrbent=True, v_min=float(sp["v_min"]), v_max=float(sp["v_max"]),
        sim_dt=float(sp["sim_dt"]), ctrl_dt=0.02, cmd_v_norm=float(sp["cmd_v_norm"]),
        mjx_impl="jax", bevara_xml_forcerange=True, solref_kontakt_t=0.008,
        zfix_v2=True, fyrbent_rygg_stod=True, fyrbent_rak_w=18.0,
        yaw_lar_kp=0.20, yaw_lar_kd=0.03, yaw_lar_cos=0.03,
    )
    env = am.Alt4759ArtEnv(doc, cfg, ref_ga_path=str(art_dir / "Triceratops_horridus_ref_ga.npz"), anvand_ref_residual=True)
    o_perm, o_sign, a_perm, a_sign = b2.bygg_obs_spegel_karta(env)
    assert np.array_equal(o_perm[o_perm], np.arange(len(o_perm))), "o_perm inte involutiv!"
    assert np.array_equal(a_perm[a_perm], np.arange(len(a_perm))), "a_perm inte involutiv!"
    assert np.allclose(o_sign * o_sign[o_perm], 1.0), "o_sign inte involutiv!"
    assert np.allclose(a_sign * a_sign[a_perm], 1.0), "a_sign inte involutiv!"
    ob = pickle.load(open(DST_PKG / "varmstart/tric_v3l_alt6672_best_ws.pkl", "rb"))
    assert len(ob[0].mean) == env.observation_size, f"ws obs {len(ob[0].mean)} != {env.observation_size}"
    pol = ob[1]["params"]
    out_d = pol[sorted(pol.keys())[-1]]["bias"].shape[0]
    assert out_d == 2 * env.action_size, f"ws 2*nu {out_d} != {2 * env.action_size}"
    ok_k1 = pp.k1_cpu_nollprov(env, "Triceratops_Alt6688", float(sp["v_ref"]))
    assert ok_k1, "K1 CPU-nollprov RÖD för Alt 6688!"
    print(f"TORRTEST ALT 6688 GRÖN: obs={env.observation_size} nu={env.action_size} spegel=INVOLUTIV ws=MATCH K1=GRÖN", flush=True)


def skapa_notebook():
    src = """import hashlib, os, subprocess, sys, tarfile, time
from pathlib import Path

t_tot = time.time()
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

REPO_DIR = Path("/content/hcsim-colab")
if REPO_DIR.exists():
    subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "origin", "alt4128-trex"], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "-B", "alt4128-trex", "origin/alt4128-trex"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "--branch", "alt4128-trex",
                    "https://github.com/Smurfen1/hcsim-colab.git", str(REPO_DIR)], check=True)

head_sha = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "--short", "HEAD"], text=True).strip()
print(f"=== ALT 6688 TRICERATOPS V3L/V3M FART & GRIND11 FINPUTSNING (48 LEDER, SKULDERBLAD, YAW-LAR + RAK-W=18) | HEAD={head_sha} ===", flush=True)

need_pip = False
try:
    import mujoco, brax
    from mujoco_playground._src import mjx_env, wrapper
    if mujoco.__version__ != "4.1.0":
        need_pip = True
except Exception:
    need_pip = True

if need_pip:
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
        "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax==0.14.2",
        "playground==0.2.0", "flax==0.12.12", "optax==0.2.9", "ml-collections==1.1.0",
    ], check=True)

SKRIPT = REPO_DIR / "alt6042_trex_last" / "kod" / "colab_trana_alt5847_art.py"
PKG = REPO_DIR / "alt6688_tric_v3l_pkg"
WS0 = PKG / "varmstart" / "tric_v3l_alt6672_best_ws.pkl"
od1 = Path("/content/work_alt6688_tric_v3l_steg1")
od2 = Path("/content/work_alt6688_tric_v3l_steg2")
logs = []

# Steg 1 (26.2M steg, lr=5e-5): lyft fart från 0,61 -> ~1,15 m/s + lås rakhet (yaw_lar + fyrbent_rak_w=18)!
cmd1 = [
    sys.executable, "-u", str(SKRIPT), "Triceratops_horridus", "26214400", "1024",
    "--lr=5.0e-5", "--ent=0.0005", "--num-evals=10", "--knuff-prob=0.35",
    "--seed=6688", "--impl=warp", "--naconmax=32768", "--njmax=200",
    "--tag=alt6688_v3l_s1", f"--pkg-dir={PKG}", "--spec=spec_tric_v3l_alt6688.json",
    f"--out-dir={od1}", f"--warmstart={WS0}", "--eval-ws",
    "--steg2-granser", "--snabb-cgrind",
    "--bevara-xml-forcerange", "--solref-kontakt=0.008", "--zfix-v2",
    "--fyrbent-flyg-kostnad=45.0", "--fyrbent-rygg-stod",
    "--fyrbent-rak-w=18.0", "--yaw-lar-kp=0.20", "--yaw-lar-kd=0.03", "--yaw-lar-cos=0.03",
    "--fot-svans-marg-10", "--feet-slip-mult=1.4", "--jnt-lim-mult=2.2", "--kake-marginal=0.012",
    "--alt6058-rak-andel=0.70", "--rak-v-mal=1.15", "--v-eval=1.15",
]
lp1 = Path("/content/alt6688_v3l_s1.log")
logs.append(lp1)
print("\\n================ [ALT 6688 STEG 1: FART & RAKHET 26.2M (VARMSTART ALT 6672)] ================", flush=True)
with open(lp1, "w", encoding="utf-8") as lf:
    p = subprocess.Popen(cmd1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        lf.write(line)
        if any(k in line for k in ("=== ", "[K1 ", "[AUDIT ", "[alt6688", "TRÄNING KLAR", "KLAR_", "rak20s=", "C-GRIND VINNARE", "Error", "Traceback")):
            print(line, end="", flush=True)
    rc1 = p.wait()

# Steg 2 (15.7M steg, lr=1e-5): strama åt fotglidning (p90 < 0.12) & noll ledövertramp med bibehållen fart & grind11!
ws_s1 = od1 / "triceratops_horridus_alt6688_v3l_s1_cgrind_best_params.pkl"
if not ws_s1.is_file():
    ws_s1 = od1 / "triceratops_horridus_alt6688_v3l_s1_best_params.pkl"
rc2 = -1
if rc1 == 0 and ws_s1.is_file():
    cmd2 = [
        sys.executable, "-u", str(SKRIPT), "Triceratops_horridus", "15728640", "1024",
        "--lr=1.0e-5", "--ent=0.0001", "--num-evals=10", "--knuff-prob=0.35",
        "--seed=6689", "--impl=warp", "--naconmax=32768", "--njmax=200",
        "--tag=alt6688_v3l_s2", f"--pkg-dir={PKG}", "--spec=spec_tric_v3l_alt6688.json",
        f"--out-dir={od2}", f"--warmstart={ws_s1}", "--eval-ws",
        "--steg2-granser", "--snabb-cgrind",
        "--bevara-xml-forcerange", "--solref-kontakt=0.008", "--zfix-v2",
        "--fyrbent-flyg-kostnad=45.0", "--fyrbent-rygg-stod",
        "--fyrbent-rak-w=18.0", "--yaw-lar-kp=0.20", "--yaw-lar-kd=0.03", "--yaw-lar-cos=0.03",
        "--fot-svans-marg-10", "--glid-frekv-w=2.0", "--glid-kant-w=0.0",
        "--feet-slip-mult=2.0", "--jnt-lim-mult=2.5", "--kake-marginal=0.012",
        "--alt6058-rak-andel=0.70", "--rak-v-mal=1.15", "--v-eval=1.15",
    ]
    lp2 = Path("/content/alt6688_v3l_s2.log")
    logs.append(lp2)
    print("\\n================ [ALT 6688 STEG 2: GLID & GRIND11 FINPOLERING 15.7M] ================", flush=True)
    with open(lp2, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd2, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            lf.write(line)
            if any(k in line for k in ("=== ", "[K1 ", "[AUDIT ", "[alt6688", "TRÄNING KLAR", "KLAR_", "rak20s=", "C-GRIND VINNARE", "Error", "Traceback")):
                print(line, end="", flush=True)
        rc2 = p.wait()

tar_path = Path("/content/alt6688_triceratops_v3l_fart_resultat.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    for od in (od1, od2):
        if od.is_dir():
            for fn in sorted(od.rglob("*")):
                if fn.is_file() and fn.suffix in (".pkl", ".json"):
                    tf.add(fn, arcname=f"{od.name}/{fn.relative_to(od)}")
    for lp in logs:
        if lp.is_file():
            tf.add(lp, arcname=lp.name)

sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
mb = tar_path.stat().st_size / 1e6
print(f"\\n=== ALT 6688 KLAR rc1={rc1} rc2={rc2} på {(time.time()-t_tot)/60.0:.1f} min | {tar_path} ({mb:.1f} MB) sha256={sha} ===", flush=True)
try:
    from google.colab import files
    files.download(str(tar_path))
except Exception as e:
    print(f"files.download ej tillgänglig: {e}", flush=True)
"""
    nb_path = REPO / "Alt6688_Triceratops_V3L_Fart_Grind11_L4_Warp.ipynb"
    nb = {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
        "cells": [{
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [line + "\n" for line in src.splitlines()],
        }],
    }
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"NOTEBOOK SKAPAD: {nb_path.name}", flush=True)


if __name__ == "__main__":
    bygg_paket()
    torrtesta()
    skapa_notebook()
    print("ALT6688_BYGGT_OCH_TORRTESTAT_OK!", flush=True)
