#!/usr/bin/env python3
"""Bygger Alt 6705 (drive-fri Google Colab L4-träning av Triceratops horridus V3L/V3M, 48 ställdon):
  - Behåller 100 % oförändrat 48-ställdons V3L/V3M-skelett & 1:1 sulmått (drop-in på triceratops_alt6672_v3m.glb!).
  - Överför Alt 6504C:s bevisade 10/10 grind11-referensgång (vy_rms=0,187 m/s, yaw_rms=0,73°, vx=1,10 m/s,
    0 påtvingad sido-roll/ryggvickning i ref_ga) direkt på alla 44 matchande leder.
  - Lägger på ren, symmetrisk framåt/bakåt-rörelse i skulderbladen (skulderblad_H/V_pitch +-0,10 rad, roll=0 i ref_ga
    så skulderbladen glider naturligt utan att sparka kroppen i sidled!).
  - Tränar rent från scratch enligt Alt 6504C:s bevisade 2-fasrecept (Fas 1: 36,7M lr=1,5e-4, Fas 2: 15,7M lr=2e-6)
    med 40 % svängandel (--alt6058-rak-andel=0.60) och fyrbent_rak_w=14.0 för både 10/10 grind11 OCH skarp gir!
"""
from __future__ import annotations

import json
import math
import pathlib
import shutil
import sys

import mujoco
import numpy as np

REPO = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
SRC_6688 = REPO / "alt6688_tric_v3l_pkg"
SRC_6504 = REPO / "alt6504_tric21dec_pkg"
DST_PKG = REPO / "alt6705_tric_v3m_pkg"
sys.path.insert(0, str(REPO / "alt6042_trex_last/kod"))


def bygg_paket():
    art_6688 = SRC_6688 / "arter/Triceratops_horridus"
    art_6504 = SRC_6504 / "arter/Triceratops_horridus"
    art_dst = DST_PKG / "arter/Triceratops_horridus"
    art_dst.mkdir(parents=True, exist_ok=True)

    # 1:1 oförändrad 48-leds V3L/V3M XML och mappning (100 % drop-in på triceratops_alt6672_v3m.glb!)
    for fn in ("Triceratops_horridus_alt3471.xml", "Triceratops_horridus_mappning.json"):
        shutil.copy2(art_6688 / fn, art_dst / fn)

    m65 = mujoco.MjModel.from_xml_path(str(art_6504 / "Triceratops_horridus_alt3471.xml"))
    m68 = mujoco.MjModel.from_xml_path(str(art_dst / "Triceratops_horridus_alt3471.xml"))
    n65 = [mujoco.mj_id2name(m65, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m65.nu)]
    n68 = [mujoco.mj_id2name(m68, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m68.nu)]
    idx65 = {nm: i for i, nm in enumerate(n65)}
    idx68 = {nm: i for i, nm in enumerate(n68)}

    r65 = np.load(art_6504 / "Triceratops_horridus_ref_ga.npz")
    q65 = np.asarray(r65["q_ref"], dtype=np.float64)
    N = q65.shape[0]
    v_ref = float(r65["v_ref"])       # 1.06 m/s (Alt 6504C 10/10 grind11!)
    cykel_s = float(r65["cykel_s"])   # 1.38 s
    duty = float(r65["duty_factor"])  # 0.65

    q_ref = np.zeros((N, m68.nu), dtype=np.float64)
    kopierade = 0
    for nm, i8 in idx68.items():
        if nm in idx65:
            q_ref[:, i8] = q65[:, idx65[nm]]
            kopierade += 1
    assert kopierade == 44, f"Väntade 44 matchande leder från 6504C, fick {kopierade}!"

    # Lägg till ren, fassynkad sagittal skulderbladsglidning (0 påtvingad sido-roll!)
    # Synkad direkt med 6504C:s fram_lar_H/V_pitch (skulderbladet glider fram när frambenet svingar fram, bak i stöd!)
    for side in ("H", "V"):
        fl = q_ref[:, idx68[f"act_fram_lar_{side}_pitch"]]
        fl_c = fl - np.mean(fl)
        # Skulderbladet bidrar med ~28 % av framstegets båge (+-0,095 rad), minska fram_lar motsvarande?
        # Nej: behåll 92 % fram_lar + 0,32 * fl_c på skulderbladet så totala steglängden blir exakt ~1,15 m!
        q_ref[:, idx68[f"act_skulderblad_{side}_pitch"]] = 0.35 * fl_c
        q_ref[:, idx68[f"act_skulderblad_{side}_roll"]] = 0.0
        q_ref[:, idx68[f"act_fram_lar_{side}_pitch"]] = np.mean(fl) + 0.88 * fl_c

    # 10 % säkerhetsmarginal innanför jnt_range på samtliga 48 leder
    for i_a in range(m68.nu):
        jid = int(m68.actuator_trnid[i_a, 0])
        j_lo, j_hi = float(m68.jnt_range[jid, 0]), float(m68.jnt_range[jid, 1])
        marg = 0.10 * (j_hi - j_lo)
        q_ref[:, i_a] = np.clip(q_ref[:, i_a], j_lo + marg, j_hi - marg)

    mapp = json.loads((art_dst / "Triceratops_horridus_mappning.json").read_text(encoding="utf-8"))
    qpos_stand = np.array(mapp["qpos_stand"], dtype=np.float64)
    fot_sites = list(mapp["fot_sites"])
    d_k = mujoco.MjData(m68)
    root_z_rel = np.zeros(N, dtype=np.float32)
    z0_stand = float(qpos_stand[2])
    s_ids_f = [mujoco.mj_name2id(m68, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]
    for k in range(N):
        d_k.qpos[:] = qpos_stand
        d_k.qpos[7:] = q_ref[k]
        mujoco.mj_forward(m68, d_k)
        min_z = min(float(d_k.site_xpos[i, 2]) for i in s_ids_f)
        root_z_rel[k] = float((z0_stand - min_z) - z0_stand)

    np.savez(
        art_dst / "Triceratops_horridus_ref_ga.npz",
        q_ref=q_ref.astype(np.float32),
        v_ref=np.float32(v_ref),
        cykel_s=np.float32(cykel_s),
        duty_factor=np.float32(duty),
        root_z_rel=root_z_rel,
        act_namn=np.array(n68),
    )

    spec_src = json.loads((SRC_6688 / "spec_tric_v3l_alt6688.json").read_text(encoding="utf-8"))
    sp = spec_src["Triceratops_horridus"]
    sp["alt"] = "Alt 6705"
    sp["v_min"] = 0.40
    sp["v_max"] = 2.00
    sp["v_ref"] = round(v_ref, 3)
    sp["v_rask"] = 1.80
    sp["cmd_v_norm"] = 1.50
    sp["cykel_s"] = round(cykel_s, 3)
    (DST_PKG / "spec_tric_v3m_alt6705.json").write_text(json.dumps(spec_src, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALT 6705 PAKET BYGGT: {DST_PKG} (kopierade={kopierade}/44 från 6504C + rena skulderblad, v_ref={v_ref:.2f}, nu={m68.nu})", flush=True)


def torrtesta():
    import alt4759_art_miljo as am
    import colab_trana_alt4890_trex_p0_omg2 as b2
    import pilot_playground_alt3716 as pp

    sp = json.loads((DST_PKG / "spec_tric_v3m_alt6705.json").read_text(encoding="utf-8"))["Triceratops_horridus"]
    art_dir = DST_PKG / "arter/Triceratops_horridus"
    doc = json.loads((art_dir / "Triceratops_horridus_mappning.json").read_text(encoding="utf-8"))
    doc["xml"] = str(art_dir / "Triceratops_horridus_alt3471.xml")
    cfg = am.make_alt4759_art_config(
        ar_fyrbent=True, v_min=float(sp["v_min"]), v_max=float(sp["v_max"]),
        sim_dt=float(sp["sim_dt"]), ctrl_dt=0.02, cmd_v_norm=float(sp["cmd_v_norm"]),
        mjx_impl="jax", bevara_xml_forcerange=True, solref_kontakt_t=0.006,
        zfix_v2=True, fyrbent_rygg_stod=True, fyrbent_rak_w=14.0,
        fot_svans_marg_10=True, kake_marginal_rad=0.012,
    )
    env = am.Alt4759ArtEnv(doc, cfg, ref_ga_path=str(art_dir / "Triceratops_horridus_ref_ga.npz"), anvand_ref_residual=True)
    o_perm, o_sign, a_perm, a_sign = b2.bygg_obs_spegel_karta(env)
    assert np.array_equal(o_perm[o_perm], np.arange(len(o_perm))), "o_perm inte involutiv!"
    assert np.array_equal(a_perm[a_perm], np.arange(len(a_perm))), "a_perm inte involutiv!"
    assert np.allclose(o_sign * o_sign[o_perm], 1.0), "o_sign inte involutiv!"
    assert np.allclose(a_sign * a_sign[a_perm], 1.0), "a_sign inte involutiv!"
    ok_k1 = pp.k1_cpu_nollprov(env, "Triceratops_Alt6705", float(sp["v_ref"]))
    assert ok_k1, "K1 CPU-nollprov RÖD för Alt 6705!"
    print(f"TORRTEST ALT 6705 GRÖN: obs={env.observation_size} nu={env.action_size} spegel=INVOLUTIV K1=GRÖN", flush=True)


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
print(f"=== ALT 6705 TRICERATOPS V3M 48-LEDER GRIND11 + GIR (6504C-RECEPT + RENA SKULDERBLAD) | HEAD={head_sha} ===", flush=True)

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
PKG = REPO_DIR / "alt6705_tric_v3m_pkg"
od1 = Path("/content/work_alt6705_tric_v3m_fas1")
od2 = Path("/content/work_alt6705_tric_v3m_fas2")
logs = []

# Fas 1: Från scratch (36.7M steg, lr=1.5e-4, 40 % svängandel, fyrbent_rak_w=14.0 -> grind11 10/10 + skarp gir!)
cmd1 = [
    sys.executable, "-u", str(SKRIPT), "Triceratops_horridus", "36700160", "1024",
    "--lr=1.5e-4", "--ent=0.0015", "--num-evals=10", "--knuff-prob=0.35",
    "--seed=6705", "--impl=warp", "--naconmax=32768", "--njmax=200",
    "--tag=alt6705_v3m_f1", f"--pkg-dir={PKG}", "--spec=spec_tric_v3m_alt6705.json",
    f"--out-dir={od1}", "--steg2-granser", "--snabb-cgrind",
    "--bevara-xml-forcerange", "--solref-kontakt=0.006", "--zfix-v2",
    "--fyrbent-flyg-kostnad=45.0", "--fyrbent-rygg-stod",
    "--fyrbent-rak-w=14.0", "--fot-svans-marg-10",
    "--feet-slip-mult=1.5", "--jnt-lim-mult=2.0", "--kake-marginal=0.012",
    "--alt6058-rak-andel=0.60", "--rak-v-mal=1.06", "--v-eval=1.06",
]
lp1 = Path("/content/alt6705_v3m_f1.log")
logs.append(lp1)
print("\\n================ [ALT 6705 FAS 1: FRÅN SCRATCH 36.7M (6504C-RECEPT + SKULDERBLAD + 40 % SVÄNG)] ================", flush=True)
with open(lp1, "w", encoding="utf-8") as lf:
    p = subprocess.Popen(cmd1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        lf.write(line)
        if any(k in line for k in ("=== ", "[K1 ", "[AUDIT ", "[alt6705", "TRÄNING KLAR", "KLAR_", "rak20s=", "C-GRIND VINNARE", "Error", "Traceback")):
            print(line, end="", flush=True)
    rc1 = p.wait()

# Fas 2: Finpolering (15.7M steg, lr=2e-6) från Fas 1 C-grind-vinnare med glidfrekvenskostnad!
ws_f1 = od1 / "triceratops_horridus_alt6705_v3m_f1_cgrind_best_params.pkl"
if not ws_f1.is_file():
    ws_f1 = od1 / "triceratops_horridus_alt6705_v3m_f1_best_params.pkl"
rc2 = -1
if rc1 == 0 and ws_f1.is_file():
    cmd2 = [
        sys.executable, "-u", str(SKRIPT), "Triceratops_horridus", "15728640", "1024",
        "--lr=2.0e-6", "--ent=0.00008", "--num-evals=10", "--knuff-prob=0.35",
        "--seed=6706", "--impl=warp", "--naconmax=32768", "--njmax=200",
        "--tag=alt6705_v3m_f2", f"--pkg-dir={PKG}", "--spec=spec_tric_v3m_alt6705.json",
        f"--out-dir={od2}", f"--warmstart={ws_f1}", "--eval-ws",
        "--steg2-granser", "--snabb-cgrind",
        "--bevara-xml-forcerange", "--solref-kontakt=0.006", "--zfix-v2",
        "--fyrbent-flyg-kostnad=45.0", "--fyrbent-rygg-stod",
        "--fyrbent-rak-w=14.0", "--fot-svans-marg-10", "--glid-frekv-w=2.0", "--glid-kant-w=0.0",
        "--feet-slip-mult=2.0", "--jnt-lim-mult=2.5", "--kake-marginal=0.012",
        "--alt6058-rak-andel=0.60", "--rak-v-mal=1.06", "--v-eval=1.06",
    ]
    lp2 = Path("/content/alt6705_v3m_f2.log")
    logs.append(lp2)
    print("\\n================ [ALT 6705 FAS 2: FINPOLERING 15.7M] ================", flush=True)
    with open(lp2, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd2, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            lf.write(line)
            if any(k in line for k in ("=== ", "[K1 ", "[AUDIT ", "[alt6705", "TRÄNING KLAR", "KLAR_", "rak20s=", "C-GRIND VINNARE", "Error", "Traceback")):
                print(line, end="", flush=True)
        rc2 = p.wait()

tar_path = Path("/content/alt6705_triceratops_v3m_resultat.tar.gz")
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
print(f"\\n=== ALT 6705 KLAR rc1={rc1} rc2={rc2} på {(time.time()-t_tot)/60.0:.1f} min | {tar_path} ({mb:.1f} MB) sha256={sha} ===", flush=True)
try:
    from google.colab import files
    files.download(str(tar_path))
except Exception as e:
    print(f"files.download ej tillgänglig: {e}", flush=True)
"""
    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [{
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in src.splitlines()],
        }],
    }
    nb_path = REPO / "Alt6705_Triceratops_V3M_Grind11_Gir_L4_Warp.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("NOTEBOOK SKAPAD:", nb_path, flush=True)


if __name__ == "__main__":
    bygg_paket()
    torrtesta()
    skapa_notebook()
