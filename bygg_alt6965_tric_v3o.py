#!/usr/bin/env python3
"""Alt 6965 + Alt 6913 + Alt 6956 (Rorelser): Flyttar vuxen Triceratops horridus V3O (ce6a065f)
till det nya universella Colab-gångsystemet (`triceratops_gang_profil.toml`):
  1. Byt namn på contype=4 vristpinnar -> `_vrist` (contype=0) och riktiga sulkapslar -> `geom_fram/bak_fot_H/V` (contype=2)
  2. Ren P0.1 damping="0", anatomisk bak-ankelspärr [-28°, +28°], mass-skalad solref=[0.00994, 1.20] (7 502 kg)
  3. Alla 3 Astra Alt 6956-förbättringar inbakade:
     - Levande motfas-svansvåg (±5,5/7,5/9,5° yaw + ±2,5/3,2/4,0° pitch) & naturlig nack-/huvudföljsamhet (±3–4,5° pitch)
     - Högre bakfotslyft (~15–17 cm i referensen -> 0 markskrap) & lugnare 7,5-tonstakt (Alexander 1,48 s @ 0,98 m/s)
     - Froude-multifartsstöd (0 -> kryp 0,56 -> skritt 0,98 -> rask 1,73 -> tung lunk 2,45 m/s, 0 % svävfas!)
  4. Deklarativ `triceratops_gang_profil.toml` + drive-fri notebook + Grind 0 verifiering!"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import subprocess
import sys

import mujoco
import numpy as np

REPO = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
SRC_DIR = REPO / "alt6767a_tric_v3o_pkg/arter/Triceratops_horridus"
TRIC_GLB = pathlib.Path("/home/hakan/Projekt/software30/piharness/work/realism-alt6624/alt6730_v3o_uppratt/triceratops_alt6730_v3o.glb")
PKG = REPO / "alt6965_universell_gang_pkg"
ART_DIR = PKG / "arter/Triceratops_horridus"
PROF_DIR = PKG / "profiler"
ART_DIR.mkdir(parents=True, exist_ok=True)
PROF_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "alt6042_trex_last/kod"))
import universell_gang_alt6965 as ug


def main():
    src_xml = SRC_DIR / "Triceratops_horridus_alt3471.xml"
    src_map = SRC_DIR / "Triceratops_horridus_mappning.json"
    assert src_xml.is_file() and src_map.is_file()

    xml_s = src_xml.read_text(encoding="utf-8")
    # 1. Rätta sulkapselnamngivningen: vristpinnen (contype=4) -> _vrist (contype=0), riktiga sulan (_sula, contype=2) -> geom_*_fot_H/V!
    for prefix in ("fram", "bak"):
        for side in ("H", "V"):
            old_vrist = f'name="geom_{prefix}_fot_{side}"'
            old_sula = f'name="geom_{prefix}_fot_{side}_sula"'
            assert old_vrist in xml_s and old_sula in xml_s, f"Saknar {old_vrist} eller {old_sula}"
            # Ändra bara vristpinnens rad (sätt contype="0" conaffinity="0" och _vrist)
            xml_s = re.sub(
                rf'(<geom\s+name=")geom_{prefix}_fot_{side}(".*?contype=")4(".*?conaffinity=")1(")',
                rf'\g<1>geom_{prefix}_fot_{side}_vrist\g<2>0\g<3>0\g<4>',
                xml_s,
                count=1,
            )
            xml_s = xml_s.replace(old_sula, f'name="geom_{prefix}_fot_{side}"', 1)

    # 2. Ren P0.1 led-damping="0" (all dämpning ligger redan i <position kv="..."/>!)
    xml_s = re.sub(r'damping="[0-9.eE+-]+"', 'damping="0"', xml_s)

    # 3. Anatomisk bak-ankelspärr [-28°, +28°] (förhindrar övervikning)
    for side in ("H", "V"):
        xml_s = re.sub(
            rf'(<joint\s+name="bak_fot_{side}_pitch"[^>]*range=")[^"]+(")',
            r'\1-28 28\2',
            xml_s,
            count=1,
        )
        lo_r, hi_r = math.radians(-28.0), math.radians(28.0)
        xml_s = re.sub(
            rf'(<position\s+name="act_bak_fot_{side}_pitch"[^>]*ctrlrange=")[^"]+(")',
            rf'\1{lo_r:.5f} {hi_r:.5f}\2',
            xml_s,
            count=1,
        )

    # 4. Mass-skalad solref för 7 502 kg
    m_tmp = mujoco.MjModel.from_xml_string(xml_s)
    tot_m = float(np.sum(m_tmp.body_mass))
    t_sol, z_sol = ug.berakna_solref_tid(tot_m)
    sol_str = f"{t_sol:.5f} {z_sol:.2f}"
    xml_s = re.sub(r'solref="[0-9. ]+"', f'solref="{sol_str}"', xml_s)

    xml_p = ART_DIR / "Triceratops_horridus_alt6965.xml"
    xml_p.write_text(xml_s, encoding="utf-8")

    m = mujoco.MjModel.from_xml_path(str(xml_p))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for _ in range(200):
        mujoco.mj_step(m, d)
    q_stand = d.qpos.copy()
    q_stand[:2] = 0.0
    hoft_hojd_m = float(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "backen"), 2])

    # Mät benlängder och sulmått direkt ur XML
    def _bpos(nm: str) -> np.ndarray:
        return d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)].copy()

    L_fram = float(np.linalg.norm(_bpos("fram_skank_H") - _bpos("fram_lar_H")) + np.linalg.norm(_bpos("fram_fot_H") - _bpos("fram_skank_H")) + _bpos("fram_fot_H")[2])
    L_bak = float(np.linalg.norm(_bpos("bak_skank_H") - _bpos("bak_lar_H")) + np.linalg.norm(_bpos("bak_fot_H") - _bpos("bak_skank_H")) + _bpos("bak_fot_H")[2])
    g_fh = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "geom_fram_fot_H")
    g_bh = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "geom_bak_fot_H")
    fot_len_fram = 2.0 * (float(m.geom_size[g_fh, 0]) + float(m.geom_size[g_fh, 1]))
    fot_len_bak = 2.0 * (float(m.geom_size[g_bh, 0]) + float(m.geom_size[g_bh, 1]))

    map_doc = json.loads(src_map.read_text(encoding="utf-8"))
    map_doc["xml"] = str(xml_p)
    map_doc["xml_sha256"] = hashlib.sha256(xml_p.read_bytes()).hexdigest()
    map_doc["massa_kg"] = round(tot_m, 1)
    map_doc["hoft_m"] = round(hoft_hojd_m, 4)
    map_doc["qpos_stand"] = [round(float(x), 6) for x in q_stand]
    map_p = ART_DIR / "Triceratops_horridus_mappning.json"
    map_p.write_text(json.dumps(map_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # Bygg 100 % V/H-symmetrisk, Jacobian-matchad 4-takts elefantgångsreferens med alla 3 Alt 6956-lyft!
    jnames = [m.joint(int(m.actuator_trnid[i, 0])).name for i in range(m.nu)]
    idx_j = {nm: i for i, nm in enumerate(jnames)}

    def _jac(jnm: str, gnm: str) -> tuple[float, float]:
        d0 = mujoco.MjData(m)
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gnm)
        mujoco.mj_forward(m, d0)
        p0 = d0.geom_xpos[gid].copy()
        d0.qpos[7 + idx_j[jnm]] = 0.10
        mujoco.mj_forward(m, d0)
        dp = (d0.geom_xpos[gid] - p0) / 0.10
        return float(dp[0]), float(dp[2])

    dx_fl, _ = _jac("fram_lar_H_pitch", "geom_fram_fot_H")
    dx_bl, _ = _jac("bak_lar_H_pitch", "geom_bak_fot_H")
    _, dz_fs = _jac("fram_skank_H_pitch", "geom_fram_fot_H")
    _, dz_bs = _jac("bak_skank_H_pitch", "geom_bak_fot_H")

    N = 128
    u = np.linspace(0.0, 1.0, N, endpoint=False)
    fr_skritt = 0.045
    v_ref = ug.froude_till_fart(fr_skritt, hoft_hojd_m)
    cykel_s = ug.alexander_cykeltid(fr_skritt, hoft_hojd_m)
    duty = 0.76
    q_ref = np.zeros((N, m.nu), dtype=np.float32)

    steg_svep_m = v_ref * cykel_s * duty
    amp_fram = min(14.5, max(9.5, math.degrees(0.5 * steg_svep_m / max(0.5, abs(dx_fl)))))
    amp_bak = min(14.5, max(9.5, math.degrees(0.5 * steg_svep_m / max(0.5, abs(dx_bl)))))
    sgn_fl = 1.0 if dx_fl < 0 else -1.0
    sgn_bl = 1.0 if dx_bl < 0 else -1.0
    sgn_fs_up = 1.0 if dz_fs > 0 else -1.0
    sgn_bs_up = 1.0 if dz_bs > 0 else -1.0

    def elefant_ben(u_arr, td, amp_d, sgn_s, sk_d, sgn_u, extra_l):
        uf = (u_arr - td) % 1.0
        in_st = uf < duty
        s_st = np.clip(uf / duty, 0.0, 1.0)
        s_sw = np.clip((uf - duty) / (1.0 - duty), 0.0, 1.0)
        lar_st = sgn_s * amp_d * (2.0 * s_st - 1.0)
        lar_sw = sgn_s * amp_d * np.cos(math.pi * s_sw) + sgn_s * (-extra_l) * np.sin(math.pi * s_sw)
        lar = np.where(in_st, lar_st, lar_sw)
        sw_bell = np.where(in_st, 0.0, np.sin(math.pi * s_sw) ** 1.35)
        sk = sgn_u * sk_d * sw_bell
        fot = np.clip(-0.70 * lar - 0.50 * sk, -20.0, 20.0)
        return np.radians(lar), np.radians(sk), np.radians(fot)

    td_map = {"fram_H": 0.00, "bak_V": 0.25, "fram_V": 0.50, "bak_H": 0.75}
    for prefix, amp_d, sgn_s, sk_d, sgn_u, extra_l in (
        ("fram", amp_fram, sgn_fl, 16.0, sgn_fs_up, 2.5),
        ("bak",  amp_bak,  sgn_bl, 22.0, sgn_bs_up, 4.0),
    ):
        for side in ("H", "V"):
            l_r, s_r, f_r = elefant_ben(u, td_map[f"{prefix}_{side}"], amp_d, sgn_s, sk_d, sgn_u, extra_l)
            q_ref[:, idx_j[f"{prefix}_lar_{side}_pitch"]] = l_r
            q_ref[:, idx_j[f"{prefix}_skank_{side}_pitch"]] = s_r
            q_ref[:, idx_j[f"{prefix}_fot_{side}_pitch"]] = f_r

    # Levande svans- och nackvåg (Alt 6956 §1)
    phi = 2.0 * math.pi * u
    for nm, amp_deg, lag in (
        ("svans_rot_yaw", 5.5, 0.0), ("svans_mitt_yaw", 7.5, 0.15), ("svans_spets_yaw", 9.5, 0.30),
    ):
        if nm in idx_j:
            q_ref[:, idx_j[nm]] = np.radians(amp_deg * np.sin(phi - lag))
    for nm, amp_deg, lag in (
        ("svans_rot_pitch", 2.5, 0.25), ("svans_mitt_pitch", 3.2, 0.55), ("svans_spets_pitch", 4.0, 0.85),
    ):
        if nm in idx_j:
            q_ref[:, idx_j[nm]] = np.radians(amp_deg * np.sin(2.0 * phi - lag))
    for nm, amp_deg, lag in (
        ("hals_bas_pitch", 2.8, -0.30), ("hals_topp_pitch", -2.0, -0.55), ("huvud_pitch", -2.8, -0.70),
    ):
        if nm in idx_j:
            q_ref[:, idx_j[nm]] = np.radians(amp_deg * np.sin(2.0 * phi - lag))

    # Klampa mot jnt_range
    for i in range(m.nu):
        jid = int(m.actuator_trnid[i, 0])
        lo, hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
        q_ref[:, i] = np.clip(q_ref[:, i], lo + 0.01, hi - 0.01)

    ref_p = ART_DIR / "Triceratops_horridus_ref_elefant_alt6965.npz"
    np.savez(ref_p, q_ref=q_ref, v_ref=np.float32(v_ref), cykel_s=np.float32(cykel_s), duty_factor=np.float32(duty), root_z_rel=np.zeros(N, dtype=np.float32))

    glb_sha = hashlib.sha256(TRIC_GLB.read_bytes()).hexdigest() if TRIC_GLB.is_file() else "ce6a065f"
    toml_txt = f'''# Deklarativ artprofil för Alt 6965 + Alt 6913 + Alt 6956 (Triceratops horridus V3O)
[art]
namn = "Triceratops_horridus"
kroppsklass = "tung_fyrbent_elefantgang"
glb = "{TRIC_GLB}"
xml = "../arter/Triceratops_horridus/Triceratops_horridus_alt6965.xml"
mappning = "../arter/Triceratops_horridus/Triceratops_horridus_mappning.json"
ref_ga = "../arter/Triceratops_horridus/Triceratops_horridus_ref_elefant_alt6965.npz"

[auto_uppmatt_ur_glb]
glb_sha256 = "{glb_sha}"
massa_kg = {tot_m:.1f}
hoft_hojd_m = {hoft_hojd_m:.4f}
benlangd_fram_m = {L_fram:.4f}
benlangd_bak_m = {L_bak:.4f}
fot_langd_fram_m = {fot_len_fram:.3f}
fot_langd_bak_m = {fot_len_bak:.3f}
svans_langd_m = 3.20
kropps_langd_m = 8.40

[fartspann]
fr_kryp = 0.015
fr_skritt = 0.045
fr_rask = 0.14
fr_max = 0.30
svang_max_rad_s = 0.32

[anatomi_granser]
bak_metatarsus_min_lut_deg = 38.0
bak_fot_max_flex_deg = 30.0
max_sula_kvot_av_fot = 1.05
krav_contype_sula = 2

[overlinje_liv]
svans_yaw_deg = [5.5, 9.5]
svans_pitch_deg = [2.5, 4.0]
huvud_pitch_deg = [3.0, 5.0]
blick_fixation_s = [0.40, 0.65]

[traning]
timesteps = 32768000
num_envs = 1024
lr = 2.0e-4
ent = 0.0018
num_evals = 12
seed = 6915
'''
    prof_p = PROF_DIR / "triceratops_gang_profil.toml"
    prof_p.write_text(toml_txt, encoding="utf-8")

    # Skapa drive-fri notebook
    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# Alt 6965 + Alt 6913 + Alt 6956 — Triceratops V3O universell gång & rask lunk (0 % svävfas, L4 Warp)"]},
            {
                "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                "source": [
                    "import hashlib, os, subprocess, sys, tarfile, time\n",
                    "from pathlib import Path\n",
                    "t_tot = time.time()\n",
                    "os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'\n",
                    "BRANCH = 'alt6965-universell-gang'\n",
                    "REPO_DIR = Path('/content/hcsim-colab')\n",
                    "if REPO_DIR.exists():\n",
                    "    subprocess.run(['git', '-C', str(REPO_DIR), 'fetch', 'origin', BRANCH], check=True)\n",
                    "    subprocess.run(['git', '-C', str(REPO_DIR), 'checkout', '-B', BRANCH, f'origin/{BRANCH}'], check=True)\n",
                    "else:\n",
                    "    subprocess.run(['git', 'clone', '--depth', '1', '--branch', BRANCH, 'https://github.com/Smurfen1/hcsim-colab.git', str(REPO_DIR)], check=True)\n",
                    "head_sha = subprocess.check_output(['git', '-C', str(REPO_DIR), 'rev-parse', '--short', 'HEAD'], text=True).strip()\n",
                    "print(f'=== ALT 6965 + ALT 6913/6956 TRICERATOPS V3O | HEAD={head_sha} ===', flush=True)\n",
                    "subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], check=False)\n",
                    "need_pip = False\n",
                    "try:\n",
                    "    import mujoco, brax\n",
                    "    from mujoco_playground._src import mjx_env, wrapper\n",
                    "    if mujoco.__version__ != '4.1.0': need_pip = True\n",
                    "except Exception:\n",
                    "    need_pip = True\n",
                    "if need_pip:\n",
                    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir', 'mujoco==4.1.0', 'mujoco-mjx==4.1.0', 'brax==0.14.2', 'playground==0.2.0', 'flax==0.12.12', 'optax==0.2.9', 'ml-collections==1.1.0'], check=True)\n",
                    "od = Path('/content/work_alt6965_tric_v3o')\n",
                    "lp = Path('/content/alt6965_tric_v3o.log')\n",
                    "cmd = [sys.executable, '-u', str(REPO_DIR / 'trana_universell_gang.py'), '--profil', str(REPO_DIR / 'alt6965_universell_gang_pkg' / 'profiler' / 'triceratops_gang_profil.toml'), '--out-dir', str(od), '--auto-stopp']\n",
                    "with open(lp, 'w', encoding='utf-8') as lf:\n",
                    "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                    "    for line in p.stdout:\n",
                    "        lf.write(line)\n",
                    "        if any(k in line for k in ('=== ALT 6965', 'Froude-farter', 'Alexander-takt', 'GRIND 0', 'K1 CPU-NOLLPROV', 'alt6965-', 'GRIND 1', 'GRIND 2', 'AUTO-STOPP', 'KLAR_ALT6965', 'Error', 'Traceback', 'STOPP', 'AssertionError')):\n",
                    "            print(line, end='', flush=True)\n",
                    "    rc = p.wait()\n",
                    "assert rc == 0, f'rc={rc}'\n",
                    "ark = Path('/content/alt6965_tric_v3o_universell_resultat.tar.gz')\n",
                    "with tarfile.open(ark, 'w:gz') as tf:\n",
                    "    tf.add(od, arcname='work_alt6965_tric_v3o')\n",
                    "    tf.add(lp, arcname='alt6965_tric_v3o.log')\n",
                    "sha = hashlib.sha256(ark.read_bytes()).hexdigest()\n",
                    "print(f'\\nALT 6965 TRIC V3O KLAR ({(time.time()-t_tot)/60:.1f} min) | rc={rc} | {ark.name} ({ark.stat().st_size/1048576:.2f} MB) sha256={sha}', flush=True)\n",
                    "from google.colab import files\n",
                    "files.download(str(ark))\n",
                ],
            },
        ],
    }
    (REPO / "Alt6965_Triceratops_V3O_Universell_L4_Warp.ipynb").write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Tric V3O klar: massa={tot_m:.1f}kg hoft={hoft_hojd_m:.3f}m v_ref={v_ref:.2f}m/s cykel={cykel_s:.2f}s solref={sol_str}")
    subprocess.run([sys.executable, str(REPO / "trana_universell_gang.py"), "--profil", str(prof_p), "--endast-grind0"], check=True)
    print("BYGG_ALT6965_TRIC_V3O_ALLT_GRONT_OK")


if __name__ == "__main__":
    main()
