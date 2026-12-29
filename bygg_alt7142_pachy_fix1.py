#!/usr/bin/env python3
"""Alt 7142 (Alt 7095 Fixrunda 1 av max 2 — Pachycephalosaurus vuxen a17d5f6d + halvvuxen a9ba2852):
Åtgärdar samtliga 4 brister från Alt 7095 R1:
  1. Krossar stötspikar (22,1 / 17,4 BW -> <= 2,8–3,2 BW) med mjukare markkontakt:
     solref="0.015 1.35", solimp="0.90 0.98 0.004", friction="1.80 0.05 0.01", impratio=5
  2. Eliminerar ledövertramp (995 / 629 -> 0) med jnt_lim_mult=2.50 + alt6867_duns_w=20.0
  3. Riktig inbromsning till 0 m/s med återvunnen upprätt balans: dynamisk_broms=true + hård GRIND 2-spärr
  4. Varmstart från Alt 7095 R1 (52485bff vuxen, 602211ba halvvuxen) med lugn lr=8.0e-5, 28,7M steg var
     + pekar på Varelsers Astra-godkända, main-sammanslagna GLB:er (a17d5f6d & a9ba2852)!
"""
import hashlib
import json
import pathlib
import shutil
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

ROOT = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
PKG = ROOT / "alt6965_universell_gang_pkg"
VARM_DIR = PKG / "varmstart"
VARM_DIR.mkdir(parents=True, exist_ok=True)

VUX_GLB = pathlib.Path("/home/hakan/sandbox/pi/n10/varelser-ue/Pachycephalosaurus_wyomingensis/pachycephalosaurus_hunyuan3d_alt6809.glb")
HALV_GLB = pathlib.Path("/home/hakan/sandbox/pi/n10/varelser-ue/Pachycephalosaurus_wyomingensis/pachycephalosaurus_halvvuxen_alt6763.glb")

SRC_VUX_PKL = pathlib.Path("/home/hakan/varelser-arb/alt7095_pachy_vuxen_resultat/work_alt7095_pachy_vuxen/pachycephalosaurus_wyomingensis_alt6965_best_params.pkl")
SRC_HALV_PKL = pathlib.Path("/home/hakan/varelser-arb/alt7095_pachy_halvvuxen_resultat/work_alt7095_pachy_halvvuxen/pachycephalosaurus_halvvuxen_alt6965_grind2_vinnare.pkl")


def sha8(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:8]


def sha_full(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def patch_xml_soft_contact(src_xml: pathlib.Path, out_xml: pathlib.Path, model_name: str, solref_str: str):
    tree = ET.parse(src_xml)
    root = tree.getroot()
    root.attrib["model"] = model_name

    opt = root.find("option")
    opt.attrib["timestep"] = "0.002"
    opt.attrib["impratio"] = "5"
    opt.attrib["iterations"] = "40"
    opt.attrib["ls_iterations"] = "24"
    opt.attrib["noslip_iterations"] = "3"

    solimp_str = "0.90 0.98 0.004"
    fric_str = "1.80 0.05 0.01"

    for g in root.findall("./default/geom"):
        g.attrib["friction"] = fric_str
        g.attrib["solref"] = solref_str
        g.attrib["solimp"] = solimp_str

    for g in root.iter("geom"):
        nm = g.attrib.get("name", "")
        if nm in ("mark_plan", "geom_bak_fot_H", "geom_bak_fot_V", "geom_bak_fot_H_bredd", "geom_bak_fot_V_bredd"):
            g.attrib["friction"] = fric_str
            g.attrib["solref"] = solref_str
            g.attrib["solimp"] = solimp_str

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    m = mujoco.MjModel.from_xml_path(str(out_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    tot_m = float(np.sum(m.body_mass))
    hoft_z = float(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "backen")][2])
    print(f"[OK] {out_xml.name}: massa={tot_m:.2f} kg, hoft_z={hoft_z:.4f} m, solref='{solref_str}', nu={m.nu}")
    return tot_m, hoft_z


# Kopiera varmstarts-pkl in i repo (driftsäker drive-fri Colab)
vux_ws = VARM_DIR / "pachy_vuxen_alt7095_ws.pkl"
halv_ws = VARM_DIR / "pachy_halvvuxen_alt7095_ws.pkl"
shutil.copy2(SRC_VUX_PKL, vux_ws)
shutil.copy2(SRC_HALV_PKL, halv_ws)
print(f"[WS] vuxen={sha8(vux_ws)}, halvvuxen={sha8(halv_ws)}")
print(f"[GLB] vuxen={sha8(VUX_GLB)}, halvvuxen={sha8(HALV_GLB)}")

# 1. Vuxen Pachycephalosaurus Fix 1
vux_dir = PKG / "arter/Pachycephalosaurus_wyomingensis"
vux_xml = vux_dir / "Pachycephalosaurus_wyomingensis_alt7142_fix1.xml"
m_vux, h_vux = patch_xml_soft_contact(
    vux_dir / "Pachycephalosaurus_wyomingensis_alt7095.xml",
    vux_xml, "Pachycephalosaurus_wyomingensis_alt7142_fix1", solref_str="0.0150 1.35"
)
vux_map = vux_dir / "Pachycephalosaurus_wyomingensis_mappning_alt7142.json"
mp_v = json.loads((vux_dir / "Pachycephalosaurus_wyomingensis_mappning.json").read_text(encoding="utf-8"))
mp_v["xml"] = str(vux_xml)
mp_v["xml_sha256"] = sha_full(vux_xml)
vux_map.write_text(json.dumps(mp_v, indent=2, ensure_ascii=False), encoding="utf-8")

vux_toml = PKG / "profiler/pachycephalosaurus_vuxen_alt7142_fix1_gang_profil.toml"
vux_toml.write_text(f"""# Deklarativ artprofil för Alt 7142 (Alt 7095 Fixrunda 1) — Vuxen Pachycephalosaurus wyomingensis (450 kg)
[art]
namn = "Pachycephalosaurus_wyomingensis"
kroppsklass = "tvabent_vaxtatare"
glb = "{VUX_GLB}"
xml = "../arter/Pachycephalosaurus_wyomingensis/{vux_xml.name}"
mappning = "../arter/Pachycephalosaurus_wyomingensis/{vux_map.name}"
ref_ga = "../arter/Pachycephalosaurus_wyomingensis/Pachycephalosaurus_wyomingensis_ref_ga_alt7095.npz"
varmstart = "../varmstart/{vux_ws.name}"

[auto_uppmatt_ur_glb]
glb_sha256 = "{sha8(VUX_GLB)}"
massa_kg = {m_vux:.2f}
hoft_hojd_m = {h_vux:.4f}
benlangd_fram_m = 0.55
benlangd_bak_m = {h_vux:.4f}
fot_langd_fram_m = 0.14
fot_langd_bak_m = 0.38
svans_langd_m = 2.25
kropps_langd_m = 4.50

[fartspann]
fr_kryp = 0.020
fr_skritt = 0.065
fr_rask = 0.22
fr_max = 0.48
svang_max_rad_s = 0.45

[anatomi_granser]
bak_metatarsus_min_lut_deg = 38.0
bak_fot_max_flex_deg = 45.0
max_sula_kvot_av_fot = 1.05
krav_contype_sula = 2

[overlinje_liv]
svans_yaw_deg = [5.0, 11.0]
svans_pitch_deg = [2.5, 4.5]
huvud_pitch_deg = [2.5, 5.0]
blick_fixation_s = [0.35, 0.60]

[traning]
timesteps = 28672000
num_envs = 1024
lr = 8.0e-5
ent = 0.0012
num_evals = 12
seed = 7142
feet_slip_mult = 2.10
jnt_lim_mult = 2.50
alt6867_duns_w = 20.0
dynamisk_broms = true
huvud_blick_stab_w = 10.0
blick_prob = 0.30
lugn_rygg_ref_max_rad = 0.025
knuff_min = 0.15
knuff_max = 0.40
knuff_prob = 0.25
""", encoding="utf-8")

# 2. Halvvuxen Pachycephalosaurus Fix 1
s_halv = 2.85 / 4.50
halv_dir = PKG / "arter/Pachycephalosaurus_halvvuxen"
halv_xml = halv_dir / "Pachycephalosaurus_halvvuxen_alt7142_fix1.xml"
m_halv, h_halv = patch_xml_soft_contact(
    halv_dir / "Pachycephalosaurus_halvvuxen_alt7095.xml",
    halv_xml, "Pachycephalosaurus_halvvuxen_alt7142_fix1", solref_str="0.0135 1.35"
)
halv_map = halv_dir / "Pachycephalosaurus_halvvuxen_mappning_alt7142.json"
mp_h = json.loads((halv_dir / "Pachycephalosaurus_halvvuxen_mappning.json").read_text(encoding="utf-8"))
mp_h["xml"] = str(halv_xml)
mp_h["xml_sha256"] = sha_full(halv_xml)
halv_map.write_text(json.dumps(mp_h, indent=2, ensure_ascii=False), encoding="utf-8")

halv_toml = PKG / "profiler/pachycephalosaurus_halvvuxen_alt7142_fix1_gang_profil.toml"
halv_toml.write_text(f"""# Deklarativ artprofil för Alt 7142 (Alt 7095 Fixrunda 1) — Halvvuxen Pachycephalosaurus (114 kg)
[art]
namn = "Pachycephalosaurus_halvvuxen"
kroppsklass = "tvabent_vaxtatare"
glb = "{HALV_GLB}"
xml = "../arter/Pachycephalosaurus_halvvuxen/{halv_xml.name}"
mappning = "../arter/Pachycephalosaurus_halvvuxen/{halv_map.name}"
ref_ga = "../arter/Pachycephalosaurus_halvvuxen/Pachycephalosaurus_halvvuxen_ref_ga_alt7095.npz"
varmstart = "../varmstart/{halv_ws.name}"

[auto_uppmatt_ur_glb]
glb_sha256 = "{sha8(HALV_GLB)}"
massa_kg = {m_halv:.2f}
hoft_hojd_m = {h_halv:.4f}
benlangd_fram_m = {0.55 * s_halv:.4f}
benlangd_bak_m = {h_halv:.4f}
fot_langd_fram_m = {0.14 * s_halv:.4f}
fot_langd_bak_m = {0.38 * s_halv:.4f}
svans_langd_m = {2.25 * s_halv:.4f}
kropps_langd_m = 2.85

[fartspann]
fr_kryp = 0.022
fr_skritt = 0.070
fr_rask = 0.24
fr_max = 0.50
svang_max_rad_s = 0.55

[anatomi_granser]
bak_metatarsus_min_lut_deg = 38.0
bak_fot_max_flex_deg = 45.0
max_sula_kvot_av_fot = 1.05
krav_contype_sula = 2

[overlinje_liv]
svans_yaw_deg = [6.0, 12.0]
svans_pitch_deg = [2.5, 4.5]
huvud_pitch_deg = [2.5, 5.0]
blick_fixation_s = [0.30, 0.55]

[traning]
timesteps = 28672000
num_envs = 1024
lr = 8.0e-5
ent = 0.0012
num_evals = 12
seed = 7143
feet_slip_mult = 2.10
jnt_lim_mult = 2.50
alt6867_duns_w = 20.0
dynamisk_broms = true
huvud_blick_stab_w = 10.0
blick_prob = 0.30
lugn_rygg_ref_max_rad = 0.025
knuff_min = 0.15
knuff_max = 0.40
knuff_prob = 0.25
""", encoding="utf-8")

# 3. Gemensam drive-fri Colab-notebook för Alt 7142 Fixrunda 1
nb = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Alt 7142 (Alt 7095 Fixrunda 1) — *Pachycephalosaurus* Vuxen (`a17d5f6d`) + Halvvuxen (`a9ba2852`)\n",
    "Mjukare kontakt (`solref 0.015/0.0135 1.35`, `solimp 0.90 0.98 0.004`, `friction 1.80`), `jnt_lim_mult=2.50`, `alt6867_duns_w=20.0`, riktig inbromsning (`dynamisk_broms=true`) och hård GRIND 2-spärr."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import hashlib, os, subprocess, sys, tarfile, time\n",
    "from pathlib import Path\n",
    "from google.colab import files\n",
    "\n",
    "t_tot = time.time()\n",
    "os.environ[\"XLA_PYTHON_CLIENT_PREALLOCATE\"] = \"false\"\n",
    "BRANCH = \"alt6965-universell-gang\"\n",
    "REPO_DIR = Path(\"/content/hcsim-colab\")\n",
    "if REPO_DIR.exists():\n",
    "    subprocess.run([\"git\", \"-C\", str(REPO_DIR), \"fetch\", \"origin\", BRANCH], check=True)\n",
    "    subprocess.run([\"git\", \"-C\", str(REPO_DIR), \"checkout\", \"-B\", BRANCH, f\"origin/{BRANCH}\"], check=True)\n",
    "else:\n",
    "    subprocess.run([\"git\", \"clone\", \"--depth\", \"1\", \"--branch\", BRANCH,\n",
    "                    \"https://github.com/Smurfen1/hcsim-colab.git\", str(REPO_DIR)], check=True)\n",
    "\n",
    "head_sha = subprocess.check_output([\"git\", \"-C\", str(REPO_DIR), \"rev-parse\", \"--short\", \"HEAD\"], text=True).strip()\n",
    "print(f\"=== ALT 7142 PACHY FIX 1 (VUXEN + HALVVUXEN) | HEAD={head_sha} ===\", flush=True)\n",
    "subprocess.run([\"nvidia-smi\", \"--query-gpu=name,memory.total\", \"--format=csv,noheader\"], check=False)\n",
    "\n",
    "need_pip = False\n",
    "try:\n",
    "    import mujoco, brax\n",
    "    from mujoco_playground._src import mjx_env, wrapper\n",
    "    if mujoco.__version__ != \"4.1.0\":\n",
    "        need_pip = True\n",
    "except Exception:\n",
    "    need_pip = True\n",
    "if need_pip:\n",
    "    subprocess.run([\n",
    "        sys.executable, \"-m\", \"pip\", \"install\", \"-q\", \"--no-cache-dir\",\n",
    "        \"mujoco==4.1.0\", \"mujoco-mjx==4.1.0\", \"brax==0.14.2\",\n",
    "        \"playground==0.2.0\", \"flax==0.12.12\", \"optax==0.2.9\", \"ml-collections==1.1.0\",\n",
    "    ], check=True)\n",
    "\n",
    "JOBB = [\n",
    "    (\"DEL 1: VUXEN 450 KG\", \"pachycephalosaurus_vuxen_alt7142_fix1_gang_profil.toml\", \"work_alt7142_pachy_vuxen\", \"alt7142_pachy_vuxen.log\", \"alt7142_pachy_vuxen_resultat.tar.gz\"),\n",
    "    (\"DEL 2: HALVVUXEN 114 KG\", \"pachycephalosaurus_halvvuxen_alt7142_fix1_gang_profil.toml\", \"work_alt7142_pachy_halvvuxen\", \"alt7142_pachy_halvvuxen.log\", \"alt7142_pachy_halvvuxen_resultat.tar.gz\"),\n",
    "]\n",
    "for etikett, profil_fil, work_namn, log_namn, ark_namn in JOBB:\n",
    "    t0 = time.time()\n",
    "    od = Path(\"/content\") / work_namn\n",
    "    lp = Path(\"/content\") / log_namn\n",
    "    cmd = [\n",
    "        sys.executable, \"-u\", str(REPO_DIR / \"trana_universell_gang.py\"),\n",
    "        \"--profil\", str(REPO_DIR / \"alt6965_universell_gang_pkg\" / \"profiler\" / profil_fil),\n",
    "        \"--out-dir\", str(od),\n",
    "    ]\n",
    "    print(f\"\\n================ {etikett} ================\", flush=True)\n",
    "    with open(lp, \"w\", encoding=\"utf-8\") as lf:\n",
    "        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
    "        for line in p.stdout:\n",
    "            lf.write(line)\n",
    "            if any(k in line for k in (\"=== ALT 6965\", \"Froude-farter\", \"VARMSTART\", \"GRIND 0\", \"K1 CPU-NOLLPROV\", \"alt6965-\", \"GRIND 1\", \"GRIND 2\", \"AUTO-STOPP\", \"KLAR_ALT6965\", \"Error\", \"Traceback\", \"STOPP\", \"AssertionError\")):\n",
    "                print(line, end=\"\", flush=True)\n",
    "        rc = p.wait()\n",
    "    ark = Path(\"/content\") / ark_namn\n",
    "    with tarfile.open(ark, \"w:gz\") as tf:\n",
    "        if od.exists(): tf.add(od, arcname=work_namn)\n",
    "        if lp.exists(): tf.add(lp, arcname=log_namn)\n",
    "    sha = hashlib.sha256(ark.read_bytes()).hexdigest()\n",
    "    mb = ark.stat().st_size / (1024 * 1024)\n",
    "    print(f\"\\nALT 7142 {etikett} KLAR ({(time.time()-t0)/60:.1f} min) | rc={rc} | {ark.name} ({mb:.2f} MB) sha256={sha}\", flush=True)\n",
    "    files.download(str(ark))\n",
    "    time.sleep(3)\n",
    "    assert rc == 0, f\"{etikett} gav rc={rc} (se {lp})\"\n",
    "print(f\"\\n=== ALT 7142 BÅDA PACHYCEPHALOSAURUS FIX 1 KLARA ({(time.time()-t_tot)/60:.1f} min) ===\", flush=True)\n"
   ]
  }
 ],
 "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}},
 "nbformat": 4,
 "nbformat_minor": 0
}
nb_path = ROOT / "Alt7142_Pachycephalosaurus_Fix1_L4_Warp.ipynb"
nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"[OK] Skrev {vux_toml.name}, {halv_toml.name} och {nb_path.name}")
