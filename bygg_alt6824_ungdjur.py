#!/usr/bin/env python3
"""Alt 6824 (Rorelser): Bygger drive-fritt Google Colab L4-träningspaket för hela uppväxtkedjan:
  - Pachycephalosaurus_wyomingensis_bebis (0,90 m, 5,5 kg — omträning med bevarad balanserad stand-pose)
  - 5 halvvuxna Big Five-ungdjur (Alt 6763 i sandbox/pi main 6c667d1b):
      1. Tyrannosaurus_rex_halvvuxen (5,80 m, 1 030 kg)
      2. Triceratops_horridus_halvvuxen (4,60 m, 1 190 kg — skalad från nya V3O med höga raka bakben)
      3. Edmontosaurus_halvvuxen (6,50 m, 1 680 kg)
      4. Ankylosaurus_magniventris_halvvuxen (3,80 m, 1 120 kg)
      5. Pachycephalosaurus_wyomingensis_halvvuxen (2,70 m, 97 kg)

Samtliga 6 modeller får:
  - Exakt Froude- & geometrisk fysikskalning (Regel 19) med bevarad balanserad vuxen stand-pose + ctrl_stand.
  - Håkans fasta standard för lugnt huvud, 50 Hz hals-PD med vertikal nickdämpning (kd_pitch=0,28, blend_pitch=0,88)
    och lugn ryggradsmall (HEAD bbe8bf50).
  - Full lokal verifiering före GitHub-push: MuJoCo 4.1.0 stand-balans (CoM i stödpolygonen), K1 CPU-nollprov,
    involutiv spegelsymmetri, alt6712_hals_stab giltig och JAX jit(reset)+jit(step) utan NaN.
  - Två parallella drive-fria L4-notebooks (Alt6824A tvåbenta + Alt6824B fyrbenta) på grenen alt6824-ungdjur.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import shutil
import sys
import xml.etree.ElementTree as ET

import jax
import mujoco
import numpy as np

REPO = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
GLB_ROOT = pathlib.Path("/home/hakan/sandbox/pi/n10/varelser-ue")
BRANCH = "alt6824-ungdjur"
sys.path.insert(0, str(REPO / "alt6042_trex_last/kod"))

import alt4759_art_miljo as am  # noqa: E402
import colab_trana_alt4890_trex_p0_omg2 as b2  # noqa: E402
import pilot_playground_alt3716 as pp  # noqa: E402


def skala_xml_froude(xml_in: pathlib.Path, s_L: float, s_M: float, namn_ny: str, sim_dt: float, hill_fac: float) -> str:
    """Exakt Froude- & geometrisk fysikskalning av en vuxen MuJoCo-XML (Regel 19)."""
    tree = ET.parse(str(xml_in))
    root = tree.getroot()
    root.set("model", namn_ny)
    opt = root.find("option")
    if opt is not None:
        opt.set("timestep", f"{sim_dt:.4f}")
    for df in root.findall(".//default/geom"):
        if "margin" in df.attrib:
            df.set("margin", f"{max(0.0003, float(df.get('margin')) * s_L):.5f}")

    def scl_vec(s: str, fac: float) -> str:
        return " ".join(f"{float(x) * fac:.6f}" for x in s.split())

    s_I = s_M * (s_L ** 2)
    s_kp = s_M * s_L * hill_fac
    s_kv = s_M * (s_L ** 1.5) * (0.92 * hill_fac + 0.08)

    for el in root.iter():
        tag = el.tag
        if tag == "body":
            if "pos" in el.attrib:
                el.set("pos", scl_vec(el.get("pos"), s_L))
        elif tag == "inertial":
            if "pos" in el.attrib:
                el.set("pos", scl_vec(el.get("pos"), s_L))
            if "mass" in el.attrib:
                el.set("mass", f"{max(0.005, float(el.get('mass')) * s_M):.6f}")
            for ia in ("fullinertia", "diaginertia"):
                if ia in el.attrib:
                    vals = [float(x) * s_I for x in el.get(ia).split()]
                    for k in range(min(3, len(vals))):
                        vals[k] = max(1e-5, vals[k])
                    el.set(ia, " ".join(f"{v:.7f}" for v in vals))
        elif tag == "geom":
            if el.get("type") == "plane":
                continue
            if "pos" in el.attrib:
                el.set("pos", scl_vec(el.get("pos"), s_L))
            if "fromto" in el.attrib:
                el.set("fromto", scl_vec(el.get("fromto"), s_L))
            if "size" in el.attrib:
                el.set("size", " ".join(f"{max(0.005, float(x) * s_L):.5f}" for x in el.get("size").split()))
            if "mass" in el.attrib:
                el.set("mass", f"{max(0.005, float(el.get('mass')) * s_M):.6f}")
        elif tag == "site":
            if "pos" in el.attrib:
                el.set("pos", scl_vec(el.get("pos"), s_L))
            if "size" in el.attrib:
                el.set("size", " ".join(f"{max(0.004, float(x) * s_L):.5f}" for x in el.get("size").split()))
        elif tag == "joint":
            if "pos" in el.attrib:
                el.set("pos", scl_vec(el.get("pos"), s_L))
            if "armature" in el.attrib:
                el.set("armature", f"{max(1e-4, float(el.get('armature')) * s_I):.6f}")
        elif tag == "position":
            if "kp" in el.attrib:
                el.set("kp", f"{max(0.5, float(el.get('kp')) * s_kp):.4f}")
            if "kv" in el.attrib:
                el.set("kv", f"{max(0.05, float(el.get('kv')) * s_kv):.4f}")
            if "forcerange" in el.attrib:
                lo, hi = [float(x) * s_kp for x in el.get("forcerange").split()]
                lo = min(-0.5, lo)
                hi = max(0.5, hi)
                el.set("forcerange", f"{lo:.4f} {hi:.4f}")

    for kf in list(root.findall("keyframe")):
        root.remove(kf)
    return ET.tostring(root, encoding="unicode")


def bygg_alt6824_paket():
    pkg_dir = REPO / "alt6824_ungdjur_pkg"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    # Exakta längder från Varelser Alt 6763 (main 6c667d1b, rapport_alt6763_big5_ungar_riggade.md)
    ungdjur = [
        # --- Grupp A: Tvåbenta ungdjur ---
        {
            "namn": "Pachycephalosaurus_wyomingensis_bebis",
            "grupp": "A",
            "ar_fyrbent": False,
            "src_dir": REPO / "alt6060_16arter_last/arter/Pachycephalosaurus_wyomingensis",
            "xml_in": "Pachycephalosaurus_wyomingensis_alt3471.xml",
            "map_in": "Pachycephalosaurus_wyomingensis_mappning.json",
            "ref_in": "Pachycephalosaurus_wyomingensis_ref_ga.npz",
            "glb": GLB_ROOT / "Pachycephalosaurus_wyomingensis/pachycephalosaurus_bebis_alt6763.glb",
            "L_vuxen": 4.50, "L_ung": 0.90, "massa_ung": 5.5, "hill_fac": 1.45,
            "v_min": 0.22, "v_max": 1.15, "v_rask": 0.92, "cmd_v_norm": 0.85,
            "knuff_eval_dv": 0.20, "sim_dt": 0.001, "solref_t": 0.004,
            "steg": 26214400,
        },
        {
            "namn": "Tyrannosaurus_rex_halvvuxen",
            "grupp": "A",
            "ar_fyrbent": False,
            "src_dir": REPO / "alt6042_trex_last/arter/Tyrannosaurus_rex",
            "xml_in": "Tyrannosaurus_rex_alt5847_p0.xml",
            "map_in": "Tyrannosaurus_rex_mappning.json",
            "ref_in": "Tyrannosaurus_rex_ref_ga_130_alt6303_kandidat.npz",
            "glb": GLB_ROOT / "Tyrannosaurus/trex_halvvuxen_alt6763.glb",
            "L_vuxen": 12.00, "L_ung": 5.80, "massa_ung": 1030.0, "hill_fac": 1.18,
            "v_min": 0.45, "v_max": 2.40, "v_rask": 1.95, "cmd_v_norm": 1.60,
            "knuff_eval_dv": 0.45, "sim_dt": 0.002, "solref_t": 0.006,
            "steg": 20971520,
        },
        {
            "namn": "Pachycephalosaurus_wyomingensis_halvvuxen",
            "grupp": "A",
            "ar_fyrbent": False,
            "src_dir": REPO / "alt6060_16arter_last/arter/Pachycephalosaurus_wyomingensis",
            "xml_in": "Pachycephalosaurus_wyomingensis_alt3471.xml",
            "map_in": "Pachycephalosaurus_wyomingensis_mappning.json",
            "ref_in": "Pachycephalosaurus_wyomingensis_ref_ga.npz",
            "glb": GLB_ROOT / "Pachycephalosaurus_wyomingensis/pachycephalosaurus_halvvuxen_alt6763.glb",
            "L_vuxen": 4.50, "L_ung": 2.70, "massa_ung": 97.0, "hill_fac": 1.18,
            "v_min": 0.45, "v_max": 2.15, "v_rask": 1.75, "cmd_v_norm": 1.50,
            "knuff_eval_dv": 0.40, "sim_dt": 0.002, "solref_t": 0.006,
            "steg": 20971520,
        },
        # --- Grupp B: Fyrbenta halvvuxna ---
        {
            "namn": "Triceratops_horridus_halvvuxen",
            "grupp": "B",
            "ar_fyrbent": True,
            "src_dir": REPO / "alt6767a_tric_v3o_pkg/arter/Triceratops_horridus",
            "xml_in": "Triceratops_horridus_alt3471.xml",
            "map_in": "Triceratops_horridus_mappning.json",
            "ref_in": "Triceratops_horridus_ref_ga.npz",
            "glb": GLB_ROOT / "Triceratops_horridus/triceratops_halvvuxen_alt6763.glb",
            "L_vuxen": 8.50, "L_ung": 4.60, "massa_ung": 1190.0, "hill_fac": 1.15,
            "v_min": 0.35, "v_max": 1.95, "v_rask": 1.60, "cmd_v_norm": 1.45,
            "knuff_eval_dv": 0.45, "sim_dt": 0.002, "solref_t": 0.006,
            "steg": 20971520,
        },
        {
            "namn": "Edmontosaurus_halvvuxen",
            "grupp": "B",
            "ar_fyrbent": True,
            "src_dir": REPO / "alt6529_edmo_toro_pkg/arter/Edmontosaurus",
            "xml_in": "Edmontosaurus_alt3471.xml",
            "map_in": "Edmontosaurus_mappning.json",
            "ref_in": "Edmontosaurus_ref_ga.npz",
            "glb": GLB_ROOT / "Edmontosaurus/edmontosaurus_halvvuxen_alt6763.glb",
            "L_vuxen": 12.00, "L_ung": 6.50, "massa_ung": 1680.0, "hill_fac": 1.15,
            "v_min": 0.35, "v_max": 2.05, "v_rask": 1.65, "cmd_v_norm": 1.50,
            "knuff_eval_dv": 0.45, "sim_dt": 0.002, "solref_t": 0.006,
            "steg": 20971520,
        },
        {
            "namn": "Ankylosaurus_magniventris_halvvuxen",
            "grupp": "B",
            "ar_fyrbent": True,
            "src_dir": REPO / "alt6060_16arter_last/arter/Ankylosaurus_magniventris",
            "xml_in": "Ankylosaurus_magniventris_alt3471.xml",
            "map_in": "Ankylosaurus_magniventris_mappning.json",
            "ref_in": "Ankylosaurus_magniventris_ref_ga.npz",
            "glb": GLB_ROOT / "Ankylosaurus_magniventris/ankylosaurus_halvvuxen_alt6763.glb",
            "L_vuxen": 7.00, "L_ung": 3.80, "massa_ung": 1120.0, "hill_fac": 1.15,
            "v_min": 0.25, "v_max": 1.35, "v_rask": 1.10, "cmd_v_norm": 1.10,
            "knuff_eval_dv": 0.40, "sim_dt": 0.002, "solref_t": 0.006,
            "steg": 20971520,
        },
    ]

    spec_all = {}
    for u in ungdjur:
        namn = u["namn"]
        assert u["glb"].is_file(), f"Saknar GLB: {u['glb']}"
        glb_sha = hashlib.sha256(u["glb"].read_bytes()).hexdigest()
        s_L = u["L_ung"] / u["L_vuxen"]
        map_orig = json.loads((u["src_dir"] / u["map_in"]).read_text(encoding="utf-8"))
        m_vux = mujoco.MjModel.from_xml_path(str(u["src_dir"] / u["xml_in"]))
        m_vuxen_kg = float(np.sum(m_vux.body_mass))
        s_M = u["massa_ung"] / m_vuxen_kg
        sim_dt = float(u["sim_dt"])

        # Läs vuxen stand-keyframe så vi bevarar exakt tyngdpunktsbalans & ctrl_stand (löser Pachy-bebis tippning!)
        qp_vux = np.array(m_vux.key_qpos[0], dtype=np.float64)
        ct_vux = np.array(m_vux.key_ctrl[0], dtype=np.float64)

        xml_str = skala_xml_froude(
            u["src_dir"] / u["xml_in"], s_L, s_M, f"{namn}_alt6824", sim_dt, u["hill_fac"]
        )
        m = mujoco.MjModel.from_xml_string(xml_str)
        d = mujoco.MjData(m)
        # Initiera från skalad vuxen stand-pose + bevarad ctrl_stand
        d.qpos[:] = qp_vux
        d.qpos[:3] = qp_vux[:3] * s_L
        d.qpos[0] = 0.0
        d.qpos[1] = 0.0
        d.ctrl[:] = ct_vux
        mujoco.mj_forward(m, d)

        fot_sites = list(map_orig["fot_sites"])
        s_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]
        min_z0 = min(float(d.site_xpos[i, 2]) for i in s_ids)
        d.qpos[2] -= min_z0
        mujoco.mj_forward(m, d)

        # Låt vila 1,0 s med exakt ctrl_stand så vi landar i statisk 500–1000 Hz jämvikt
        n_vila = int(round(1.0 / sim_dt))
        for _ in range(n_vila):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)

        qpos_stand = d.qpos.copy()
        qpos_stand[0] = 0.0
        qpos_stand[1] = 0.0
        ctrl_stand = ct_vux.copy()
        hoft_z = float(qpos_stand[2])
        pitch_deg = 2.0 * math.degrees(math.asin(max(-1.0, min(1.0, float(qpos_stand[5])))))
        sxs = [float(d.site_xpos[i, 0]) for i in s_ids]
        com_x = float(d.subtree_com[0, 0])
        assert hoft_z > 0.20, f"{namn} föll vid vila! z={hoft_z:.4f}"
        assert min(sxs) - 0.015 <= com_x <= max(sxs) + 0.015, (
            f"{namn} obalanserad! CoM_x={com_x:.4f} utanför [{min(sxs):.4f}, {max(sxs):.4f}]"
        )
        assert abs(pitch_deg) < 22.0, f"{namn} tippade för mycket vid vila! pitch={pitch_deg:+.1f}°"

        qp_str = " ".join(f"{x:.6f}" for x in qpos_stand)
        ct_str = " ".join(f"{x:.6f}" for x in ctrl_stand)
        xml_final = xml_str.replace(
            "</mujoco>",
            f'  <keyframe>\n    <key name="stand" qpos="{qp_str}" ctrl="{ct_str}"/>\n  </keyframe>\n</mujoco>\n',
        )

        art_dir = pkg_dir / "arter" / namn
        art_dir.mkdir(parents=True, exist_ok=True)
        xml_out = art_dir / f"{namn}_alt3471.xml"
        xml_out.write_text(xml_final, encoding="utf-8")
        xml_sha = hashlib.sha256(xml_final.encode("utf-8")).hexdigest()

        # Froude-skala ref_ga (exakta ledvinklar, v_ref & cykel_s * sqrt(s_L), exakt root_z_rel)
        r_in = np.load(u["src_dir"] / u["ref_in"], allow_pickle=True)
        froude = math.sqrt(s_L)
        v_ref_ny = round(float(r_in["v_ref"]) * froude, 3)
        cykel_ny = round(float(r_in["cykel_s"]) * froude, 3)
        q_ref = np.asarray(r_in["q_ref"], dtype=np.float32)

        m_f = mujoco.MjModel.from_xml_string(xml_final)
        d_k = mujoco.MjData(m_f)
        s_ids_f = [mujoco.mj_name2id(m_f, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]
        root_z_rel = np.zeros(len(q_ref), dtype=np.float32)
        for k in range(len(q_ref)):
            d_k.qpos[:] = qpos_stand
            d_k.qpos[7:] = q_ref[k]
            mujoco.mj_forward(m_f, d_k)
            root_z_rel[k] = float(-min(float(d_k.site_xpos[i, 2]) for i in s_ids_f))

        save_kw = {k: r_in[k] for k in r_in.files}
        save_kw["v_ref"] = np.float32(v_ref_ny)
        save_kw["cykel_s"] = np.float32(cykel_ny)
        save_kw["root_z_rel"] = root_z_rel
        np.savez(art_dir / f"{namn}_ref_ga.npz", **save_kw)

        map_ny = dict(map_orig)
        map_ny.update({
            "art": namn,
            "massa_kg": round(float(np.sum(m_f.body_mass)), 2),
            "sum_segment_massa_kg": round(float(np.sum(m_f.body_mass)), 3),
            "hoft_m": round(hoft_z, 4),
            "dt_sim_s": sim_dt,
            "v_max_m_s": round(u["v_max"] * 1.3, 2),
            "xml": str(xml_out),
            "xml_sha256": xml_sha,
            "qpos_stand": [round(float(x), 6) for x in qpos_stand],
            "ctrl_stand": [round(float(x), 6) for x in ctrl_stand],
            "ungdjur_skala_L": round(s_L, 5),
            "ungdjur_glb_sha256": glb_sha,
        })
        (art_dir / f"{namn}_mappning.json").write_text(
            json.dumps(map_ny, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        spec_all[namn] = {
            "alt": "Alt 6824",
            "grupp": u["grupp"],
            "ar_fyrbent": u["ar_fyrbent"],
            "nu": int(m_f.nu),
            "sim_dt": sim_dt,
            "solref_t": u["solref_t"],
            "steg": int(u["steg"]),
            "v_min": u["v_min"],
            "v_max": u["v_max"],
            "v_ref": v_ref_ny,
            "v_rask": u["v_rask"],
            "cmd_v_norm": u["cmd_v_norm"],
            "knuff_eval_dv": u["knuff_eval_dv"],
            "L_ung_m": u["L_ung"],
            "massa_kg": round(float(np.sum(m_f.body_mass)), 2),
            "cykel_s": cykel_ny,
            "glb_sha256": glb_sha,
        }

        # Full lokal verifiering (inkl. nya lugna huvud- och halsstabiliseringsstandarden!)
        cfg = am.make_alt4759_art_config(
            ar_fyrbent=u["ar_fyrbent"],
            v_min=u["v_min"],
            v_max=u["v_max"],
            sim_dt=sim_dt,
            ctrl_dt=0.02,
            cmd_v_norm=u["cmd_v_norm"],
            mjx_impl="jax",
            bevara_xml_forcerange=True,
            solref_kontakt_t=u["solref_t"],
            zfix_v2=True,
            fyrbent_rygg_stod=u["ar_fyrbent"],
            fyrbent_rak_w=14.0 if u["ar_fyrbent"] else 0.0,
            p01_alla_arter=not u["ar_fyrbent"],
            tvabent_glid_ledbroms=not u["ar_fyrbent"],
            kake_marginal_rad=0.012,
            alt6712_hals_stab=True,
            alt6712_blick_prob=0.25,
            huvud_blick_stab_w=6.0,
            lugn_rygg_ref_max_rad=0.006,
        )
        env = am.Alt4759ArtEnv(
            map_ny, cfg, ref_ga_path=str(art_dir / f"{namn}_ref_ga.npz"), anvand_ref_residual=True
        )
        assert env._alt6712_meta.get("giltig", False), f"{namn}: alt6712_hals_stab ogiltig!"
        o_p, o_s, a_p, a_s = b2.bygg_obs_spegel_karta(env)
        assert np.array_equal(o_p[o_p], np.arange(len(o_p))) and np.array_equal(
            a_p[a_p], np.arange(len(a_p))
        ), f"{namn} spegel ej involutiv!"
        assert np.allclose(o_s * o_s[o_p], 1.0) and np.allclose(a_s * a_s[a_p], 1.0), (
            f"{namn} tecken ej involutiv!"
        )
        st0 = jax.jit(env.reset)(jax.random.PRNGKey(6824))
        st1 = jax.jit(env.step)(st0, jax.numpy.zeros(env.action_size, dtype=jax.numpy.float32))
        assert np.isfinite(float(st1.reward)), f"{namn} NaN reward!"
        assert pp.k1_cpu_nollprov(env, namn, v_ref_ny), f"K1 RÖD för {namn}!"
        print(
            f"UNGDJUR OK [{u['grupp']}] {namn:42s}: L={u['L_ung']:.2f}m m={np.sum(m_f.body_mass):6.1f}kg "
            f"hoft={hoft_z:.3f}m pitch={pitch_deg:+.1f}° CoM={com_x:+.3f}[{min(sxs):+.3f},{max(sxs):+.3f}] "
            f"v_ref={v_ref_ny:.2f}m/s T={cykel_ny:.2f}s halsPD=JA K1=GRÖN",
            flush=True,
        )

    (pkg_dir / "spec_ungdjur_alt6824.json").write_text(
        json.dumps(spec_all, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"ALT 6824 ALLA 6 UNGDJUR VERIFIERADE GRÖNA: {pkg_dir}", flush=True)
    return spec_all


def bygg_notebook_kod(grupp: str, titel: str, ordning: list[str], tar_namn: str) -> str:
    ord_json = json.dumps(ordning, indent=4, ensure_ascii=False)
    return f'''import hashlib, json, os, subprocess, sys, tarfile, time
from pathlib import Path

t_tot = time.time()
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

BRANCH = "{BRANCH}"
REPO_DIR = Path("/content/hcsim-colab")
if REPO_DIR.exists():
    subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "-B", BRANCH, f"origin/{{BRANCH}}"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH,
                    "https://github.com/Smurfen1/hcsim-colab.git", str(REPO_DIR)], check=True)

head_sha = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "--short", "HEAD"], text=True).strip()
print(f"=== {titel} | BRANCH={{BRANCH}} HEAD={{head_sha}} ===", flush=True)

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
PKG = REPO_DIR / "alt6824_ungdjur_pkg"
SPEC = json.loads((PKG / "spec_ungdjur_alt6824.json").read_text(encoding="utf-8"))

ORDNING = {ord_json}

out_dirs, logs, status = [], [], {{}}
for idx, art in enumerate(ORDNING, 1):
    sp = SPEC[art]
    ar_fyr = bool(sp["ar_fyrbent"])
    od = Path(f"/content/work_alt6824_{{art.lower()}}")
    lp = Path(f"/content/alt6824_{{art.lower()}}.log")
    out_dirs.append(od)
    logs.append(lp)
    cmd = [
        sys.executable, "-u", str(SKRIPT), art, str(sp["steg"]), "1024",
        "--lr=1.5e-4", "--ent=0.0010", "--num-evals=8", "--knuff-prob=0.30",
        f"--seed={{6824 + idx * 10 + (0 if '{grupp}' == 'A' else 100)}}",
        "--impl=warp", "--naconmax=32768", "--njmax=200",
        f"--tag=alt6824_{{art.lower()}}", f"--pkg-dir={{PKG}}", "--spec=spec_ungdjur_alt6824.json",
        f"--out-dir={{od}}",
        "--bevara-xml-forcerange", f"--solref-kontakt={{sp['solref_t']}}", "--zfix-v2",
        "--feet-slip-mult=1.6", "--jnt-lim-mult=2.0", "--kake-marginal=0.012",
        "--alt6058-rak-andel=0.65", f"--rak-v-mal={{sp['v_ref']}}", f"--v-eval={{sp['v_ref']}}",
        "--alt6712-hals-stab", "--alt6712-blick-prob=0.25",
        "--huvud-blick-w=6.0", "--lugn-rygg-max-rad=0.006",
    ]
    if ar_fyr:
        cmd += ["--fyrbent-flyg-kostnad=42.0", "--fyrbent-rygg-stod", "--fyrbent-rak-w=14.0", "--fot-svans-marg-10"]
    else:
        cmd += ["--p01-alla-arter", "--tvabent-glid-ledbroms", "--yaw-lar-kp=0.22", "--yaw-lar-kd=0.035", "--yaw-lar-cos=0.030"]
        if "Pachy" in art and "halvvuxen" in art:
            cmd += ["--arm-skarp"]

    t0 = time.time()
    print(f"\\n================ [{{idx}}/{{len(ORDNING)}} ALT 6824{grupp}: {{art}} (L={{sp['L_ung_m']}}m, m={{sp['massa_kg']}}kg, v={{sp['v_ref']}}m/s, T={{sp['cykel_s']}}s, steg={{sp['steg']:,}})] ================", flush=True)
    with open(lp, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            lf.write(line)
            if any(k in line for k in ("=== ", "[K1 ", "[AUDIT ", "[alt6824", "TRÄNING KLAR", "KLAR_", "rak20s=", "C-GRIND VINNARE", "Error", "Traceback")):
                print(line, end="", flush=True)
        rc = p.wait()
    status[art] = {{"rc": rc, "min": round((time.time() - t0) / 60.0, 1)}}
    print(f"--- KLAR {{art}}: rc={{rc}} ({{status[art]['min']}} min) ---", flush=True)

summary_p = Path("/content/alt6824{grupp.lower()}_status.json")
summary_p.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
tar_p = Path("/content/{tar_namn}")
with tarfile.open(tar_p, "w:gz") as tf:
    tf.add(summary_p, arcname=summary_p.name)
    for d in out_dirs:
        if d.is_dir():
            tf.add(d, arcname=d.name)
    for lf in logs:
        if lf.is_file():
            tf.add(lf, arcname=lf.name)
sha = hashlib.sha256(tar_p.read_bytes()).hexdigest()
print(f"\\nALT 6824{grupp} KLAR ({{(time.time()-t_tot)/60:.1f}} min) | {{status}} | {{tar_p.name}} ({{tar_p.stat().st_size/1e6:.2f}} MB) sha256={{sha}}", flush=True)
try:
    from google.colab import files
    files.download(str(tar_p))
except Exception as e:
    print(f"files.download ej tillgänglig: {{e}}", flush=True)
'''


def skapa_notebooks():
    def skriv_ipynb(path: pathlib.Path, title: str, code: str):
        nb = {
            "nbformat": 4,
            "nbformat_minor": 0,
            "metadata": {
                "colab": {"provenance": [], "gpuType": "L4"},
                "kernelspec": {"name": "python3", "display_name": "Python 3"},
                "accelerator": "GPU",
            },
            "cells": [
                {"cell_type": "markdown", "metadata": {}, "source": [f"# {title}\n"]},
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": [ln + "\n" for ln in code.strip().splitlines()],
                },
            ],
        }
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"NOTEBOOK SKRIVEN: {path}", flush=True)

    nb_a = bygg_notebook_kod(
        "A",
        "Alt 6824A — Tvåbenta ungdjur (Pachycephalosaurus-bebis + halvvuxen T. rex + halvvuxen Pachycephalosaurus, lugnt huvud, L4 Warp)",
        [
            "Pachycephalosaurus_wyomingensis_bebis",
            "Tyrannosaurus_rex_halvvuxen",
            "Pachycephalosaurus_wyomingensis_halvvuxen",
        ],
        "alt6824a_ungdjur_tvabenta_resultat.tar.gz",
    )
    nb_b = bygg_notebook_kod(
        "B",
        "Alt 6824B — Fyrbenta halvvuxna (Triceratops V3O + Edmontosaurus + Ankylosaurus, lugnt huvud, L4 Warp)",
        [
            "Triceratops_horridus_halvvuxen",
            "Edmontosaurus_halvvuxen",
            "Ankylosaurus_magniventris_halvvuxen",
        ],
        "alt6824b_ungdjur_fyrbenta_resultat.tar.gz",
    )
    skriv_ipynb(REPO / "Alt6824A_Ungdjur_Tvabenta_L4_Warp.ipynb",
                "Alt 6824A — Tvåbenta ungdjur (Pachycephalosaurus-bebis + halvvuxna T. rex & Pachycephalosaurus, L4 Warp)", nb_a)
    skriv_ipynb(REPO / "Alt6824B_Ungdjur_Fyrbenta_L4_Warp.ipynb",
                "Alt 6824B — Fyrbenta halvvuxna (Triceratops V3O + Edmontosaurus + Ankylosaurus, L4 Warp)", nb_b)


if __name__ == "__main__":
    bygg_alt6824_paket()
    skapa_notebooks()
    print("ALT6824_ALLA_6_UNGDJUR_OCH_NOTEBOOKS_GRONA", flush=True)
