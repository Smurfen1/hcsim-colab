#!/usr/bin/env python3
"""Bygger Alt 6723 (drive-fri Google Colab L4-träning av Triceratops horridus V3M/V3N med inbakad Alt 6712
50 Hz kopplad hals-/huvud-PD-regulator + fria avsiktliga blickar +-20° enligt Astra Omgång 7):
  - Varmstartar rent från Alt 6705 (triceratops_horridus_alt6705_v3m_f2_best_params.pkl) på 100 % oförändrat
    48-ställdons V3M/V3N-skelett och exakt samma ref_ga.npz (v_ref=1,06 m/s).
  - Tränar med 50 Hz hals-/huvudregulatorn aktiv från steg 0, både rakt gående (55 %) och med ihållande
    avsiktliga blickar +-10..22° åt båda håll i varierad gångfas (45 %).
  - Kör inbyggd flerfas-stock- och blickutvärdering (x_log=2,50 / 2,60 / 2,70 m, både stab & fri blick)
    på samtliga sparade checkpoints efter träningen för att direkt hitta 0-skankträff-vinnare!
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys

import jax
import numpy as np

REPO = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
SRC_6705 = REPO / "alt6705_tric_v3m_pkg"
WS_SRC = pathlib.Path("/home/hakan/varelser-arb/alt6705_v3m_resultat/work_alt6705_tric_v3m_fas2/triceratops_horridus_alt6705_v3m_f2_best_params.pkl")
DST_PKG = REPO / "alt6723_tric_v3m_pkg"
sys.path.insert(0, str(REPO / "alt6042_trex_last/kod"))


def bygg_paket():
    if DST_PKG.exists():
        shutil.rmtree(DST_PKG)
    shutil.copytree(SRC_6705, DST_PKG)
    assert WS_SRC.is_file(), f"Saknar warmstart {WS_SRC}"
    shutil.copy2(WS_SRC, DST_PKG / "triceratops_horridus_alt6705_v3m_f2_best_params.pkl")
    sp_p = DST_PKG / "spec_tric_v3m_alt6705.json"
    sp = json.loads(sp_p.read_text(encoding="utf-8"))
    sp["Triceratops_horridus"]["alt"] = "Alt 6723"
    (DST_PKG / "spec_tric_v3m_alt6723.json").write_text(json.dumps(sp, indent=2, ensure_ascii=False), encoding="utf-8")
    sp_p.unlink()
    print(f"ALT 6723 PAKET BYGGT: {DST_PKG} (med Alt 6705 warmstart)", flush=True)


def torrtesta():
    import alt4759_art_miljo as am
    import colab_trana_alt4890_trex_p0_omg2 as b2
    import pilot_playground_alt3716 as pp

    sp = json.loads((DST_PKG / "spec_tric_v3m_alt6723.json").read_text(encoding="utf-8"))["Triceratops_horridus"]
    art_dir = DST_PKG / "arter/Triceratops_horridus"
    doc = json.loads((art_dir / "Triceratops_horridus_mappning.json").read_text(encoding="utf-8"))
    doc["xml"] = str(art_dir / "Triceratops_horridus_alt3471.xml")
    cfg = am.make_alt4759_art_config(
        ar_fyrbent=True, v_min=float(sp["v_min"]), v_max=float(sp["v_max"]),
        sim_dt=float(sp["sim_dt"]), ctrl_dt=0.02, cmd_v_norm=float(sp["cmd_v_norm"]),
        mjx_impl="jax", bevara_xml_forcerange=True, solref_kontakt_t=0.006,
        zfix_v2=True, fyrbent_rygg_stod=True, fyrbent_rak_w=14.0,
        fot_svans_marg_10=True, kake_marginal_rad=0.012,
        alt6712_hals_stab=True, alt6712_blick_prob=0.45,
    )
    env = am.Alt4759ArtEnv(doc, cfg, ref_ga_path=str(art_dir / "Triceratops_horridus_ref_ga.npz"), anvand_ref_residual=True)
    assert env._alt6712_meta.get("giltig", False), "alt6712_meta ogiltig!"
    o_perm, o_sign, a_perm, a_sign = b2.bygg_obs_spegel_karta(env)
    assert np.array_equal(o_perm[o_perm], np.arange(len(o_perm))), "o_perm inte involutiv!"
    assert np.array_equal(a_perm[a_perm], np.arange(len(a_perm))), "a_perm inte involutiv!"
    assert np.allclose(o_sign * o_sign[o_perm], 1.0), "o_sign inte involutiv!"
    assert np.allclose(a_sign * a_sign[a_perm], 1.0), "a_sign inte involutiv!"
    # JAX jit(reset) + jit(step) rökprov så Colab Warp aldrig kraschar på tracer/info-typer!
    st0 = jax.jit(env.reset)(jax.random.PRNGKey(6723))
    st1 = jax.jit(env.step)(st0, jax.numpy.zeros(env.action_size, dtype=jax.numpy.float32))
    assert np.isfinite(float(st1.reward)), f"Icke-ändlig belöning: {st1.reward}"
    ok_k1 = pp.k1_cpu_nollprov(env, "Triceratops_Alt6723", float(sp["v_ref"]))
    assert ok_k1, "K1 CPU-nollprov RÖD för Alt 6723!"
    print(f"TORRTEST ALT 6723 GRÖN: obs={env.observation_size} nu={env.action_size} spegel=INVOLUTIV jax_jit=OK K1=GRÖN", flush=True)


def skapa_notebook():
    src = r'''import hashlib, json, math, os, pickle, subprocess, sys, tarfile, time
from pathlib import Path
import numpy as np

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
print(f"=== ALT 6723 TRICERATOPS V3M/V3N · INBAKAD ALT 6712 50 HZ HALS-PD + FRI BLICK +-20° | HEAD={head_sha} ===", flush=True)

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
PKG = REPO_DIR / "alt6723_tric_v3m_pkg"
WS0 = PKG / "triceratops_horridus_alt6705_v3m_f2_best_params.pkl"
od1 = Path("/content/work_alt6723_tric_v3m_fas1")
od2 = Path("/content/work_alt6723_tric_v3m_fas2")
logs = []

# Fas 1: Mjuk varmstart från Alt 6705 (20.97M steg, lr=1.2e-5) med 50 Hz hals-PD + 45 % fria blickar +-20°
cmd1 = [
    sys.executable, "-u", str(SKRIPT), "Triceratops_horridus", "20971520", "1024",
    "--lr=1.2e-5", "--ent=0.0002", "--num-evals=8", "--knuff-prob=0.35",
    "--seed=6723", "--impl=warp", "--naconmax=32768", "--njmax=200",
    "--tag=alt6723_v3m_f1", f"--pkg-dir={PKG}", "--spec=spec_tric_v3m_alt6723.json",
    f"--out-dir={od1}", f"--warmstart={WS0}", "--eval-ws",
    "--steg2-granser",
    "--bevara-xml-forcerange", "--solref-kontakt=0.006", "--zfix-v2",
    "--fyrbent-flyg-kostnad=45.0", "--fyrbent-rygg-stod",
    "--fyrbent-rak-w=14.0", "--fot-svans-marg-10",
    "--feet-slip-mult=1.8", "--jnt-lim-mult=2.2", "--kake-marginal=0.012",
    "--alt6058-rak-andel=0.60", "--rak-v-mal=1.06", "--v-eval=1.06",
    "--alt6712-hals-stab", "--alt6712-blick-prob=0.45",
]
lp1 = Path("/content/alt6723_v3m_f1.log")
logs.append(lp1)
print("\n================ [ALT 6723 FAS 1: 20.97M VARMSTART MED ALT 6712 HALS-PD + 45 % FRIA BLICKAR] ================", flush=True)
with open(lp1, "w", encoding="utf-8") as lf:
    p = subprocess.Popen(cmd1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        lf.write(line)
        if any(k in line for k in ("=== ", "[K1 ", "[AUDIT ", "[alt6723", "TRÄNING KLAR", "KLAR_", "rak20s=", "C-GRIND VINNARE", "Error", "Traceback")):
            print(line, end="", flush=True)
    rc1 = p.wait()

ws_f1 = od1 / "triceratops_horridus_alt6723_v3m_f1_cgrind_best_params.pkl"
if not ws_f1.is_file():
    ws_f1 = od1 / "triceratops_horridus_alt6723_v3m_f1_best_params.pkl"
rc2 = -1
if rc1 == 0 and ws_f1.is_file():
    cmd2 = [
        sys.executable, "-u", str(SKRIPT), "Triceratops_horridus", "15728640", "1024",
        "--lr=2.5e-6", "--ent=0.00008", "--num-evals=8", "--knuff-prob=0.35",
        "--seed=6724", "--impl=warp", "--naconmax=32768", "--njmax=200",
        "--tag=alt6723_v3m_f2", f"--pkg-dir={PKG}", "--spec=spec_tric_v3m_alt6723.json",
        f"--out-dir={od2}", f"--warmstart={ws_f1}", "--eval-ws",
        "--steg2-granser",
        "--bevara-xml-forcerange", "--solref-kontakt=0.006", "--zfix-v2",
        "--fyrbent-flyg-kostnad=45.0", "--fyrbent-rygg-stod",
        "--fyrbent-rak-w=14.0", "--fot-svans-marg-10", "--glid-frekv-w=2.0", "--glid-kant-w=0.0",
        "--feet-slip-mult=2.0", "--jnt-lim-mult=2.5", "--kake-marginal=0.012",
        "--alt6058-rak-andel=0.60", "--rak-v-mal=1.06", "--v-eval=1.06",
        "--alt6712-hals-stab", "--alt6712-blick-prob=0.45",
    ]
    lp2 = Path("/content/alt6723_v3m_f2.log")
    logs.append(lp2)
    print("\n================ [ALT 6723 FAS 2: 15.73M FINPOLERING MED GLIDKOSTNAD + HALS-PD + BLICKAR] ================", flush=True)
    with open(lp2, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd2, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            lf.write(line)
            if any(k in line for k in ("=== ", "[K1 ", "[AUDIT ", "[alt6723", "TRÄNING KLAR", "KLAR_", "rak20s=", "C-GRIND VINNARE", "Error", "Traceback")):
                print(line, end="", flush=True)
        rc2 = p.wait()

# Inbyggd 500 Hz stock- och blickutvärdering över samtliga sparade checkpoints (x_log=2.50, 2.60, 2.70 m)!
print("\n================ [ALT 6723 FLERFAS STOCK- OCH BLICKSCREENING PÅ ALLA CHECKPOINTS] ================", flush=True)
sys.path.insert(0, str(REPO_DIR / "alt6042_trex_last/kod"))
import jax, mujoco, xml.etree.ElementTree as ET
import alt4759_art_miljo as am
import alt6712_hals_regulator as h6712
import pilot_playground_alt3716 as pp
from brax.training.agents.ppo import networks as ppo_networks

art_dir = PKG / "arter/Triceratops_horridus"
sp = json.loads((PKG / "spec_tric_v3m_alt6723.json").read_text())["Triceratops_horridus"]
map_doc = json.loads((art_dir / "Triceratops_horridus_mappning.json").read_text())
xml_orig = art_dir / "Triceratops_horridus_alt3471.xml"
map_doc["xml"] = str(xml_orig)
cfg_ev = am.make_alt4759_art_config(
    ar_fyrbent=True, v_min=sp["v_min"], v_max=sp["v_max"], sim_dt=sp["sim_dt"], ctrl_dt=0.02,
    wz_max=0.35, cmd_v_norm=sp["cmd_v_norm"], aktivera_knuff=False, v_rask_cmd=sp["v_rask"],
    mjx_impl="jax", bevara_xml_forcerange=True, solref_kontakt_t=0.006, zfix_v2=True,
    fyrbent_rygg_stod=True, fyrbent_rak_w=14.0, fot_svans_marg_10=True, kake_marginal_rad=0.012,
    alt6712_hals_stab=True, alt6712_blick_prob=0.0,
)
env_ev = am.Alt4759ArtEnv(map_doc, cfg_ev, ref_ga_path=str(art_dir / "Triceratops_horridus_ref_ga.npz"), anvand_ref_residual=True)
ppo_net = ppo_networks.make_ppo_networks(
    observation_size=env_ev.observation_size, action_size=env_ev.action_size,
    policy_hidden_layer_sizes=(256, 256, 128), value_hidden_layer_sizes=(256, 256, 128),
)
make_inf = ppo_networks.make_inference_fn(ppo_net)

def bygg_scen_xml(x_log: float) -> mujoco.MjModel:
    root = ET.parse(str(xml_orig)).getroot()
    wb = root.find("worldbody")
    for g in list(wb.findall("geom")):
        if g.get("name") in ("mark", "floor"):
            g.set("friction", "1.05 0.015 0.004")
    wb.append(ET.Element("geom", {
        "name": "stock_hinder", "type": "capsule",
        "fromto": f"{x_log:.2f} -4.0 0.0 {x_log:.2f} 4.0 0.0",
        "size": "0.070", "friction": "0.90 0.015 0.004",
        "solref": "0.006 1.0", "solimp": "0.95 0.99 0.001", "contype": "1", "conaffinity": "1",
    }))
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    pp.skala_act_forcerange_fyrbent(m)
    m.opt.timestep = 0.002
    return m

def utvardera_stock_bana(m_s, inf_fn, med_blick: bool) -> dict:
    d = mujoco.MjData(m_s)
    d.qpos[:] = np.asarray(env_ev._init_q, dtype=np.float64)
    d.qvel[:] = 0.0
    d.ctrl[:] = np.asarray(env_ev._default_pose, dtype=np.float64)
    mujoco.mj_forward(m_s, d)
    meta_h = h6712.bygg_hals_meta(m_s)
    gid_stock = mujoco.mj_name2id(m_s, mujoco.mjtObj.mjOBJ_GEOM, "stock_hinder")
    skank_bids = {mujoco.mj_name2id(m_s, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("fram_skank_V", "fram_skank_H", "bak_skank_V", "bak_skank_H")}
    lowers = np.asarray(env_ev._lowers, dtype=np.float64)
    uppers = np.asarray(env_ev._uppers, dtype=np.float64)
    default_pose = np.asarray(env_ev._default_pose, dtype=np.float64)
    orig_pose = np.asarray(env_ev._orig_pose, dtype=np.float64)
    grav_ff = np.asarray(env_ev._q_grav_ff_np, dtype=np.float64)
    act_scale = np.asarray(env_ev._act_scale, dtype=np.float64)
    q_ref_tab = np.asarray(env_ev._q_ref_tab, dtype=np.float64)
    q_ref_mean = np.asarray(env_ev._q_ref_mean, dtype=np.float64)
    phase = np.asarray(env_ev._base_phase, dtype=np.float64).copy()
    last_act = np.zeros(m_s.nu, dtype=np.float64)
    target_yaw = 0.0
    yaw_filt = 0.0
    hm0 = d.xmat[meta_h["huv_id"]].reshape(3, 3)
    prev_hy = math.atan2(float(hm0[1, 0]), float(hm0[0, 0]))
    key = jax.random.PRNGKey(6723)
    skank_delsteg = 0
    overtramp = 0
    hy_rak, hrel_rak, blick_errs = [], [], []
    yaw_125, yaw_165 = 0.0, 0.0
    cf = np.zeros(6, dtype=np.float64)
    for k in range(1100):  # 22 s @ 50 Hz
        t = k * 0.02
        if t < 2.0:
            v_mal, wz_mal = 0.0, 0.0
        elif t < 3.5:
            u = (t - 2.0) / 1.5
            v_mal, wz_mal = 1.06 * (u*u*u*(10.0 - 15.0*u + 6.0*u*u)), 0.0
        elif t < 12.5:
            v_mal, wz_mal = 1.06, 0.0
        elif t < 16.5:
            v_mal, wz_mal = 1.00, 0.16
        elif t < 18.8:
            u = (t - 16.5) / 2.3
            v_mal, wz_mal = 1.00 * (1.0 - (u*u*u*(10.0 - 15.0*u + 6.0*u*u))), 0.0
        else:
            v_mal, wz_mal = 0.0, 0.0
        target_yaw = h6712.wrap_ang(target_yaw + wz_mal * 0.02, np)
        mat = d.xmat[env_ev._backen_id].reshape(3, 3)
        yaw_now = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
        yaw_filt = h6712.wrap_ang(yaw_filt + 0.06 * h6712.wrap_ang(yaw_now - yaw_filt, np), np)
        if abs(t - 12.5) < 0.011: yaw_125 = yaw_now
        if abs(t - 16.5) < 0.011: yaw_165 = yaw_now
        if v_mal < 0.05:
            ctrl = default_pose.copy()
        else:
            grav = mat[2, :]
            linvel = mat.T @ d.qvel[:3]
            angvel = d.qvel[3:6]
            yaw_err = h6712.wrap_ang(yaw_now - target_yaw, np)
            obs = np.clip(np.concatenate([
                grav, linvel * 0.5, angvel * 0.25, d.qpos[7:] - default_pose, d.qvel[6:] * 0.2,
                last_act, np.sin(phase), np.cos(phase),
                np.array([v_mal / max(0.5, float(sp["cmd_v_norm"])), yaw_err, wz_mal], dtype=np.float32),
            ]).astype(np.float32), -10.0, 10.0)
            act, _ = inf_fn(jax.numpy.array(obs), key)
            last_act = 0.5 * np.clip(np.asarray(act, dtype=np.float64), -1.0, 1.0) + 0.5 * last_act
            fas_01 = ((phase[0] + math.pi) / (2.0 * math.pi)) % 1.0
            q_base = pp.interpolera_q_ref(fas_01, q_ref_tab, q_ref_mean, orig_pose, abs(v_mal), float(env_ev._ref_v), np, ramp=1.0)
            ctrl, _, _, _ = pp.berakna_p0a_styrning(
                q_base, grav_ff, last_act, act_scale, lowers, uppers,
                fas_01, wz_mal, yaw_err, grav, v_mal, env_ev._p0a_idx, np, ar_fyrbent=True,
                angvel_z=float(d.qvel[5]), kake_marginal_rad=0.012,
            )
            blick_rel = 0.0
            if med_blick:
                blick_rel = float(h6712.blick_puls(t, 5.5, math.radians(20.0), dur=3.4, ramp=0.6, xp=np)) + float(h6712.blick_puls(t, 9.1, math.radians(-20.0), dur=3.4, ramp=0.6, xp=np))
            ctrl, prev_hy = h6712.korrigera(
                ctrl, d.xmat[meta_h["brost_id"]], d.xmat[meta_h["huv_id"]],
                prev_hy, yaw_filt, wz_mal, blick_rel, 0.02, lowers, uppers, meta_h, xp=np,
            )
            if 3.5 <= t <= 12.5:
                hy_rak.append(math.degrees(prev_hy))
                hrel_rak.append(math.degrees(h6712.wrap_ang(prev_hy - yaw_now, np)))
                if med_blick and abs(blick_rel) > 0.05:
                    blick_errs.append(abs(math.degrees(h6712.wrap_ang(prev_hy - (yaw_filt + blick_rel), np))))
            freq = pp.berakna_fas_frekvensskala(v_mal, float(env_ev._ref_v), np) / max(0.3, float(env_ev._ref_cykel_s))
            phase = ((phase + 2.0 * math.pi * 0.02 * freq + math.pi) % (2.0 * math.pi)) - math.pi
        d.ctrl[:] = np.clip(ctrl, lowers, uppers)
        for _ in range(10):
            mujoco.mj_step(m_s, d)
            if np.any((d.qpos[7:] < lowers - 0.05) | (d.qpos[7:] > uppers + 0.05)):
                overtramp += 1
            for ci in range(d.ncon):
                con = d.contact[ci]
                if con.geom1 == gid_stock or con.geom2 == gid_stock:
                    other = con.geom2 if con.geom1 == gid_stock else con.geom1
                    if int(m_s.geom_bodyid[other]) in skank_bids:
                        mujoco.mj_contactForce(m_s, d, ci, cf)
                        if abs(float(cf[0])) > 1.0:
                            skank_delsteg += 1
                            break
    return {
        "skank_delsteg": int(skank_delsteg),
        "overtramp": int(overtramp),
        "stracka_m": round(float(d.qpos[0]), 2),
        "svang_grad": round(math.degrees(h6712.wrap_ang(yaw_165 - yaw_125, np)), 2),
        "yaw_slut_grad": round(math.degrees(yaw_now), 2),
        "huv_varld_spann_grad": round(float(max(hy_rak) - min(hy_rak)), 2) if hy_rak else 99.0,
        "huv_rel_backen_spann_grad": round(float(max(hrel_rak) - min(hrel_rak)), 2) if hrel_rak else 99.0,
        "blick_mae_grad": round(float(np.mean(blick_errs)), 2) if blick_errs else 0.0,
    }

modeller = {xl: bygg_scen_xml(xl) for xl in (2.50, 2.60, 2.70)}
kand_pkls = []
for od in (od1, od2):
    if od.is_dir():
        for pkl in sorted(od.rglob("*.pkl")):
            kand_pkls.append(pkl)

tabell = []
for pkl in kand_pkls:
    try:
        inf_fn = jax.jit(make_inf(pickle.load(open(pkl, "rb")), deterministic=True))
        r260_s = utvardera_stock_bana(modeller[2.60], inf_fn, med_blick=False)
        r260_b = utvardera_stock_bana(modeller[2.60], inf_fn, med_blick=True)
        r250_s = utvardera_stock_bana(modeller[2.50], inf_fn, med_blick=False)
        r270_s = utvardera_stock_bana(modeller[2.70], inf_fn, med_blick=False)
        tot_sk = r260_s["skank_delsteg"] + r260_b["skank_delsteg"] + r250_s["skank_delsteg"] + r270_s["skank_delsteg"]
        rad = {
            "pkl": str(pkl.relative_to("/content")),
            "skank_260_stab": r260_s["skank_delsteg"],
            "skank_260_blick": r260_b["skank_delsteg"],
            "skank_250_stab": r250_s["skank_delsteg"],
            "skank_270_stab": r270_s["skank_delsteg"],
            "skank_tot_4prov": tot_sk,
            "stab_260": r260_s,
            "blick_260": r260_b,
        }
        tabell.append(rad)
        print(f"  {rad['pkl']:62s} | skank(260s/260b/250/270)={r260_s['skank_delsteg']}/{r260_b['skank_delsteg']}/{r250_s['skank_delsteg']}/{r270_s['skank_delsteg']} | huv_rel={r260_s['huv_rel_backen_spann_grad']}° | blick_mae={r260_b['blick_mae_grad']}° | svang={r260_s['svang_grad']}° | x={r260_s['stracka_m']}m", flush=True)
    except Exception as e:
        print(f"  FEL vid screening {pkl.name}: {e}", flush=True)

tabell.sort(key=lambda r: (r["skank_260_stab"] + r["skank_260_blick"], r["skank_tot_4prov"], r["stab_260"]["huv_rel_backen_spann_grad"]))
tab_p = Path("/content/alt6723_stock_blick_tabell.json")
tab_p.write_text(json.dumps(tabell, indent=2, ensure_ascii=False), encoding="utf-8")

tar_path = Path("/content/alt6723_triceratops_v3m_resultat.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    for od in (od1, od2):
        if od.is_dir():
            for fn in sorted(od.rglob("*")):
                if fn.is_file() and fn.suffix in (".pkl", ".json"):
                    tf.add(fn, arcname=f"{od.name}/{fn.relative_to(od)}")
    if tab_p.is_file():
        tf.add(tab_p, arcname=tab_p.name)
    for lp in logs:
        if lp.is_file():
            tf.add(lp, arcname=lp.name)

sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
mb = tar_path.stat().st_size / 1e6
print(f"\n=== ALT 6723 KLAR rc1={rc1} rc2={rc2} på {(time.time()-t_tot)/60.0:.1f} min | {tar_path} ({mb:.1f} MB) sha256={sha} ===", flush=True)
try:
    from google.colab import files
    files.download(str(tar_path))
except Exception as e:
    print(f"files.download ej tillgänglig: {e}", flush=True)
'''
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
    nb_path = REPO / "Alt6723_Triceratops_V3M_Alt6712_HalsStab_Blick_L4_Warp.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("NOTEBOOK SKAPAD:", nb_path, flush=True)


if __name__ == "__main__":
    bygg_paket()
    torrtesta()
    skapa_notebook()
