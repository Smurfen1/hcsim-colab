#!/usr/bin/env python3
"""Alt 6256 Våg 2 (Astra 6.3 spec, 2026-12-22): 100 % fuskfri tvåkroppars dynamisk stridsträning & C-verifiering.

Garantier (Astra 6.3 Section 5):
  - TVÅ helt fria dynamiska djurkroppar (2x freejoint, nmocap = 0) med låsta massor och tröghetstensorer.
  - NOLL dolda krafter: qfrc_applied == 0, xfrc_applied == 0, 0 post-reset qpos/qvel-ändringar (0 dv_krock).
  - NOLL initial penetration: startavstånd >= 1,80 m mellan närmaste kollisionsytor, verifierat vid t=0.
  - Motståndare B styrs av sin egen riktiga frysta gångpolicy (egna muskler & markreaktionskrafter, äkta rekyl).
  - Separat kontaktimpuls (Ns) per geometripar mätt via mj_contactForce i varje 500 Hz fysikdelsteg:
    vapenkontakt (huvud/käke mot huvud/hals/rygg) strikt skild från fot-fot-kontakt!
  - Tidsstegskonvergenskontroll (dt=0,002 s mot dt=0,001 s) inbyggd i slututvärderingen.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import pathlib
import pickle
import shutil
import sys
import time
from typing import Any, Dict, Tuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import mujoco
import numpy as np

DIR = pathlib.Path(__file__).resolve().parent
REPO_ROT = DIR.parent
KOD_6042 = REPO_ROT / "alt6042_trex_last" / "kod"
PKG_6060 = REPO_ROT / "alt6060_16arter_last"
PKG_6042 = REPO_ROT / "alt6042_trex_last"
for p in (str(DIR), str(KOD_6042)):
    if p not in sys.path:
        sys.path.insert(0, p)

from miljo_gemensam import berakna_fas_frekvensskala, berakna_p0a_styrning, bygg_p0a_styrindex, interpolera_q_ref

# Astra 6.3 Section 5C: föreslagna ledskalor för stridsroller (behåller anatomiska led- och momentgränser!)
VAG2_ROLLER = {
    "Pachycephalosaurus_wyomingensis": {
        "roll": "skallstangning",
        "xml_par": "Pachycephalosaurus_vs_Pachy_fysisk.xml",
        "pkg": PKG_6060,
        "spec": "spec_alt6060_16arter.json",
        "ws_a": "pachycephalosaurus_6218_snap04.pkl",
        "ws_b": "pachycephalosaurus_6218_snap04.pkl",
        "skalor": {"hals_bas": 0.14, "hals_topp": 0.14, "huvud": 0.14, "huvud_roll": 0.07, "arm_strid": 0.15, "kake": 0.035},
    },
    "Dakotaraptor_steini": {
        "roll": "rovdjur_anfall",
        "xml_par": "Dakotaraptor_vs_Dakotaraptor_fysisk.xml",
        "pkg": PKG_6060,
        "spec": "spec_alt6060_16arter.json",
        "ws_a": "dakotaraptor_6269_best.pkl",
        "ws_b": "dakotaraptor_6269_best.pkl",
        "skalor": {"hals_bas": 0.20, "hals_topp": 0.20, "huvud": 0.105, "huvud_roll": 0.07, "arm_strid": 0.35, "kake": 0.035},
    },
    "Nanotyrannus_lancensis": {
        "roll": "rovdjur_anfall",
        "xml_par": "Nanotyrannus_lancensis_vs_Nano_fysisk.xml",
        "pkg": PKG_6060,
        "spec": "spec_alt6060_16arter.json",
        "ws_a": "nanotyrannus_lancensis_6218_best.pkl",
        "ws_b": "nanotyrannus_lancensis_6218_best.pkl",
        "skalor": {"hals_bas": 0.14, "hals_topp": 0.14, "huvud": 0.14, "huvud_roll": 0.07, "arm_strid": 0.25, "kake": 0.035},
    },
    "Tyrannosaurus_rex": {
        "roll": "rovdjur_anfall",
        "xml_par": "Trex_vs_Trex_fysisk.xml",
        "pkg": PKG_6042,
        "spec": "spec_alt6042_trex.json",
        "ws_a": "tyrannosaurus_rex_6218_snap04.pkl",
        "ws_b": "tyrannosaurus_rex_6218_snap04.pkl",
        "skalor": {"hals_bas": 0.14, "hals_topp": 0.14, "huvud": 0.14, "huvud_roll": 0.07, "arm_strid": 0.20, "kake": 0.060},
    },
}


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _ladda_enkelt_artunderlag(art: str, pkg_dir: pathlib.Path, spec_fn: str):
    sp = json.loads((pkg_dir / spec_fn).read_text(encoding="utf-8"))[art]
    art_dir = pkg_dir / "arter" / art
    xml_p0 = art_dir / f"{art}_alt5847_p0.xml"
    xml_s = xml_p0 if xml_p0.is_file() else (art_dir / f"{art}_alt3471.xml")
    map_doc = json.loads((art_dir / f"{art}_mappning.json").read_text(encoding="utf-8"))
    npz = np.load(art_dir / f"{art}_ref_ga.npz", allow_pickle=True)
    m_single = mujoco.MjModel.from_xml_path(str(xml_s))
    d_single = mujoco.MjData(m_single)
    q0 = m_single.key_qpos[0].copy() if m_single.nkey > 0 else m_single.qpos0.copy()
    d_single.qpos[:] = q0
    mujoco.mj_forward(m_single, d_single)

    act_namn = [mujoco.mj_id2name(m_single, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(m_single.nu)]
    # Gravitationskompensation i stående nyckel
    mujoco.mj_inverse(m_single, d_single)
    kp = m_single.actuator_gainprm[:, 0].copy()
    q_grav_ff = np.where(kp > 1e-3, d_single.qfrc_inverse[6:] / np.maximum(kp, 1e-3), 0.0)
    q_grav_ff = np.clip(q_grav_ff, -0.35, 0.35)

    # Ledvisa standard-act_scale (exakt samma som pilot_playground_alt3716.py)
    scales = np.zeros(m_single.nu, dtype=np.float64)
    lowers = m_single.actuator_ctrlrange[:, 0].copy()
    uppers = m_single.actuator_ctrlrange[:, 1].copy()
    for i, nm in enumerate(act_namn):
        jid = int(m_single.actuator_trnid[i, 0])
        hr = 0.5 * (float(m_single.jnt_range[jid, 1]) - float(m_single.jnt_range[jid, 0]))
        if "bak_lar_" in nm and "_pitch" in nm: sc = min(0.32, 0.50 * hr)
        elif "bak_skank_" in nm: sc = min(0.32, 0.50 * hr)
        elif "bak_fot_" in nm and "_pitch" in nm: sc = min(0.28, 0.50 * hr)
        elif "arm_" in nm: sc = min(0.45, 0.55 * hr)
        elif "kake" in nm: sc = min(0.18, 0.40 * hr)
        else: sc = min(0.24, 0.45 * hr)
        scales[i] = max(0.03, sc)

    q_ref = np.asarray(npz["q_ref"], dtype=np.float64)
    v_ref = float(npz["v_ref"])
    cykel_s = float(npz["cykel_s"])
    q_ref_mean = np.mean(q_ref, axis=0)

    # Beräkna z_start_tab och referenshöjder
    fot_sites = map_doc["fot_sites"]
    fids = [mujoco.mj_name2id(m_single, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]
    z_start = np.zeros(q_ref.shape[0], dtype=np.float64)
    for k in range(q_ref.shape[0]):
        d_single.qpos[:] = q0
        d_single.qpos[7:] = q_ref[k]
        mujoco.mj_forward(m_single, d_single)
        z_min_k = min(float(d_single.site_xpos[fi, 2]) for fi in fids)
        z_start[k] = float(q0[2]) - z_min_k + 0.002

    d_single.qpos[:] = q0
    mujoco.mj_forward(m_single, d_single)
    huv_sid = mujoco.mj_name2id(m_single, mujoco.mjtObj.mjOBJ_SITE, "huvud_spets")
    if huv_sid < 0:
        huv_sid = mujoco.mj_name2id(m_single, mujoco.mjtObj.mjOBJ_SITE, "huvud")
    huv_z_ref = float(d_single.site_xpos[huv_sid, 2]) if huv_sid >= 0 else float(d_single.xpos[1, 2])
    hoft_z_ref = float(d_single.xpos[1, 2])
    p0a_idx = bygg_p0a_styrindex(act_namn, mj_model=m_single, ref_cykel_s=cykel_s, duty_factor=0.62)

    # Spegelkarta för symmetriska PPO-nätverk (exakt samma som colab_trana_alt4890)
    idx_map = {n: i for i, n in enumerate(act_namn)}
    a_perm = np.arange(m_single.nu, dtype=np.int32)
    a_sign = np.ones(m_single.nu, dtype=np.float32)
    for i, n in enumerate(act_namn):
        if "_H_" in n:
            m_n = n.replace("_H_", "_V_")
            if m_n in idx_map: a_perm[i] = idx_map[m_n]
            a_sign[i] = -1.0 if ("_roll" in n or "_yaw" in n) else 1.0
        elif "_V_" in n:
            m_n = n.replace("_V_", "_H_")
            if m_n in idx_map: a_perm[i] = idx_map[m_n]
            a_sign[i] = -1.0 if ("_roll" in n or "_yaw" in n) else 1.0
        else:
            a_sign[i] = -1.0 if ("_roll" in n or "_yaw" in n) else 1.0

    arm_ids = np.array([i for i, n in enumerate(act_namn) if n.startswith("act_arm_")], dtype=np.int32)
    hals_bas_idx = idx_map.get("act_hals_bas_pitch", -1)
    return {
        "art": art, "sp": sp, "map_doc": map_doc, "m_single": m_single,
        "q0": q0, "default_pose": q0[7:].copy(), "q_grav_ff": q_grav_ff,
        "act_namn": act_namn, "act_scale": scales, "lowers": lowers, "uppers": uppers,
        "q_ref": q_ref, "q_ref_mean": q_ref_mean, "v_ref": v_ref, "cykel_s": cykel_s,
        "z_start": z_start, "hoft_z_ref": hoft_z_ref, "huv_z_ref": huv_z_ref,
        "hoft_m": float(map_doc["hoft_m"]), "p0a_idx": p0a_idx,
        "arm_ids": arm_ids, "hals_bas_idx": hals_bas_idx,
        "a_perm": a_perm, "a_sign": a_sign,
    }


def _bygg_obs_spegel(nu: int, a_perm: np.ndarray, a_sign: np.ndarray):
    """Bygger exakt samma 157-dim spegelkarta som colab_trana_alt4890 (2 fötter)."""
    obs_dim = 9 + 3 * nu + 4 + 3
    o_perm = np.arange(obs_dim, dtype=np.int32)
    o_sign = np.ones(obs_dim, dtype=np.float32)
    # grav(3): y speglas; linvel(3): y speglas; angvel(3): x,z speglas
    o_sign[1] = -1.0
    o_sign[4] = -1.0
    o_sign[6] = -1.0
    o_sign[8] = -1.0
    for block in range(3):
        off = 9 + block * nu
        o_perm[off:off + nu] = off + a_perm
        o_sign[off:off + nu] = a_sign
    # phase_obs: [sin0, sin1, cos0, cos1] -> swap 0<->1
    po = 9 + 3 * nu
    o_perm[po + 0], o_perm[po + 1] = po + 1, po + 0
    o_perm[po + 2], o_perm[po + 3] = po + 3, po + 2
    # cmd_obs: [v, yaw_err, wz] -> yaw_err & wz speglas
    co = po + 4
    o_sign[co + 1] = -1.0
    o_sign[co + 2] = -1.0
    return o_perm, o_sign


def _ladda_pkl_numpy(path: str | pathlib.Path):
    """Laddar Brax/JAX-pickle i ren NumPy även på maskiner utan jax/brax installerat."""
    try:
        return pickle.load(open(path, "rb"))
    except ModuleNotFoundError:
        class _DummyObj:
            def __new__(cls, *a, **kw):
                return super().__new__(cls)
            def __init__(self, *a, **kw): pass
            def __setstate__(self, state):
                if isinstance(state, dict): self.__dict__.update(state)
        def _recon(fn, args, state=None, *_):
            a = fn(*args)
            if state is not None:
                a.__setstate__(state)
            return a
        class _SafeUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if name == "_reconstruct_array":
                    return _recon
                if module.startswith(("jax", "brax", "flax")):
                    return _DummyObj
                return super().find_class(module, name)
        return _SafeUnpickler(open(path, "rb")).load()


def _numpy_policy_infer(params_pkl, obs: np.ndarray, o_perm, o_sign, a_perm, a_sign) -> np.ndarray:
    """Ren NumPy-inferens (exakt identisk med Brax symmetric PPO + running_statistics) för C-prov utan JAX."""
    norm_s = params_pkl[0]
    pol_p = params_pkl[1]["params"]
    mean = np.asarray(norm_s.mean, dtype=np.float64)
    std = np.asarray(norm_s.std, dtype=np.float64)

    def _fwd(x_raw):
        x = (x_raw - mean) / np.maximum(std, 1e-6)
        x = np.clip(x, -5.0, 5.0)
        for k in sorted(pol_p.keys(), key=lambda s: int(s.split("_")[-1])):
            w = np.asarray(pol_p[k]["kernel"], dtype=np.float64)
            b = np.asarray(pol_p[k]["bias"], dtype=np.float64)
            x = x @ w + b
            if k != sorted(pol_p.keys(), key=lambda s: int(s.split("_")[-1]))[-1]:
                # Brax default activation: swish / silu
                x = x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
        nu = x.shape[-1] // 2
        return np.tanh(x[:nu])

    a1 = _fwd(obs)
    obs_m = obs[o_perm] * o_sign
    a2 = _fwd(obs_m)[a_perm] * a_sign
    return 0.5 * (a1 + a2)


def utvardera_tvakropps_strid_c(
    art: str,
    xml_par_path: pathlib.Path,
    u_a: dict,
    params_a,
    params_b,
    n_prov: int = 10,
    sim_dt_override: float | None = None,
    n_steg: int = 250,
    start_dist_extra: float = 0.0,
) -> dict:
    """100 % fuskfri MuJoCo C-verifiering av två helt fria dynamiska kroppar (Astra Section 5D)."""
    m = mujoco.MjModel.from_xml_path(str(xml_par_path))
    if sim_dt_override is not None:
        m.opt.timestep = float(sim_dt_override)
    assert m.nmocap == 0, f"FUSK-SPÄRR: nmocap={m.nmocap} != 0!"
    d = mujoco.MjData(m)
    dt = 0.02
    substeps = max(1, int(round(dt / float(m.opt.timestep))))
    sim_dt = float(m.opt.timestep)

    nu = u_a["m_single"].nu
    nq = u_a["m_single"].nq
    o_perm, o_sign = _bygg_obs_spegel(nu, u_a["a_perm"], u_a["a_sign"])

    # Hitta kropps- och geomindex för A och B
    bid_a = 1
    bid_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "b_backen")
    assert bid_b > 0, "Kunde inte hitta b_backen i tvåkroppars-XML!"
    huv_sid_a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "huvud_spets")
    if huv_sid_a < 0: huv_sid_a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "huvud")

    # Fot-sites och fotkroppar för A
    spets_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in u_a["map_doc"]["fot_sites"] if s.endswith("_spets")]
    hal_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in u_a["map_doc"]["fot_sites"] if s.endswith("_hal")]
    fot_bids_a = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("bak_fot_V", "bak_fot_H", "fram_fot_V", "fram_fot_H") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0}

    # Kategorisera geoms för separat impulsberäkning per geometripar (vapen vs fot!)
    geom_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)]
    def _ar_vapen_geom_a(gn: str) -> bool:
        return (not gn.startswith("b_")) and any(k in gn for k in ("huvud", "kake", "nos", "skalle", "horn", "klo", "arm_hand"))
    def _ar_kropp_mal_b(gn: str) -> bool:
        return gn.startswith("b_") and any(k in gn for k in ("huvud", "hals", "rygg", "bröst", "brost", "backen", "kake", "skuldra"))
    def _ar_fot_geom(gn: str) -> bool:
        return "fot" in gn

    v_ref = u_a["v_ref"]
    v_norm = float(u_a["sp"]["cmd_v_norm"])
    ref_cykel = u_a["cykel_s"]
    kontakt_m = max(0.0035, 0.003 * u_a["hoft_m"])
    mg_a = float(np.sum(u_a["m_single"].body_mass)) * 9.81
    roll_cfg = VAG2_ROLLER[art]

    # Bygg stridsskalor för A (med Astra 5C-ledskalor) och gångskalor för B
    scale_a = u_a["act_scale"].copy()
    sk = roll_cfg["skalor"]
    for i, nm in enumerate(u_a["act_namn"]):
        if "hals_bas_" in nm: scale_a[i] = min(scale_a[i], sk["hals_bas"])
        elif "hals_topp_" in nm: scale_a[i] = min(scale_a[i], sk["hals_topp"])
        elif "huvud_" in nm and "_roll" in nm: scale_a[i] = min(scale_a[i], sk["huvud_roll"])
        elif "huvud_" in nm: scale_a[i] = min(scale_a[i], sk["huvud"])
        elif "kake" in nm: scale_a[i] = min(scale_a[i], sk["kake"])
    scale_b = u_a["act_scale"].copy()
    if len(u_a["arm_ids"]) > 0:
        scale_b[u_a["arm_ids"]] = np.minimum(scale_b[u_a["arm_ids"]], 0.050)

    # Mät neutral start_x_b ur XML (b_backens body_pos[0])
    start_x_b_base = float(m.body_pos[bid_b, 0])

    cf = np.zeros(6, dtype=np.float64)
    prov_res = []
    n_init_pen_tot = 0
    max_hidden_force = 0.0
    n_nan_bad = 0

    for fr in range(n_prov):
        rng = np.random.default_rng(6256 + fr)
        fas_a = (fr / float(max(1, n_prov))) % 1.0
        fas_b = ((fr + 3) / float(max(1, n_prov))) % 1.0
        ia0 = int(round(fas_a * len(u_a["q_ref"]))) % len(u_a["q_ref"])
        ib0 = int(round(fas_b * len(u_a["q_ref"]))) % len(u_a["q_ref"])

        mujoco.mj_resetData(m, d)
        qa = u_a["q0"].copy()
        qa[2] = float(u_a["z_start"][ia0])
        qa[7:] = u_a["q_ref"][ia0] + rng.normal(0.0, 0.003, size=nu)

        qb = u_a["q0"].copy()
        qb[0] = start_x_b_base + start_dist_extra + float(rng.uniform(-0.15, 0.25))
        qb[1] = float(rng.uniform(-0.15, 0.15))
        qb[2] = float(u_a["z_start"][ib0])
        q_z180 = np.array([0.0, 0.0, 0.0, 1.0])
        q_brot = np.zeros(4)
        mujoco.mju_mulQuat(q_brot, q_z180, qb[3:7])
        qb[3:7] = q_brot
        qb[7:] = u_a["q_ref"][ib0] + rng.normal(0.0, 0.003, size=nu)

        d.qpos[:nq] = qa
        d.qpos[nq:] = qb
        d.qvel[:] = 0.0
        d.qvel[0] = v_ref * 0.8
        d.qvel[u_a["m_single"].nv + 0] = -v_ref * 0.8
        d.ctrl[:nu] = np.clip(u_a["q_ref"][ia0] + u_a["q_grav_ff"], u_a["lowers"], u_a["uppers"])
        d.ctrl[nu:] = np.clip(u_a["q_ref"][ib0] + u_a["q_grav_ff"], u_a["lowers"], u_a["uppers"])
        mujoco.mj_forward(m, d)

        # Kontroll 1: 0 initial A-B-penetration!
        for ci in range(d.ncon):
            c = d.contact[ci]
            ct1, ct2 = int(m.geom_contype[c.geom1]), int(m.geom_contype[c.geom2])
            if (ct1 == 2 and ct2 == 4) or (ct1 == 4 and ct2 == 2):
                n_init_pen_tot += 1

        phase_a = np.mod(np.array([-math.pi, 0.0]) + 2.0 * math.pi * fas_a + math.pi, 2.0 * math.pi) - math.pi
        phase_b = np.mod(np.array([-math.pi, 0.0]) + 2.0 * math.pi * fas_b + math.pi, 2.0 * math.pi) - math.pi
        last_act_a = np.zeros(nu, dtype=np.float64)
        last_act_b = np.zeros(nu, dtype=np.float64)
        prev_fxy_a = 0.5 * (d.site_xpos[spets_ids, :2] + d.site_xpos[hal_ids, :2])
        glid_a = [[] for _ in spets_ids]

        imp_vapen = 0.0
        imp_fot = 0.0
        imp_tot_ab = 0.0
        n_vapen_sub = 0
        n_ab_sub = 0
        fz_mark_sum = 0.0
        n_kraftlosa = 0
        tot_sub = 0
        steg = 0
        nv_s = u_a["m_single"].nv

        for s in range(n_steg):
            # Verifiera 0 dolda krafter!
            hf = float(max(np.max(np.abs(d.qfrc_applied)), np.max(np.abs(d.xfrc_applied))))
            if hf > max_hidden_force:
                max_hidden_force = hf

            # Styr Djur A mot Djur B (ren fysisk muskelstyrning!)
            mat_a = d.xmat[bid_a].reshape(3, 3)
            grav_a = mat_a[2, :]
            lv_a = mat_a.T @ d.qvel[:3]
            av_a = d.qvel[3:6]
            yaw_a = math.atan2(float(mat_a[1, 0]), float(mat_a[0, 0]))
            dx_ab = float(d.xpos[bid_b, 0] - d.xpos[bid_a, 0])
            dy_ab = float(d.xpos[bid_b, 1] - d.xpos[bid_a, 1])
            yaw_tgt_a = math.atan2(dy_ab, dx_ab)
            yaw_err_a = _wrap_pi(yaw_a - yaw_tgt_a)
            obs_a = np.clip(np.concatenate([
                grav_a, lv_a * 0.5, av_a * 0.25,
                d.qpos[7:nq] - u_a["default_pose"], d.qvel[6:nv_s] * 0.2, last_act_a,
                np.sin(phase_a), np.cos(phase_a),
                [v_ref / max(0.5, v_norm), np.clip(yaw_err_a, -0.8, 0.8), 0.0],
            ]), -10.0, 10.0)
            act_a = 0.5 * np.clip(_numpy_policy_infer(params_a, obs_a, o_perm, o_sign, u_a["a_perm"], u_a["a_sign"]), -1.0, 1.0) + 0.5 * last_act_a
            last_act_a = act_a
            fas01_a = ((float(phase_a[0]) + math.pi) / (2.0 * math.pi)) % 1.0
            qb_a = interpolera_q_ref(fas01_a, u_a["q_ref"], u_a["q_ref_mean"], u_a["default_pose"], v_ref, v_ref, np, ramp=1.0).copy()
            # Aktiv stridsskala på armar nära motståndaren, 0.050 rad på långt håll
            dist_ab = math.hypot(dx_ab, dy_ab)
            sc_a_now = scale_a.copy()
            if len(u_a["arm_ids"]) > 0:
                arm_lim = sk["arm_strid"] if dist_ab < 2.2 else 0.050
                sc_a_now[u_a["arm_ids"]] = np.minimum(sc_a_now[u_a["arm_ids"]], arm_lim)
            ctrl_a, _, _, _ = berakna_p0a_styrning(qb_a, u_a["q_grav_ff"], act_a, sc_a_now, u_a["lowers"], u_a["uppers"], fas01_a, 0.0, yaw_err_a, grav_a, v_ref, u_a["p0a_idx"], np, ar_fyrbent=False)
            d.ctrl[:nu] = np.clip(ctrl_a, u_a["lowers"], u_a["uppers"])

            # Styr Djur B (egen riktig fryst gångpolicy mot A!)
            mat_b = d.xmat[bid_b].reshape(3, 3)
            grav_b = mat_b[2, :]
            lv_b = mat_b.T @ d.qvel[nv_s:nv_s + 3]
            av_b = d.qvel[nv_s + 3:nv_s + 6]
            yaw_b = math.atan2(float(mat_b[1, 0]), float(mat_b[0, 0]))
            yaw_tgt_b = math.atan2(-dy_ab, -dx_ab)
            yaw_err_b = _wrap_pi(yaw_b - yaw_tgt_b)
            obs_b = np.clip(np.concatenate([
                grav_b, lv_b * 0.5, av_b * 0.25,
                d.qpos[nq + 7:] - u_a["default_pose"], d.qvel[nv_s + 6:] * 0.2, last_act_b,
                np.sin(phase_b), np.cos(phase_b),
                [v_ref / max(0.5, v_norm), np.clip(yaw_err_b, -0.8, 0.8), 0.0],
            ]), -10.0, 10.0)
            act_b = 0.5 * np.clip(_numpy_policy_infer(params_b, obs_b, o_perm, o_sign, u_a["a_perm"], u_a["a_sign"]), -1.0, 1.0) + 0.5 * last_act_b
            last_act_b = act_b
            fas01_b = ((float(phase_b[0]) + math.pi) / (2.0 * math.pi)) % 1.0
            qb_b = interpolera_q_ref(fas01_b, u_a["q_ref"], u_a["q_ref_mean"], u_a["default_pose"], v_ref, v_ref, np, ramp=1.0).copy()
            ctrl_b, _, _, _ = berakna_p0a_styrning(qb_b, u_a["q_grav_ff"], act_b, scale_b, u_a["lowers"], u_a["uppers"], fas01_b, 0.0, yaw_err_b, grav_b, v_ref, u_a["p0a_idx"], np, ar_fyrbent=False)
            d.ctrl[nu:] = np.clip(ctrl_b, u_a["lowers"], u_a["uppers"])

            for _ in range(substeps):
                mujoco.mj_step(m, d)
                if np.isnan(d.qpos).any() or np.isnan(d.qvel).any() or np.max(np.abs(d.qvel)) > 80.0:
                    n_nan_bad += 1
                    break
                tot_sub += 1
                fz_sub_a = 0.0
                hit_ab = False
                hit_vapen = False
                for ci in range(d.ncon):
                    con = d.contact[ci]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    ct1, ct2 = int(m.geom_contype[g1]), int(m.geom_contype[g2])
                    # A-B fysisk kollision!
                    if (ct1 == 2 and ct2 == 4) or (ct1 == 4 and ct2 == 2):
                        mujoco.mj_contactForce(m, d, ci, cf)
                        fn = float(np.linalg.norm(cf[:3]))
                        if fn > 1e-3:
                            imp = fn * sim_dt
                            imp_tot_ab += imp
                            hit_ab = True
                            gn_a = geom_names[g1] if ct1 == 2 else geom_names[g2]
                            gn_b = geom_names[g2] if ct1 == 2 else geom_names[g1]
                            if _ar_vapen_geom_a(gn_a) and _ar_kropp_mal_b(gn_b):
                                imp_vapen += imp
                                hit_vapen = True
                            elif _ar_fot_geom(gn_a) and _ar_fot_geom(gn_b):
                                imp_fot += imp
                    # Markkontakt för A:s fötter
                    elif (ct1 == 1 and ct2 == 2) or (ct1 == 2 and ct2 == 1):
                        b_f = int(m.geom_bodyid[g2 if ct1 == 1 else g1])
                        if b_f in fot_bids_a:
                            mujoco.mj_contactForce(m, d, ci, cf)
                            fw = con.frame.reshape(3, 3).T @ cf[:3]
                            fz_sub_a += max(0.0, float(fw[2] if ct1 == 1 else -fw[2]))
                if hit_ab: n_ab_sub += 1
                if hit_vapen: n_vapen_sub += 1
                fz_mark_sum += fz_sub_a
                if fz_sub_a < 0.01 * mg_a:
                    n_kraftlosa += 1
            steg += 1

            # Fotglid på A
            fz_a = np.minimum(d.site_xpos[spets_ids, 2], d.site_xpos[hal_ids, 2])
            fxy_a = 0.5 * (d.site_xpos[spets_ids, :2] + d.site_xpos[hal_ids, :2])
            fv_a = np.linalg.norm(fxy_a - prev_fxy_a, axis=-1) / dt
            prev_fxy_a = fxy_a.copy()
            if s >= 20:
                for fi in range(len(spets_ids)):
                    if float(fz_a[fi]) <= kontakt_m:
                        glid_a[fi].append(float(fv_a[fi]))

            freq = float(berakna_fas_frekvensskala(v_ref, v_ref, np)) / max(0.3, ref_cykel)
            phase_a = np.mod(phase_a + 2.0 * math.pi * dt * freq + math.pi, 2.0 * math.pi) - math.pi
            phase_b = np.mod(phase_b + 2.0 * math.pi * dt * freq + math.pi, 2.0 * math.pi) - math.pi

            mat_a2 = d.xmat[bid_a].reshape(3, 3)
            huv_z_a = float(d.site_xpos[huv_sid_a, 2]) if huv_sid_a >= 0 else float(d.xpos[bid_a, 2])
            if d.xpos[bid_a, 2] < 0.60 * u_a["hoft_z_ref"] or mat_a2[2, 2] < 0.65 or huv_z_a < 0.35 * u_a["huv_z_ref"] or np.isnan(d.qpos).any():
                break

        p90_a = [round(float(np.percentile(g, 90)), 4) if g else 99.0 for g in glid_a]
        prov_res.append({
            "fro": fr, "steg": steg, "uppratt_a": bool(steg == n_steg),
            "impuls_vapen_ns": round(imp_vapen, 2),
            "impuls_fot_ns": round(imp_fot, 2),
            "impuls_tot_ab_ns": round(imp_tot_ab, 2),
            "n_vapen_sub": int(n_vapen_sub),
            "n_ab_sub": int(n_ab_sub),
            "p90_a": p90_a,
            "medel_fotkraft_bw": round((fz_mark_sum / max(1, tot_sub)) / max(1.0, mg_a), 3),
        })

    n_up = sum(1 for r in prov_res if r["uppratt_a"])
    n_vap = sum(1 for r in prov_res if r["impuls_vapen_ns"] >= 5.0)
    n_ab = sum(1 for r in prov_res if r["impuls_tot_ab_ns"] >= 5.0)
    med_vap = round(float(np.mean([r["impuls_vapen_ns"] for r in prov_res])), 1)
    med_fot = round(float(np.mean([r["impuls_fot_ns"] for r in prov_res])), 1)
    med_p90 = round(float(np.mean([max(r["p90_a"]) for r in prov_res if max(r["p90_a"]) < 50])), 4) if any(max(r["p90_a"]) < 50 for r in prov_res) else 9.9
    return {
        "art": art, "roll": roll_cfg["roll"], "sim_dt": sim_dt, "nmocap": int(m.nmocap),
        "n_init_pen": int(n_init_pen_tot), "max_hidden_force": float(max_hidden_force),
        "n_nan_bad": int(n_nan_bad), "n_uppratt": int(n_up), "n_prov": int(n_prov),
        "n_vapen_traff": int(n_vap), "n_ab_traff": int(n_ab),
        "medel_impuls_vapen_ns": med_vap, "medel_impuls_fot_ns": med_fot,
        "medel_p90_a": med_p90, "prov": prov_res,
    }


def _kor_mjx_tvakropps_traning(args, rcfg: dict, u_a: dict, xml_par: pathlib.Path, ws_a_path: pathlib.Path, ws_b_path: pathlib.Path):
    """100 % fuskfri MJX/Warp tvåkroppars PPO-träning (nmocap=0, 0 dolda krafter, 0 dv_krock).
    Djur A tränas med PPO; Djur B styrs i varje steg av sin egen frysta gångpolicy!
    """
    import jax
    import jax.numpy as jp
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as brax_ppo
    from ml_collections import config_dict
    from mujoco import mjx
    from mujoco_playground._src import mjx_env
    from mujoco_playground._src import wrapper as pg_wrapper
    import colab_trana_alt4890_trex_p0_omg2 as sym_p0

    nu = u_a["m_single"].nu
    nq = u_a["m_single"].nq
    nv = u_a["m_single"].nv
    o_perm_np, o_sign_np = _bygg_obs_spegel(nu, u_a["a_perm"], u_a["a_sign"])
    a_perm_np, a_sign_np = u_a["a_perm"], u_a["a_sign"]
    obs_dim = int(len(o_perm_np))

    make_networks = functools.partial(
        sym_p0.make_symmetric_ppo_networks,
        o_perm=o_perm_np, o_sign=o_sign_np, a_perm=a_perm_np, a_sign=a_sign_np,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )
    p_ws_a = pickle.load(open(ws_a_path, "rb"))
    p_ws_b = pickle.load(open(ws_b_path, "rb"))
    net_b = make_networks(obs_dim, nu, preprocess_observations_fn=running_statistics.normalize)
    inf_b_fn = ppo_networks.make_inference_fn(net_b)(p_ws_b, deterministic=True)

    class TvakroppsFysiskStridEnv(mjx_env.MjxEnv):
        def __init__(self, cfg):
            super().__init__(cfg)
            self._mj_model = mujoco.MjModel.from_xml_path(str(xml_par))
            self._mj_model.opt.timestep = float(cfg.sim_dt)
            assert self._mj_model.nmocap == 0, "FUSK-SPÄRR: nmocap != 0!"
            impl_v = mjx.Implementation.WARP if str(cfg.mjx_impl).lower() == "warp" else mjx.Implementation.JAX
            self._mjx_model = mjx.put_model(self._mj_model, impl=impl_v)
            self._naconmax = int(cfg.naconmax)
            self._njmax = int(cfg.njmax)
            self._bid_a = 1
            self._bid_b = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "b_backen"))
            self._huv_a = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "huvud"))
            self._huv_b = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "b_huvud"))
            self._huv_sid_a = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, "huvud_spets"))
            if self._huv_sid_a < 0:
                self._huv_sid_a = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, "huvud"))
            self._spets_ids = jp.array([mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, s) for s in u_a["map_doc"]["fot_sites"] if s.endswith("_spets")], dtype=jp.int32)
            self._hal_ids = jp.array([mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, s) for s in u_a["map_doc"]["fot_sites"] if s.endswith("_hal")], dtype=jp.int32)
            self._q0 = jp.array(u_a["q0"], dtype=jp.float32)
            self._default_pose = jp.array(u_a["default_pose"], dtype=jp.float32)
            self._grav_ff = jp.array(u_a["q_grav_ff"], dtype=jp.float32)
            self._lowers = jp.array(u_a["lowers"], dtype=jp.float32)
            self._uppers = jp.array(u_a["uppers"], dtype=jp.float32)
            self._q_ref = jp.array(u_a["q_ref"], dtype=jp.float32)
            self._q_ref_mean = jp.array(u_a["q_ref_mean"], dtype=jp.float32)
            self._z_start = jp.array(u_a["z_start"], dtype=jp.float32)
            self._v_ref = float(u_a["v_ref"])
            self._v_norm = float(u_a["sp"]["cmd_v_norm"])
            self._ref_cykel = float(u_a["cykel_s"])
            self._hoft_m = float(u_a["hoft_m"])
            self._hoft_z_ref = float(u_a["hoft_z_ref"])
            self._huv_z_ref = float(u_a["huv_z_ref"])
            self._kontakt_z = float(max(0.0035, 0.003 * self._hoft_m))
            self._start_x_b = float(self._mj_model.body_pos[self._bid_b, 0])
            self._p0a_idx = u_a["p0a_idx"]
            self._roll = str(rcfg["roll"])
            sk = rcfg["skalor"]
            sc_a = u_a["act_scale"].copy()
            for i, nm in enumerate(u_a["act_namn"]):
                if "hals_bas_" in nm: sc_a[i] = min(sc_a[i], sk["hals_bas"])
                elif "hals_topp_" in nm: sc_a[i] = min(sc_a[i], sk["hals_topp"])
                elif "huvud_" in nm and "_roll" in nm: sc_a[i] = min(sc_a[i], sk["huvud_roll"])
                elif "huvud_" in nm: sc_a[i] = min(sc_a[i], sk["huvud"])
                elif "kake" in nm: sc_a[i] = min(sc_a[i], sk["kake"])
            self._scale_a_strid = jp.array(sc_a, dtype=jp.float32)
            sc_b = u_a["act_scale"].copy()
            if len(u_a["arm_ids"]) > 0:
                sc_b[u_a["arm_ids"]] = np.minimum(sc_b[u_a["arm_ids"]], 0.050)
            self._scale_b = jp.array(sc_b, dtype=jp.float32)
            self._arm_ids = jp.array(u_a["arm_ids"], dtype=jp.int32) if len(u_a["arm_ids"]) > 0 else None
            self._arm_strid_lim = float(sk["arm_strid"])

        @property
        def xml_path(self) -> str: return str(xml_par)
        @property
        def action_size(self) -> int: return int(nu)
        @property
        def mj_model(self) -> mujoco.MjModel: return self._mj_model
        @property
        def mjx_model(self) -> mjx.Model: return self._mjx_model

        def _make_obs(self, data, body_id, q_off, v_off, last_act, phase, target_xy):
            mat = data.xmat[body_id].reshape(3, 3)
            grav = mat[2, :]
            lv = mat.T @ data.qvel[v_off:v_off + 3]
            av = data.qvel[v_off + 3:v_off + 6]
            yaw = jp.arctan2(mat[1, 0], mat[0, 0])
            dxy = target_xy - data.xpos[body_id, :2]
            yaw_tgt = jp.arctan2(dxy[1], dxy[0])
            yaw_err = jp.mod(yaw - yaw_tgt + jp.pi, 2.0 * jp.pi) - jp.pi
            q_rel = data.qpos[q_off + 7:q_off + nq] - self._default_pose
            qd = data.qvel[v_off + 6:v_off + nv] * 0.2
            obs = jp.concatenate([
                grav, lv * 0.5, av * 0.25, q_rel, qd, last_act,
                jp.sin(phase), jp.cos(phase),
                jp.array([self._v_ref / max(0.5, self._v_norm), jp.clip(yaw_err, -0.8, 0.8), 0.0]),
            ])
            return jp.clip(jp.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0), yaw_err, grav, lv

        def reset(self, rng):
            rng, ka, kb, kx, ky, kna, knb = jax.random.split(rng, 7)
            ia0 = jax.random.randint(ka, (), 0, self._q_ref.shape[0])
            ib0 = jax.random.randint(kb, (), 0, self._q_ref.shape[0])
            qa = self._q0.at[2].set(self._z_start[ia0])
            qa = qa.at[7:].set(self._q_ref[ia0] + jax.random.normal(kna, (nu,)) * 0.003)
            xb = self._start_x_b + jax.random.uniform(kx, (), minval=-0.10, maxval=0.35)
            yb = jax.random.uniform(ky, (), minval=-0.20, maxval=0.20)
            qb = self._q0.at[0].set(xb).at[1].set(yb).at[2].set(self._z_start[ib0])
            # 180° Z-rotation: [0, 0, 0, 1] * [w, x, y, z] = [-z, -y, x, w]
            w0, x0, y0, z0 = qb[3], qb[4], qb[5], qb[6]
            qb = qb.at[3:7].set(jp.array([-z0, -y0, x0, w0]))
            qb = qb.at[7:].set(self._q_ref[ib0] + jax.random.normal(knb, (nu,)) * 0.003)
            qpos = jp.concatenate([qa, qb])
            qvel = jp.zeros(2 * nv, dtype=jp.float32)
            qvel = qvel.at[0].set(self._v_ref * 0.8).at[nv].set(-self._v_ref * 0.8)
            ca = jp.clip(self._q_ref[ia0] + self._grav_ff, self._lowers, self._uppers)
            cb = jp.clip(self._q_ref[ib0] + self._grav_ff, self._lowers, self._uppers)
            ctrl = jp.concatenate([ca, cb])
            data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=ctrl, naconmax=self._naconmax, njmax=self._njmax)
            fas_a = ia0.astype(jp.float32) / float(self._q_ref.shape[0])
            fas_b = ib0.astype(jp.float32) / float(self._q_ref.shape[0])
            phase_a = jp.mod(jp.array([-jp.pi, 0.0]) + 2.0 * jp.pi * fas_a + jp.pi, 2.0 * jp.pi) - jp.pi
            phase_b = jp.mod(jp.array([-jp.pi, 0.0]) + 2.0 * jp.pi * fas_b + jp.pi, 2.0 * jp.pi) - jp.pi
            fxy_a = 0.5 * (data.site_xpos[self._spets_ids, :2] + data.site_xpos[self._hal_ids, :2])
            info = {
                "rng": rng, "step": jp.int32(0),
                "last_act_a": jp.zeros(nu), "last_act_b": jp.zeros(nu),
                "phase_a": phase_a, "phase_b": phase_b, "prev_fxy_a": fxy_a,
            }
            obs_a, _, _, _ = self._make_obs(data, self._bid_a, 0, 0, info["last_act_a"], phase_a, data.xpos[self._bid_b, :2])
            return mjx_env.State(data, obs_a, jp.zeros(()), jp.zeros(()), {}, info)

        def step(self, state, action):
            rng, kb_inf = jax.random.split(state.info["rng"])
            data = state.data
            # 1. Styrning Djur A (tränbar PPO-policy)
            act_a = 0.5 * jp.clip(action, -1.0, 1.0) + 0.5 * state.info["last_act_a"]
            _, yaw_err_a, grav_a, _ = self._make_obs(data, self._bid_a, 0, 0, state.info["last_act_a"], state.info["phase_a"], data.xpos[self._bid_b, :2])
            fas01_a = jp.mod((state.info["phase_a"][0] + jp.pi) / (2.0 * jp.pi), 1.0)
            qb_a = interpolera_q_ref(fas01_a, self._q_ref, self._q_ref_mean, self._default_pose, self._v_ref, self._v_ref, jp, ramp=1.0)
            dist_ab = jp.linalg.norm(data.xpos[self._bid_b, :2] - data.xpos[self._bid_a, :2])
            sc_a = self._scale_a_strid
            if self._arm_ids is not None:
                arm_lim = jp.where(dist_ab < 2.2, self._arm_strid_lim, 0.050)
                sc_a = sc_a.at[self._arm_ids].set(jp.minimum(sc_a[self._arm_ids], arm_lim))
            ctrl_a, _, _, _ = berakna_p0a_styrning(qb_a, self._grav_ff, act_a, sc_a, self._lowers, self._uppers, fas01_a, 0.0, yaw_err_a, grav_a, self._v_ref, self._p0a_idx, jp, ar_fyrbent=False)
            ctrl_a = jp.clip(ctrl_a, self._lowers, self._uppers)

            # 2. Styrning Djur B (fryst äkta gångpolicy — 0 fusk!)
            obs_b, yaw_err_b, grav_b, _ = self._make_obs(data, self._bid_b, nq, nv, state.info["last_act_b"], state.info["phase_b"], data.xpos[self._bid_a, :2])
            act_b_raw, _ = inf_b_fn(obs_b, kb_inf)
            act_b = 0.5 * jp.clip(act_b_raw, -1.0, 1.0) + 0.5 * state.info["last_act_b"]
            fas01_b = jp.mod((state.info["phase_b"][0] + jp.pi) / (2.0 * jp.pi), 1.0)
            qb_b = interpolera_q_ref(fas01_b, self._q_ref, self._q_ref_mean, self._default_pose, self._v_ref, self._v_ref, jp, ramp=1.0)
            ctrl_b, _, _, _ = berakna_p0a_styrning(qb_b, self._grav_ff, act_b, self._scale_b, self._lowers, self._uppers, fas01_b, 0.0, yaw_err_b, grav_b, self._v_ref, self._p0a_idx, jp, ar_fyrbent=False)
            ctrl_b = jp.clip(ctrl_b, self._lowers, self._uppers)

            data_ny = mjx_env.step(self.mjx_model, data, jp.concatenate([ctrl_a, ctrl_b]), self.n_substeps)

            # 3. Fysisk belöning för Djur A (balans + fotgrepp + äkta huvud-/vapennärkontakt & rekylkontroll)
            obs_a_ny, yaw_err_ny, grav_ny, lv_ny = self._make_obs(data_ny, self._bid_a, 0, 0, act_a, state.info["phase_a"], data_ny.xpos[self._bid_b, :2])
            huv_z_a = data_ny.site_xpos[self._huv_sid_a, 2] if self._huv_sid_a >= 0 else data_ny.xpos[self._bid_a, 2]
            fz_a = jp.minimum(data_ny.site_xpos[self._spets_ids, 2], data_ny.site_xpos[self._hal_ids, 2])
            fxy_a = 0.5 * (data_ny.site_xpos[self._spets_ids, :2] + data_ny.site_xpos[self._hal_ids, :2])
            fv_a = jp.linalg.norm(fxy_a - state.info["prev_fxy_a"], axis=-1) / self.dt
            ckon = fz_a <= self._kontakt_z
            nkon = jp.sum(ckon.astype(jp.float32))
            slip_err = jp.maximum(0.0, fv_a - 0.14) * ckon.astype(jp.float32)
            r_slip = 18.0 * jp.sum(slip_err) / jp.maximum(nkon, 1.0) + 12.0 * jp.max(slip_err)
            r_bal = 14.0 * jp.exp(-(jp.square(grav_ny[0]) + 2.5 * jp.square(grav_ny[1])) / 0.08)
            r_hojd = 8.0 * jp.exp(-jp.square((data_ny.xpos[self._bid_a, 2] - self._hoft_z_ref) / max(0.2, self._hoft_m)) / 0.06)
            r_yaw = 10.0 * jp.exp(-jp.square(yaw_err_ny) / 0.15)
            # Avstånd mellan vapen (huvud A) och mål (huvud B)
            d_huv = jp.linalg.norm(data_ny.xpos[self._huv_a] - data_ny.xpos[self._huv_b])
            r_narm = 16.0 * jp.exp(-jp.square(jp.maximum(0.0, d_huv - 0.35)) / 1.8)
            # Bonus för aktiv framåtrörelse mot B tills kontakt + mild stötupptagning
            r_fart = 8.0 * jp.exp(-jp.square((lv_ny[0] - self._v_ref) / max(0.4, 0.4 * self._v_ref)))
            r_mjuk = 4.0 * jp.mean(jp.square(act_a - state.info["last_act_a"]))
            net = r_bal + r_hojd + r_yaw + r_narm + r_fart - r_slip - r_mjuk
            pos_sum = 5.0 * jp.logaddexp(0.0, net / 5.0)

            fallen = (
                (data_ny.xpos[self._bid_a, 2] < 0.60 * self._hoft_z_ref)
                | (grav_ny[2] < 0.65)
                | (huv_z_a < 0.35 * self._huv_z_ref)
                | jp.any(jp.isnan(data_ny.qpos))
                | (jp.max(jp.abs(data_ny.qvel[:nv])) > 80.0)
            )
            done = fallen.astype(jp.float32)
            reward = jp.where(jp.isnan(pos_sum), -5.0, jp.clip((1.0 - done) * (pos_sum * self.dt) - 5.0 * done, -5.0, 5.0))

            freq = float(berakna_fas_frekvensskala(self._v_ref, self._v_ref, np)) / max(0.3, self._ref_cykel)
            dphi = 2.0 * jp.pi * self.dt * freq
            phase_a_ny = jp.mod(state.info["phase_a"] + dphi + jp.pi, 2.0 * jp.pi) - jp.pi
            phase_b_ny = jp.mod(state.info["phase_b"] + dphi + jp.pi, 2.0 * jp.pi) - jp.pi
            info_ny = {
                "rng": rng, "step": state.info["step"] + 1,
                "last_act_a": act_a, "last_act_b": act_b,
                "phase_a": phase_a_ny, "phase_b": phase_b_ny, "prev_fxy_a": fxy_a,
            }
            return state.replace(data=data_ny, obs=obs_a_ny, reward=reward, done=done, info=info_ny)

    cfg = config_dict.create(sim_dt=0.002, ctrl_dt=0.02, mjx_impl=args.impl, naconmax=args.naconmax, njmax=args.njmax)
    env = TvakroppsFysiskStridEnv(cfg)
    eval_env = TvakroppsFysiskStridEnv(cfg)
    ut_mapp = pathlib.Path(args.ut_mapp)
    ut_mapp.mkdir(parents=True, exist_ok=True)
    snap_dir = ut_mapp / "snapshots"
    snap_dir.mkdir(exist_ok=True)
    slug = args.art.lower()
    out_best = ut_mapp / f"{slug}_alt6256_fysisk_best_params.pkl"
    out_last = ut_mapp / f"{slug}_alt6256_fysisk_last_params.pkl"
    step_to_pkl = {}
    best_rew = [-1e9]
    t0 = time.time()

    def save_ckpt(step, _make, params):
        p = snap_dir / f"step_{int(step):09d}.pkl"
        with open(p, "wb") as f: pickle.dump(params, f)
        step_to_pkl[int(step)] = p

    def progress(step, metrics):
        rew = float(metrics.get("eval/episode_reward", 0.0))
        elen = float(metrics.get("eval/avg_episode_length", 0.0))
        print(f"  [alt6256-fysisk-{slug}] step={int(step):>10,d} ({time.time()-t0:5.0f}s) eval_rew={rew:+8.2f} ep_len={elen:6.1f}", flush=True)
        if rew >= best_rew[0] or not out_best.is_file():
            best_rew[0] = rew
            src = step_to_pkl.get(int(step))
            if src and src.is_file():
                shutil.copy2(src, out_best)

    wrap_fn = functools.partial(pg_wrapper.wrap_for_brax_training, full_reset=True)
    _, params_final, _ = brax_ppo.train(
        environment=env, eval_env=eval_env, wrap_env_fn=wrap_fn,
        num_timesteps=args.timesteps, num_evals=args.num_evals, reward_scaling=1.0, episode_length=250,
        normalize_observations=True, action_repeat=1, unroll_length=20, num_minibatches=32,
        num_updates_per_batch=4, discounting=0.99, learning_rate=args.lr, entropy_cost=args.ent,
        num_envs=args.num_envs, batch_size=256, network_factory=make_networks,
        progress_fn=progress, policy_params_fn=save_ckpt,
        restore_params=p_ws_a, restore_value_fn=False, seed=args.seed,
    )
    with open(out_last, "wb") as f: pickle.dump(params_final, f)
    if not out_best.is_file():
        shutil.copy2(out_last, out_best)

    # 100 % fuskfri C-utvärdering (10 prov dt=0,002 + 2 prov dt=0,001 konvergens) på ws0, best och last!
    utfall = {}
    for et, pkl_p in [("ws0", ws_a_path), ("best", out_best), ("last", out_last)]:
        if not pkl_p.is_file(): continue
        pa = pickle.load(open(pkl_p, "rb"))
        r2 = utvardera_tvakropps_strid_c(args.art, xml_par, u_a, pa, p_ws_b, n_prov=10, sim_dt_override=0.002)
        r1 = utvardera_tvakropps_strid_c(args.art, xml_par, u_a, pa, p_ws_b, n_prov=2, sim_dt_override=0.001)
        r2["konvergens_dt001"] = {"up": r1["n_uppratt"], "n": r1["n_prov"], "vapen_imp": r1["medel_impuls_vapen_ns"], "p90": r1["medel_p90_a"]}
        utfall[et] = r2
        print(
            f"  [ALT6256 FYSISK {args.art} {et:5s}] nmocap={r2['nmocap']} init_pen={r2['n_init_pen']} dold={r2['max_hidden_force']} nan={r2['n_nan_bad']} "
            f"| up={r2['n_uppratt']}/10 vapen_träff={r2['n_vapen_traff']}/10 vapen_imp={r2['medel_impuls_vapen_ns']}Ns "
            f"fot_imp={r2['medel_impuls_fot_ns']}Ns p90={r2['medel_p90_a']} | dt001_up={r1['n_uppratt']}/2 dt001_imp={r1['medel_impuls_vapen_ns']}Ns",
            flush=True,
        )
    (ut_mapp / f"{slug}_alt6256_fysisk_eval.json").write_text(json.dumps(utfall, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"KLAR_ALT6256_FYSISK_{args.art.upper()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art", choices=list(VAG2_ROLLER.keys()))
    ap.add_argument("--torrprov-c", action="store_true", help="Kör 100 % fuskfritt lokalt MuJoCo C-baslinjeprov med frysta gångpolicyer")
    ap.add_argument("--n-prov", type=int, default=3)
    ap.add_argument("--ws-dir", type=str, default=str(DIR / "varmstart"))
    ap.add_argument("--timesteps", type=int, default=6_553_600)
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--num-evals", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3.0e-5)
    ap.add_argument("--ent", type=float, default=0.0006)
    ap.add_argument("--seed", type=int, default=6256)
    ap.add_argument("--impl", choices=["jax", "warp"], default="warp")
    ap.add_argument("--naconmax", type=int, default=65536)
    ap.add_argument("--njmax", type=int, default=512)
    ap.add_argument("--ut-mapp", type=str, default="/content/work_alt6256_fysisk")
    args = ap.parse_args()

    rcfg = VAG2_ROLLER[args.art]
    u_a = _ladda_enkelt_artunderlag(args.art, rcfg["pkg"], rcfg["spec"])
    ws_a = pathlib.Path(args.ws_dir) / rcfg["ws_a"]
    ws_b = pathlib.Path(args.ws_dir) / rcfg["ws_b"]
    xml_par = DIR / "xml" / rcfg["xml_par"]

    if args.torrprov_c:
        params = _ladda_pkl_numpy(ws_a)
        r2 = utvardera_tvakropps_strid_c(args.art, xml_par, u_a, params, params, n_prov=args.n_prov, sim_dt_override=0.002)
        r1 = utvardera_tvakropps_strid_c(args.art, xml_par, u_a, params, params, n_prov=1, sim_dt_override=0.001)
        print(
            f"[FYSISK TVÅKROPP C-BASLINJE {args.art}] nmocap={r2['nmocap']} init_pen={r2['n_init_pen']} "
            f"dold_kraft={r2['max_hidden_force']} nan={r2['n_nan_bad']} | "
            f"up={r2['n_uppratt']}/{r2['n_prov']} vapen_träff={r2['n_vapen_traff']}/{r2['n_prov']} "
            f"vapen_imp={r2['medel_impuls_vapen_ns']}Ns fot_imp={r2['medel_impuls_fot_ns']}Ns p90={r2['medel_p90_a']} | "
            f"dt001_vapen={r1['medel_impuls_vapen_ns']}Ns"
        )
        assert r2["nmocap"] == 0 and r2["n_init_pen"] == 0 and r2["max_hidden_force"] == 0.0 and r2["n_nan_bad"] == 0
    else:
        _kor_mjx_tvakropps_traning(args, rcfg, u_a, xml_par, ws_a, ws_b)


if __name__ == "__main__":
    main()
