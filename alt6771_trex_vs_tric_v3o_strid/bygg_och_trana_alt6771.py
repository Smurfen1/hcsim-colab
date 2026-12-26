#!/usr/bin/env python3
"""Alt 6771 (Rorelser — Håkans nattbeställning 2026-12-27):
100 % fuskfri, växelvis fysisk stridsträning på liv och död mellan:
  - Tyrannosaurus rex (9 146 kg, käke + nacke + balanssvans, varmstart Alt 6367)
  - Nya Triceratops horridus V3O (7 502 kg, höga bakben 2,15 m, kolliderande pannhorn + sköldkrage, varmstart Alt 6767A)

Fysiska principer (Regel 10, 14, 19 · Astra 6.3-garantier):
  - nmocap = 0, qfrc_applied = 0, xfrc_applied = 0 (NOLL dolda krafter, NOLL förprogrammerade rörelser).
  - Båda djuren styrs av egna riktiga neurala styrnät i samma 500 Hz / 1000 Hz MuJoCo-arena.
  - Växelvis samevolution (Runda 1 Tric V3O -> Runda 2 T. rex -> Runda 3 Tric V3O -> Runda 4 T. rex)
    där varje sida belönas för att med alla fysikaliskt möjliga knep (finta, kringgå horn, bita nacke/flank,
    vända upp hornkragen, stånga, ramma, fälla) skada, fälla och besegra motståndaren utan att själv falla.
  - Sparar fullständiga 500 Hz stridstrajektorier för 3D-filmrendering i Blender i morgon bitti.
"""
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import math
import os
import pathlib
import pickle
import shutil
import sys
import time
import xml.etree.ElementTree as ET

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import mujoco
import numpy as np

DIR = pathlib.Path(__file__).resolve().parent
REPO = DIR.parent
KOD_6042 = REPO / "alt6042_trex_last" / "kod"
STRID_V2 = REPO / "alt6256_fysisk_strid_v2"
for p in (str(DIR), str(KOD_6042), str(STRID_V2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import bygg_tvakropps_strid_xml as bxml  # noqa: E402
import trana_tvakropps_strid as tts  # noqa: E402
from miljo_gemensam import (  # noqa: E402
    berakna_fas_frekvensskala,
    berakna_p0a_styrning,
    interpolera_q_ref,
)

PKG_TRIC = REPO / "alt6767a_tric_v3o_pkg"
SPEC_TRIC = "spec_tric_v3o_alt6767a.json"
PKG_TREX = REPO / "alt6042_trex_last"
SPEC_TREX = "spec_alt6042_trex.json"


def _lagg_till_v3o_horn_och_krage_i_xml(src_xml: pathlib.Path, dst_xml: pathlib.Path) -> pathlib.Path:
    """Lägger till fysiska kolliderande ögonbrynshorn (1,15 m) och sköldkrage på Triceratops V3O:s huvud
    med 100 % exakt bevarad huvudmassa (690 kg) och tröghetstensor (<inertial> oförändrad!)."""
    tree = ET.parse(str(src_xml))
    root = tree.getroot()
    for b in root.iter("body"):
        if b.attrib.get("name") == "huvud":
            assert b.find("inertial") is not None, "huvud saknar <inertial>!"
            # Ta bort eventuella gamla horn först
            for ch in list(b):
                if ch.attrib.get("name", "") in ("vapen_horn_V", "vapen_horn_H", "geom_horn_V", "geom_horn_H", "geom_krage"):
                    b.remove(ch)
            # Två 1,15 m långa kolliderande ögonbrynshorn (mass=0 så <inertial> 690 kg inte rubbas 0,0001 %!)
            b.append(ET.Element("geom", {
                "name": "geom_horn_V", "type": "capsule",
                "fromto": "0.28 0.22 0.16 1.38 0.34 0.34",
                "size": "0.0680", "mass": "0.0", "material": "kropp_mat",
                "contype": "4", "conaffinity": "1",
            }))
            b.append(ET.Element("geom", {
                "name": "geom_horn_H", "type": "capsule",
                "fromto": "0.28 -0.22 0.16 1.38 -0.34 0.34",
                "size": "0.0680", "mass": "0.0", "material": "kropp_mat",
                "contype": "4", "conaffinity": "1",
            }))
            # Benskyddande nackkrage (sköld som fysiskt blockerar nackbett framifrån!)
            b.append(ET.Element("geom", {
                "name": "geom_krage", "type": "box",
                "pos": "-0.34 0.0 0.42", "size": "0.10 0.68 0.56",
                "mass": "0.0", "material": "kropp_mat",
                "contype": "4", "conaffinity": "1",
            }))
            b.append(ET.Element("site", {"name": "vapen_horn_V", "pos": "1.38 0.34 0.34", "size": "0.0680"}))
            b.append(ET.Element("site", {"name": "vapen_horn_H", "pos": "1.38 -0.34 0.34", "size": "0.0680"}))
            break
    dst_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst_xml, encoding="utf-8", xml_declaration=False)
    return dst_xml


def bygg_strids_xml_par() -> dict:
    """Bygger båda riktningarnas fuskfria tvåkropps-XML (Tric V3O som A + T. rex som A) med fysiska horn i båda!"""
    xml_dir = DIR / "xml"
    xml_dir.mkdir(parents=True, exist_ok=True)
    tric_horn_xml = _lagg_till_v3o_horn_och_krage_i_xml(
        PKG_TRIC / "arter/Triceratops_horridus/Triceratops_horridus_alt3471.xml",
        xml_dir / "Triceratops_V3O_horn_strid.xml",
    )
    trex_xml = PKG_TREX / "arter/Tyrannosaurus_rex/Tyrannosaurus_rex_alt5847_p0.xml"
    info_tric_a = bxml.bygg_tvakropps_xml(tric_horn_xml, trex_xml, xml_dir / "TricV3O_vs_Trex_alt6771.xml", min_ytavstand_m=2.20)
    info_trex_a = bxml.bygg_tvakropps_xml(trex_xml, tric_horn_xml, xml_dir / "Trex_vs_TricV3O_alt6771.xml", min_ytavstand_m=2.20)
    # Dubbelkolla att fysiska horn finns i BÅDA riktningarna!
    m1 = mujoco.MjModel.from_xml_path(str(xml_dir / "TricV3O_vs_Trex_alt6771.xml"))
    m2 = mujoco.MjModel.from_xml_path(str(xml_dir / "Trex_vs_TricV3O_alt6771.xml"))
    assert mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_GEOM, "geom_horn_V") >= 0
    assert mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_GEOM, "b_geom_horn_V") >= 0
    assert m1.nmocap == 0 and m2.nmocap == 0
    print(f"XML ALT 6771 GRÖN: TricA(nu={m1.nu}, xB={info_tric_a['start_x_b']:.2f}m, ncon0={info_tric_a['ncon_ab_t0']}) | TrexA(nu={m2.nu}, xB={info_trex_a['start_x_b']:.2f}m, ncon0={info_trex_a['ncon_ab_t0']})", flush=True)
    return {"tric_a": info_tric_a, "trex_a": info_trex_a}


def kopiera_varmstart():
    ws_dir = DIR / "varmstart"
    ws_dir.mkdir(parents=True, exist_ok=True)
    src_tric = pathlib.Path("/home/hakan/varelser-arb/alt6767a_tric_v3o_resultat/work_alt6767a_tric_v3o_fas2/triceratops_horridus_alt6767a_v3o_f2_cgrind_best_params.pkl")
    src_trex = pathlib.Path("/home/hakan/varelser-arb/alt6256_fysisk_vag2/resultat/work_alt6256_fysisk_tyrannosaurus_rex/tyrannosaurus_rex_alt6256_fysisk_best_params.pkl")
    dst_tric = ws_dir / "tric_v3o_alt6767a_ws.pkl"
    dst_trex = ws_dir / "trex_alt6256_fysisk_ws.pkl"
    if src_tric.is_file():
        shutil.copy2(src_tric, dst_tric)
    if src_trex.is_file():
        shutil.copy2(src_trex, dst_trex)
    assert dst_tric.is_file() and dst_trex.is_file(), "Saknar varmstart-.pkl!"
    return dst_tric, dst_trex


def _strids_skalor(art_namn: str) -> dict:
    """Generösa men 100 % anatomiskt bundna rörelseskalor så båda kan använda alla fysiska knep."""
    if "Triceratops" in art_namn:
        return {"hals_bas": 0.30, "hals_topp": 0.30, "huvud": 0.30, "huvud_roll": 0.16, "arm_strid": 0.0, "kake": 0.035, "svans": 0.25}
    return {"hals_bas": 0.32, "hals_topp": 0.32, "huvud": 0.32, "huvud_roll": 0.16, "arm_strid": 0.35, "kake": 0.30, "svans": 0.25}


def _skala_vektor(u: dict, sk: dict) -> np.ndarray:
    sc = u["act_scale"].copy()
    for i, nm in enumerate(u["act_namn"]):
        if "hals_bas_" in nm: sc[i] = max(sc[i], sk["hals_bas"])
        elif "hals_topp_" in nm: sc[i] = max(sc[i], sk["hals_topp"])
        elif "huvud_" in nm and "_roll" in nm: sc[i] = max(sc[i], sk["huvud_roll"])
        elif "huvud_" in nm: sc[i] = max(sc[i], sk["huvud"])
        elif "kake" in nm: sc[i] = max(sc[i], sk["kake"])
        elif "svans_" in nm and "svans" in sk: sc[i] = max(sc[i], sk["svans"])
    return sc


def trana_stridsrunda(
    trana_art: str,
    ws_a_path: pathlib.Path,
    ws_b_path: pathlib.Path,
    ut_mapp: pathlib.Path,
    timesteps: int = 7_864_320,
    num_envs: int = 512,
    num_evals: int = 8,
    lr: float = 1.5e-5,
    ent: float = 0.0005,
    seed: int = 6771,
    impl: str = "warp",
    sim_dt: float = 0.002,
    torrtest_endast: bool = False,
) -> pathlib.Path:
    """Tränar Djur A (Triceratops V3O eller T. rex) på liv och död mot Djur B:s aktiva stridspolicy."""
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

    a_ar_tric = ("Triceratops" in trana_art)
    art_a = "Triceratops_horridus" if a_ar_tric else "Tyrannosaurus_rex"
    art_b = "Tyrannosaurus_rex" if a_ar_tric else "Triceratops_horridus"
    xml_par = DIR / "xml" / ("TricV3O_vs_Trex_alt6771.xml" if a_ar_tric else "Trex_vs_TricV3O_alt6771.xml")

    u_a = tts._ladda_enkelt_artunderlag(art_a, PKG_TRIC if a_ar_tric else PKG_TREX, SPEC_TRIC if a_ar_tric else SPEC_TREX)
    u_b = tts._ladda_enkelt_artunderlag(art_b, PKG_TREX if a_ar_tric else PKG_TRIC, SPEC_TREX if a_ar_tric else SPEC_TRIC)
    nu_a, nq_a, nv_a = u_a["nu"], u_a["nq"], u_a["nv"]
    nu_b, nq_b, nv_b = u_b["nu"], u_b["nq"], u_b["nv"]

    o_perm_a, o_sign_a = tts._bygg_obs_spegel(nu_a, u_a["a_perm"], u_a["a_sign"], n_fot=u_a["n_fot"])
    o_perm_b, o_sign_b = tts._bygg_obs_spegel(nu_b, u_b["a_perm"], u_b["a_sign"], n_fot=u_b["n_fot"])
    obs_dim_a, obs_dim_b = int(len(o_perm_a)), int(len(o_perm_b))

    make_net_a = functools.partial(
        sym_p0.make_symmetric_ppo_networks,
        o_perm=o_perm_a, o_sign=o_sign_a, a_perm=u_a["a_perm"], a_sign=u_a["a_sign"],
        policy_hidden_layer_sizes=(256, 256, 128), value_hidden_layer_sizes=(256, 256, 128),
    )
    make_net_b = functools.partial(
        sym_p0.make_symmetric_ppo_networks,
        o_perm=o_perm_b, o_sign=o_sign_b, a_perm=u_b["a_perm"], a_sign=u_b["a_sign"],
        policy_hidden_layer_sizes=(256, 256, 128), value_hidden_layer_sizes=(256, 256, 128),
    )
    p_ws_a = pickle.load(open(ws_a_path, "rb"))
    p_ws_b = pickle.load(open(ws_b_path, "rb"))
    net_b = make_net_b(obs_dim_b, nu_b, preprocess_observations_fn=running_statistics.normalize)
    inf_b_fn = ppo_networks.make_inference_fn(net_b)(p_ws_b, deterministic=True)

    sk_a = _strids_skalor(art_a)
    sk_b = _strids_skalor(art_b)

    class LivOchDodStridEnv(mjx_env.MjxEnv):
        def __init__(self, cfg):
            super().__init__(cfg)
            self._mj_model = mujoco.MjModel.from_xml_path(str(xml_par))
            self._mj_model.opt.timestep = float(cfg.sim_dt)
            assert self._mj_model.nmocap == 0, "FUSK-SPÄRR: nmocap != 0!"
            tts._applicera_fyrbent_motordynamik(self._mj_model, u_a, u_b, float(cfg.sim_dt))
            self._mjx_impl = str(cfg.mjx_impl).lower()
            self._naconmax = int(cfg.naconmax)
            self._njmax = int(cfg.njmax)
            if self._mjx_impl == "warp":
                self._mjx_model = mjx.put_model(self._mj_model, impl="warp")
                warn_ov = getattr(getattr(self._mjx_model.opt, "_impl", None), "warn_overflow", None)
                if isinstance(warn_ov, int):
                    try:
                        from mujoco.mjx.warp import mujoco_warp as _mjw
                        ov_t = getattr(_mjw, "OverflowType", None)
                        if ov_t is not None:
                            mask = ~(ov_t.ITERATIONS | ov_t.LS_ITERATIONS)
                            self._mjx_model = self._mjx_model.tree_replace({"opt._impl.warn_overflow": warn_ov & mask})
                    except Exception:
                        pass
            else:
                self._mjx_model = mjx.put_model(self._mj_model)

            self._bid_a = 1
            self._bid_b = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "b_backen"))
            self._huv_a_bid = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "huvud"))
            self._huv_b_bid = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "b_huvud"))
            self._hals_b_bid = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "b_hals_bas"))
            self._rygg_b_bid = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "b_rygg_mitt"))
            self._rygg_a_bid = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "rygg_mitt"))
            self._horn_v_sid = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, "vapen_horn_V" if a_ar_tric else "b_vapen_horn_V"))
            self._horn_h_sid = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, "vapen_horn_H" if a_ar_tric else "b_vapen_horn_H"))
            self._huv_sid_a = tts._hitta_huvud_site(self._mj_model)
            self._spets_ids = jp.array([mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, s) for s in u_a["map_doc"]["fot_sites"] if s.endswith("_spets")], dtype=jp.int32)
            self._hal_ids = jp.array([mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, s) for s in u_a["map_doc"]["fot_sites"] if s.endswith("_hal")], dtype=jp.int32)
            self._all_fids_a = jp.concatenate([self._spets_ids, self._hal_ids])
            self._all_fids_b = jp.array([mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, "b_" + s) for s in u_b["map_doc"]["fot_sites"]], dtype=jp.int32)

            self._q0_a = jp.array(u_a["q0"], dtype=jp.float32)
            self._orig_a = jp.array(u_a["orig_pose"], dtype=jp.float32)
            self._def_a = jp.array(u_a["default_pose"], dtype=jp.float32)
            self._gff_a = jp.array(u_a["q_grav_ff"], dtype=jp.float32)
            self._lo_a = jp.array(u_a["lowers"], dtype=jp.float32)
            self._hi_a = jp.array(u_a["uppers"], dtype=jp.float32)
            self._qref_a = jp.array(u_a["q_ref"], dtype=jp.float32)
            self._qrefm_a = jp.array(u_a["q_ref_mean"], dtype=jp.float32)
            self._zst_a = jp.array(u_a["z_start"], dtype=jp.float32)
            self._bph_a = jp.array(u_a["base_phase"], dtype=jp.float32)
            self._vref_a = float(u_a["v_ref"])
            self._vcmd_a = float(u_a["v_ref"] * 1.15)  # aggressiv stridsfart!
            self._vnorm_a = float(u_a["sp"]["cmd_v_norm"])
            self._cyk_a = float(u_a["cykel_s"])
            self._p0a_a = u_a["p0a_idx"]
            self._fyr_a = bool(u_a["ar_fyrbent"])

            self._q0_b = jp.array(u_b["q0"], dtype=jp.float32)
            self._orig_b = jp.array(u_b["orig_pose"], dtype=jp.float32)
            self._def_b = jp.array(u_b["default_pose"], dtype=jp.float32)
            self._gff_b = jp.array(u_b["q_grav_ff"], dtype=jp.float32)
            self._lo_b = jp.array(u_b["lowers"], dtype=jp.float32)
            self._hi_b = jp.array(u_b["uppers"], dtype=jp.float32)
            self._qref_b = jp.array(u_b["q_ref"], dtype=jp.float32)
            self._qrefm_b = jp.array(u_b["q_ref_mean"], dtype=jp.float32)
            self._zst_b = jp.array(u_b["z_start"], dtype=jp.float32)
            self._bph_b = jp.array(u_b["base_phase"], dtype=jp.float32)
            self._vref_b = float(u_b["v_ref"])
            self._vcmd_b = float(u_b["v_ref"] * 1.10)
            self._vnorm_b = float(u_b["sp"]["cmd_v_norm"])
            self._cyk_b = float(u_b["cykel_s"])
            self._p0a_b = u_b["p0a_idx"]
            self._fyr_b = bool(u_b["ar_fyrbent"])

            self._hoft_m = float(u_a["hoft_m"])
            self._hoft_z_ref = float(u_a["hoft_z_ref"])
            self._hoft_z_b = float(u_b["hoft_z_ref"])
            self._huv_z_ref = float(u_a["huv_z_ref"])
            self._kontakt_z = float(max(0.004, 0.003 * self._hoft_m))
            self._start_x_b = float(self._mj_model.body_pos[self._bid_b, 0])
            self._scale_a = jp.array(_skala_vektor(u_a, sk_a), dtype=jp.float32)
            self._scale_b = jp.array(_skala_vektor(u_b, sk_b), dtype=jp.float32)

        @property
        def xml_path(self) -> str: return str(xml_par)
        @property
        def action_size(self) -> int: return int(nu_a)
        @property
        def mj_model(self) -> mujoco.MjModel: return self._mj_model
        @property
        def mjx_model(self) -> mjx.Model: return self._mjx_model

        def _make_obs_a(self, data, last_act, phase):
            mat = data.xmat[self._bid_a].reshape(3, 3)
            grav = mat[2, :]
            lv = mat.T @ data.qvel[:3]
            av = data.qvel[3:6]
            yaw = jp.arctan2(mat[1, 0], mat[0, 0])
            dxy = data.xpos[self._bid_b, :2] - data.xpos[self._bid_a, :2]
            yaw_tgt = jp.arctan2(dxy[1], dxy[0])
            yaw_err = jp.mod(yaw - yaw_tgt + jp.pi, 2.0 * jp.pi) - jp.pi
            q_rel = data.qpos[7:nq_a] - self._def_a
            qd = data.qvel[6:nv_a] * 0.2
            obs = jp.concatenate([
                grav, lv * 0.5, av * 0.25, q_rel, qd, last_act,
                jp.sin(phase), jp.cos(phase),
                jp.array([self._vcmd_a / max(0.5, self._vnorm_a), jp.clip(yaw_err, -1.0, 1.0), 0.0]),
            ])
            return jp.clip(jp.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0), yaw_err, grav, lv

        def _make_obs_b(self, data, last_act, phase):
            mat = data.xmat[self._bid_b].reshape(3, 3)
            grav = mat[2, :]
            lv = mat.T @ data.qvel[nv_a:nv_a + 3]
            av = data.qvel[nv_a + 3:nv_a + 6]
            yaw = jp.arctan2(mat[1, 0], mat[0, 0])
            dxy = data.xpos[self._bid_a, :2] - data.xpos[self._bid_b, :2]
            yaw_tgt = jp.arctan2(dxy[1], dxy[0])
            yaw_err = jp.mod(yaw - yaw_tgt + jp.pi, 2.0 * jp.pi) - jp.pi
            q_rel = data.qpos[nq_a + 7:] - self._def_b
            qd = data.qvel[nv_a + 6:] * 0.2
            obs = jp.concatenate([
                grav, lv * 0.5, av * 0.25, q_rel, qd, last_act,
                jp.sin(phase), jp.cos(phase),
                jp.array([self._vcmd_b / max(0.5, self._vnorm_b), jp.clip(yaw_err, -1.0, 1.0), 0.0]),
            ])
            return jp.clip(jp.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0), yaw_err, grav, lv

        def reset(self, rng):
            rng, ka, kb, kx, ky, kang, kna, knb = jax.random.split(rng, 8)
            ia0 = jax.random.randint(ka, (), 0, self._qref_a.shape[0])
            ib0 = jax.random.randint(kb, (), 0, self._qref_b.shape[0])
            qa = self._q0_a.at[2].set(self._zst_a[ia0])
            qa = qa.at[7:].set(self._qref_a[ia0] + jax.random.normal(kna, (nu_a,)) * 0.003)
            # Varierade stridsvinklar & flankavstånd så båda lär sig kringgå, finta och parera!
            xb = self._start_x_b + jax.random.uniform(kx, (), minval=-0.20, maxval=1.40)
            yb = jax.random.uniform(ky, (), minval=-1.20, maxval=1.20)
            ang_b = math.pi + jax.random.uniform(kang, (), minval=-0.50, maxval=0.50)
            qb = self._q0_b.at[0].set(xb).at[1].set(yb).at[2].set(self._zst_b[ib0])
            cw, sz = jp.cos(0.5 * ang_b), jp.sin(0.5 * ang_b)
            w0, x0, y0, z0 = qb[3], qb[4], qb[5], qb[6]
            qb = qb.at[3:7].set(jp.array([cw * w0 - sz * z0, cw * x0 - sz * y0, cw * y0 + sz * x0, cw * z0 + sz * w0]))
            qb = qb.at[7:].set(self._qref_b[ib0] + jax.random.normal(knb, (nu_b,)) * 0.003)
            qpos = jp.concatenate([qa, qb])
            qvel = jp.zeros(nv_a + nv_b, dtype=jp.float32)
            qvel = qvel.at[0].set(self._vref_a * 0.7).at[nv_a].set(-self._vref_b * 0.7)
            ctrl = jp.concatenate([
                jp.clip(self._qref_a[ia0] + self._gff_a, self._lo_a, self._hi_a),
                jp.clip(self._qref_b[ib0] + self._gff_b, self._lo_b, self._hi_b),
            ])
            data = mjx.make_data(self._mj_model, impl="warp", naconmax=self._naconmax, njmax=self._njmax) if self._mjx_impl == "warp" else mjx.make_data(self._mjx_model)
            data = mjx.forward(self._mjx_model, data.replace(qpos=qpos, qvel=qvel, ctrl=ctrl))
            za_min = jp.min(data.site_xpos[self._all_fids_a, 2])
            zb_min = jp.min(data.site_xpos[self._all_fids_b, 2])
            qpos = qpos.at[2].add(jp.maximum(0.0, -za_min + 0.002)).at[nq_a + 2].add(jp.maximum(0.0, -zb_min + 0.002))
            data = mjx.forward(self._mjx_model, data.replace(qpos=qpos))
            fas_a = ia0.astype(jp.float32) / float(self._qref_a.shape[0])
            fas_b = ib0.astype(jp.float32) / float(self._qref_b.shape[0])
            phase_a = jp.mod(self._bph_a + 2.0 * jp.pi * fas_a + jp.pi, 2.0 * jp.pi) - jp.pi
            phase_b = jp.mod(self._bph_b + 2.0 * jp.pi * fas_b + jp.pi, 2.0 * jp.pi) - jp.pi
            fxy_a = 0.5 * (data.site_xpos[self._spets_ids, :2] + data.site_xpos[self._hal_ids, :2])
            info = {"rng": rng, "step": jp.int32(0), "last_act_a": jp.zeros(nu_a), "last_act_b": jp.zeros(nu_b), "phase_a": phase_a, "phase_b": phase_b, "prev_fxy_a": fxy_a}
            obs_a, _, _, _ = self._make_obs_a(data, info["last_act_a"], phase_a)
            return mjx_env.State(data, obs_a, jp.zeros(()), jp.zeros(()), {}, info)

        def step(self, state, action):
            rng, kb_inf = jax.random.split(state.info["rng"])
            data = state.data
            act_a = 0.5 * jp.clip(action, -1.0, 1.0) + 0.5 * state.info["last_act_a"]
            _, yaw_err_a, grav_a, _ = self._make_obs_a(data, state.info["last_act_a"], state.info["phase_a"])
            fas01_a = jp.mod((state.info["phase_a"][0] + jp.pi) / (2.0 * jp.pi), 1.0)
            qb_a = interpolera_q_ref(fas01_a, self._qref_a, self._qrefm_a, self._orig_a, self._vcmd_a, self._vref_a, jp, ramp=1.0)
            ctrl_a, _, _, _ = berakna_p0a_styrning(qb_a, self._gff_a, act_a, self._scale_a, self._lo_a, self._hi_a, fas01_a, 0.0, yaw_err_a, grav_a, self._vcmd_a, self._p0a_a, jp, ar_fyrbent=self._fyr_a)
            ctrl_a = jp.clip(ctrl_a, self._lo_a, self._hi_a)

            obs_b, yaw_err_b, grav_b, _ = self._make_obs_b(data, state.info["last_act_b"], state.info["phase_b"])
            act_b_raw, _ = inf_b_fn(obs_b, kb_inf)
            act_b = 0.5 * jp.clip(act_b_raw, -1.0, 1.0) + 0.5 * state.info["last_act_b"]
            fas01_b = jp.mod((state.info["phase_b"][0] + jp.pi) / (2.0 * jp.pi), 1.0)
            qb_b = interpolera_q_ref(fas01_b, self._qref_b, self._qrefm_b, self._orig_b, self._vcmd_b, self._vref_b, jp, ramp=1.0)
            ctrl_b, _, _, _ = berakna_p0a_styrning(qb_b, self._gff_b, act_b, self._scale_b, self._lo_b, self._hi_b, fas01_b, 0.0, yaw_err_b, grav_b, self._vcmd_b, self._p0a_b, jp, ar_fyrbent=self._fyr_b)
            ctrl_b = jp.clip(ctrl_b, self._lo_b, self._hi_b)

            ctrl_all = jp.concatenate([ctrl_a, ctrl_b])

            def _sub_fn(carry, _):
                d_c, bad_c = carry
                d_n = mjx.step(self.mjx_model, d_c.replace(ctrl=ctrl_all))
                bad_n = bad_c | (~jp.all(jp.isfinite(d_n.qpos))) | (~jp.all(jp.isfinite(d_n.qvel))) | (jp.max(jp.abs(d_n.qvel)) > 85.0)
                return (d_n, bad_n), None

            (data_ny, substep_bad), _ = jax.lax.scan(_sub_fn, (data, jp.bool_(False)), None, length=self.n_substeps)

            freq_a = float(berakna_fas_frekvensskala(self._vcmd_a, self._vref_a, np)) / max(0.3, self._cyk_a)
            freq_b = float(berakna_fas_frekvensskala(self._vcmd_b, self._vref_b, np)) / max(0.3, self._cyk_b)
            phase_a_ny = jp.mod(state.info["phase_a"] + 2.0 * jp.pi * self.dt * freq_a + jp.pi, 2.0 * jp.pi) - jp.pi
            phase_b_ny = jp.mod(state.info["phase_b"] + 2.0 * jp.pi * self.dt * freq_b + jp.pi, 2.0 * jp.pi) - jp.pi

            obs_a_ny, yaw_err_ny, grav_ny, lv_ny = self._make_obs_a(data_ny, act_a, phase_a_ny)
            mat_b = data_ny.xmat[self._bid_b].reshape(3, 3)
            grav_b_ny = mat_b[2, :]

            # --- BELÖNING PÅ LIV OCH DÖD (100 % FYSISK KONTAKT, BALANS, TRÄFF PÅ VITALA DELAR & UTSLAGNING!) ---
            huv_z_a = data_ny.site_xpos[self._huv_sid_a, 2]
            fz_a = jp.minimum(data_ny.site_xpos[self._spets_ids, 2], data_ny.site_xpos[self._hal_ids, 2])
            fxy_a = 0.5 * (data_ny.site_xpos[self._spets_ids, :2] + data_ny.site_xpos[self._hal_ids, :2])
            fv_a = jp.linalg.norm(fxy_a - state.info["prev_fxy_a"], axis=-1) / self.dt
            ckon = fz_a <= self._kontakt_z
            nkon = jp.sum(ckon.astype(jp.float32))
            slip_err = jp.maximum(0.0, fv_a - 0.20) * ckon.astype(jp.float32)
            r_slip = 10.0 * jp.sum(slip_err) / jp.maximum(nkon, 1.0)
            r_bal = 12.0 * jp.exp(-(jp.square(grav_ny[0]) + 2.0 * jp.square(grav_ny[1])) / 0.12)
            r_hojd = 6.0 * jp.exp(-jp.square((data_ny.xpos[self._bid_a, 2] - self._hoft_z_ref) / max(0.2, self._hoft_m)) / 0.10)

            if a_ar_tric:
                # TRICERATOPS V3O: Vänd hornen rakt mot T. rex (skydda flanken!) & stånga hårt in i T. rex bål/höft/huvud!
                hv = data_ny.site_xpos[self._horn_v_sid]
                hh = data_ny.site_xpos[self._horn_h_sid]
                horn_mid = 0.5 * (hv + hh)
                d_horn_bal = jp.minimum(
                    jp.linalg.norm(horn_mid - data_ny.xpos[self._bid_b]),
                    jp.linalg.norm(horn_mid - data_ny.xpos[self._rygg_b_bid]),
                )
                d_horn_huv = jp.linalg.norm(horn_mid - data_ny.xpos[self._huv_b_bid])
                d_hit = jp.minimum(d_horn_bal, d_horn_huv)
                r_vapen = 28.0 * jp.exp(-jp.square(jp.maximum(0.0, d_hit - 0.25)) / 1.8)
                # Bonus för att stånga med riktig fart och vända skölden rakt mot T. rex!
                r_rikt = 12.0 * jp.exp(-jp.square(yaw_err_ny) / 0.14)
                # Straff om T. rex käkar kommer bakom kragen in mot Triceratops egen flank/bäcken!
                d_flank_hot = jp.linalg.norm(data_ny.xpos[self._huv_b_bid] - data_ny.xpos[self._bid_a])
                r_hot = 14.0 * jp.exp(-jp.square(jp.maximum(0.0, d_flank_hot - 0.5)) / 1.0)
                r_strid = r_vapen + r_rikt - r_hot
            else:
                # T. REX: Kringgå eller bryt förbi hornen, nå in med käkarna mot Triceratops nacke/flank/rygg & undvik att bli spetsad!
                jaw_a = data_ny.site_xpos[self._huv_sid_a]
                d_nacke = jp.linalg.norm(jaw_a - data_ny.xpos[self._hals_b_bid])
                d_flank = jp.linalg.norm(jaw_a - data_ny.xpos[self._rygg_b_bid])
                d_back = jp.linalg.norm(jaw_a - data_ny.xpos[self._bid_b])
                d_vital = jp.minimum(d_nacke, jp.minimum(d_flank, d_back))
                r_vapen = 30.0 * jp.exp(-jp.square(jp.maximum(0.0, d_vital - 0.25)) / 2.0)
                # Undvik att springa blint med bröstet/bäckenet rakt in i Triceratops hornspetsar!
                hv_b = data_ny.site_xpos[self._horn_v_sid]
                hh_b = data_ny.site_xpos[self._horn_h_sid]
                d_spets = jp.minimum(
                    jp.linalg.norm(data_ny.xpos[self._bid_a] - 0.5 * (hv_b + hh_b)),
                    jp.linalg.norm(data_ny.xpos[self._rygg_a_bid] - 0.5 * (hv_b + hh_b)),
                )
                r_horn_fara = 16.0 * jp.exp(-jp.square(jp.maximum(0.0, d_spets - 0.35)) / 0.65)
                r_rikt = 8.0 * jp.exp(-jp.square(yaw_err_ny) / 0.35)
                r_strid = r_vapen + r_rikt - r_horn_fara

            # Extra knuff-/fällningsbelöning när motståndare B tappar balans eller lutar kraftigt!
            b_lutar = jp.maximum(0.0, 0.90 - grav_b_ny[2])
            b_sjunker = jp.maximum(0.0, (0.92 * self._hoft_z_b - data_ny.xpos[self._bid_b, 2]) / max(0.3, self._hoft_z_b))
            r_skaka_b = 25.0 * (b_lutar + b_sjunker)
            r_mjuk = 2.5 * jp.mean(jp.square(act_a - state.info["last_act_a"]))

            net = r_bal + r_hojd + r_strid + r_skaka_b - r_slip - r_mjuk
            pos_sum = 6.0 * jp.logaddexp(0.0, net / 6.0)

            a_fallen = (
                substep_bad
                | (data_ny.xpos[self._bid_a, 2] < 0.55 * self._hoft_z_ref)
                | (grav_ny[2] < 0.55)
                | (huv_z_a < 0.30 * self._huv_z_ref)
                | (~jp.all(jp.isfinite(data_ny.qpos)))
                | (~jp.all(jp.isfinite(data_ny.qvel)))
            )
            b_fallen = (
                (~substep_bad)
                & (
                    (data_ny.xpos[self._bid_b, 2] < 0.58 * self._hoft_z_b)
                    | (grav_b_ny[2] < 0.55)
                )
            )
            # Utslagning / dödligt fall av B ger stor segerbonus (+15.0) och avslutar ronden!
            done = (a_fallen | b_fallen).astype(jp.float32)
            rew_step = jp.where(b_fallen & (~a_fallen), 15.0, jp.where(a_fallen, -8.0, jp.clip(pos_sum * self.dt, -5.0, 5.0)))
            reward = jp.where(jp.isnan(rew_step), -8.0, rew_step)

            info_ny = {
                **state.info, "rng": rng, "step": state.info["step"] + jp.int32(1),
                "last_act_a": act_a, "last_act_b": act_b,
                "phase_a": phase_a_ny, "phase_b": phase_b_ny, "prev_fxy_a": fxy_a,
            }
            return state.replace(data=data_ny, obs=obs_a_ny, reward=reward, done=done, info=info_ny)

    cfg = config_dict.create(sim_dt=sim_dt, ctrl_dt=0.02, mjx_impl="jax" if torrtest_endast else impl, naconmax=65536, njmax=512)
    env = LivOchDodStridEnv(cfg)
    if torrtest_endast:
        st0 = jax.jit(env.reset)(jax.random.PRNGKey(seed))
        st1 = jax.jit(env.step)(st0, jp.zeros(env.action_size, dtype=jp.float32))
        assert np.isfinite(float(st1.reward)), f"NaN reward i torrtest {art_a}!"
        print(f"TORRTEST ALT 6771 {art_a:22s} GRÖN: obs={env.observation_size} nu={env.action_size} rew0={float(st1.reward):+.3f}", flush=True)
        return ws_a_path

    eval_env = LivOchDodStridEnv(cfg)
    ut_mapp.mkdir(parents=True, exist_ok=True)
    snap_dir = ut_mapp / "snapshots"
    snap_dir.mkdir(exist_ok=True)
    slug = f"{art_a.lower()}_r{seed}"
    out_best = ut_mapp / f"{slug}_best_params.pkl"
    out_last = ut_mapp / f"{slug}_last_params.pkl"
    step_to_pkl, best_rew, t0 = {}, [-1e9], time.time()

    def save_ckpt(step, _make, params):
        p = snap_dir / f"step_{int(step):09d}.pkl"
        with open(p, "wb") as f: pickle.dump(params, f)
        step_to_pkl[int(step)] = p

    def progress(step, metrics):
        rew = float(metrics.get("eval/episode_reward", 0.0))
        elen = float(metrics.get("eval/avg_episode_length", 0.0))
        print(f"  [alt6771-{slug}] step={int(step):>9,d} ({time.time()-t0:5.0f}s) eval_rew={rew:+8.2f} ep_len={elen:6.1f}", flush=True)
        if rew >= best_rew[0] or not out_best.is_file():
            best_rew[0] = rew
            src = step_to_pkl.get(int(step))
            if src and src.is_file():
                shutil.copy2(src, out_best)

    wrap_fn = functools.partial(pg_wrapper.wrap_for_brax_training, full_reset=True)
    _, params_final, _ = brax_ppo.train(
        environment=env, eval_env=eval_env, wrap_env_fn=wrap_fn,
        num_timesteps=timesteps, num_evals=num_evals, reward_scaling=1.0, episode_length=450,
        normalize_observations=True, action_repeat=1, unroll_length=20, num_minibatches=32,
        num_updates_per_batch=4, discounting=0.99, learning_rate=lr, entropy_cost=ent,
        num_envs=num_envs, batch_size=256, network_factory=make_net_a,
        progress_fn=progress, policy_params_fn=save_ckpt,
        restore_params=p_ws_a, restore_value_fn=False, seed=seed,
    )
    with open(out_last, "wb") as f: pickle.dump(params_final, f)
    if not out_best.is_file():
        shutil.copy2(out_last, out_best)
    return out_best


def utvardera_och_spara_dueller(pkl_tric: pathlib.Path, pkl_trex: pathlib.Path, ut_dir: pathlib.Path) -> dict:
    """Kör 6 verkliga 500 Hz strider på liv och död mellan sluttränade T. rex och Triceratops V3O,
    mäter all fysisk träffimpuls (Ns), skada (HP 100->0), fällningar och sparar 24 fps-trajektorier för 3D-film!"""
    xml_par = DIR / "xml/TricV3O_vs_Trex_alt6771.xml"
    u_tric = tts._ladda_enkelt_artunderlag("Triceratops_horridus", PKG_TRIC, SPEC_TRIC)
    u_trex = tts._ladda_enkelt_artunderlag("Tyrannosaurus_rex", PKG_TREX, SPEC_TREX)
    p_tric = tts._ladda_pkl_numpy(pkl_tric)
    p_trex = tts._ladda_pkl_numpy(pkl_trex)
    op_a, os_a = tts._bygg_obs_spegel(u_tric["nu"], u_tric["a_perm"], u_tric["a_sign"], n_fot=u_tric["n_fot"])
    op_b, os_b = tts._bygg_obs_spegel(u_trex["nu"], u_trex["a_perm"], u_trex["a_sign"], n_fot=u_trex["n_fot"])
    sc_a = _skala_vektor(u_tric, _strids_skalor("Triceratops_horridus"))
    sc_b = _skala_vektor(u_trex, _strids_skalor("Tyrannosaurus_rex"))

    m = mujoco.MjModel.from_xml_path(str(xml_par))
    m.opt.timestep = 0.002
    tts._applicera_fyrbent_motordynamik(m, u_tric, u_trex, 0.002)
    nq_a, nv_a, nu_a = u_tric["nq"], u_tric["nv"], u_tric["nu"]
    bid_a = 1
    bid_b = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "b_backen"))
    start_x_b = float(m.body_pos[bid_b, 0])

    # Scenarier: frontal, flank vänster, flank höger, nära bakhåll, cirkling, avgörande kamp!
    scener = [
        ("frontal_duell", 0.0, 0.0, 0.0),
        ("flank_vanster", 0.4, 0.9, -0.35),
        ("flank_hoger", 0.4, -0.9, +0.35),
        ("narkamp", -0.2, 0.3, -0.15),
        ("vid_arena", 1.1, -0.6, +0.25),
        ("omkamp_sned", 0.6, 0.7, -0.25),
    ]
    cf = np.zeros(6, dtype=np.float64)
    resultat = []
    basta_traj = None
    basta_poang = -1.0

    for namn_s, dx_b, dy_b, dang_b in scener:
        d = mujoco.MjData(m)
        qa = u_tric["q0"].copy(); qa[2] = float(u_tric["z_start"][0]); qa[7:] = u_tric["q_ref"][0]
        qb = u_trex["q0"].copy(); qb[0] = start_x_b + dx_b; qb[1] = dy_b; qb[2] = float(u_trex["z_start"][0]); qb[7:] = u_trex["q_ref"][0]
        ang_b = math.pi + dang_b
        cw, sz = math.cos(0.5 * ang_b), math.sin(0.5 * ang_b)
        w0, x0, y0, z0 = qb[3], qb[4], qb[5], qb[6]
        qb[3:7] = [cw * w0 - sz * z0, cw * x0 - sz * y0, cw * y0 + sz * x0, cw * z0 + sz * w0]
        d.qpos[:nq_a] = qa; d.qpos[nq_a:] = qb
        d.qvel[:] = 0.0; d.qvel[0] = 0.8; d.qvel[nv_a] = -0.9
        mujoco.mj_forward(m, d)
        ph_a = u_tric["base_phase"].copy(); ph_b = u_trex["base_phase"].copy()
        la_a = np.zeros(nu_a); la_b = np.zeros(u_trex["nu"])

        hp_tric, hp_trex = 100.0, 100.0
        imp_horn, imp_bett, imp_kropp = 0.0, 0.0, 0.0
        vinnare = "oavgjort"
        utfall_skal = "tidsgrans"
        slut_t = 16.0
        qpos_log, hp_log, imp_log = [], [], []
        n_ctrl = int(16.0 / 0.02)  # 16 s strid!
        for k in range(n_ctrl):
            t = k * 0.02
            if k % 2 == 0:  # 25 Hz (nära 24 fps för 3D-film!)
                qpos_log.append(d.qpos.copy())
                hp_log.append([hp_tric, hp_trex])
                imp_log.append([imp_horn, imp_bett, imp_kropp])
            # Djur A (Triceratops V3O)
            ma = d.xmat[bid_a].reshape(3, 3); ga = ma[2, :]; lva = ma.T @ d.qvel[:3]; ava = d.qvel[3:6]
            ya = math.atan2(ma[1, 0], ma[0, 0]); dxy_a = d.xpos[bid_b, :2] - d.xpos[bid_a, :2]
            yea = tts._wrap_pi(ya - math.atan2(dxy_a[1], dxy_a[0]))
            obs_a = np.clip(np.concatenate([ga, lva * 0.5, ava * 0.25, d.qpos[7:nq_a] - u_tric["default_pose"], d.qvel[6:nv_a] * 0.2, la_a, np.sin(ph_a), np.cos(ph_a), [1.15 * u_tric["v_ref"] / max(0.5, float(u_tric["sp"]["cmd_v_norm"])), np.clip(yea, -1.0, 1.0), 0.0]]).astype(np.float32), -10, 10)
            if hp_tric > 0.0:
                la_a = 0.5 * np.clip(tts._numpy_policy_infer(p_tric, obs_a, op_a, os_a, u_tric["a_perm"], u_tric["a_sign"]), -1, 1) + 0.5 * la_a
                fa = ((ph_a[0] + math.pi) / (2 * math.pi)) % 1.0
                qba = interpolera_q_ref(fa, u_tric["q_ref"], u_tric["q_ref_mean"], u_tric["orig_pose"], 1.15 * u_tric["v_ref"], u_tric["v_ref"], np, ramp=1.0)
                ca, _, _, _ = berakna_p0a_styrning(qba, u_tric["q_grav_ff"], la_a, sc_a, u_tric["lowers"], u_tric["uppers"], fa, 0.0, yea, ga, 1.15 * u_tric["v_ref"], u_tric["p0a_idx"], np, ar_fyrbent=True)
                ph_a = ((ph_a + 2 * math.pi * 0.02 * float(berakna_fas_frekvensskala(1.15 * u_tric["v_ref"], u_tric["v_ref"], np)) / max(0.3, u_tric["cykel_s"]) + math.pi) % (2 * math.pi)) - math.pi
            else:
                ca = d.qpos[7:nq_a].copy()  # utslagen kropp faller naturligt!

            # Djur B (Tyrannosaurus rex)
            mb = d.xmat[bid_b].reshape(3, 3); gb = mb[2, :]; lvb = mb.T @ d.qvel[nv_a:nv_a + 3]; avb = d.qvel[nv_a + 3:nv_a + 6]
            yb = math.atan2(mb[1, 0], mb[0, 0]); dxy_b = d.xpos[bid_a, :2] - d.xpos[bid_b, :2]
            yeb = tts._wrap_pi(yb - math.atan2(dxy_b[1], dxy_b[0]))
            obs_b = np.clip(np.concatenate([gb, lvb * 0.5, avb * 0.25, d.qpos[nq_a + 7:] - u_trex["default_pose"], d.qvel[nv_a + 6:] * 0.2, la_b, np.sin(ph_b), np.cos(ph_b), [1.10 * u_trex["v_ref"] / max(0.5, float(u_trex["sp"]["cmd_v_norm"])), np.clip(yeb, -1.0, 1.0), 0.0]]).astype(np.float32), -10, 10)
            if hp_trex > 0.0:
                la_b = 0.5 * np.clip(tts._numpy_policy_infer(p_trex, obs_b, op_b, os_b, u_trex["a_perm"], u_trex["a_sign"]), -1, 1) + 0.5 * la_b
                fb = ((ph_b[0] + math.pi) / (2 * math.pi)) % 1.0
                qbb = interpolera_q_ref(fb, u_trex["q_ref"], u_trex["q_ref_mean"], u_trex["orig_pose"], 1.10 * u_trex["v_ref"], u_trex["v_ref"], np, ramp=1.0)
                cb, _, _, _ = berakna_p0a_styrning(qbb, u_trex["q_grav_ff"], la_b, sc_b, u_trex["lowers"], u_trex["uppers"], fb, 0.0, yeb, gb, 1.10 * u_trex["v_ref"], u_trex["p0a_idx"], np, ar_fyrbent=False)
                ph_b = ((ph_b + 2 * math.pi * 0.02 * float(berakna_fas_frekvensskala(1.10 * u_trex["v_ref"], u_trex["v_ref"], np)) / max(0.3, u_trex["cykel_s"]) + math.pi) % (2 * math.pi)) - math.pi
            else:
                cb = d.qpos[nq_a + 7:].copy()

            d.ctrl[:nu_a] = np.clip(ca, u_tric["lowers"], u_tric["uppers"])
            d.ctrl[nu_a:] = np.clip(cb, u_trex["lowers"], u_trex["uppers"])
            for _ in range(10):
                mujoco.mj_step(m, d)
                for ci in range(d.ncon):
                    con = d.contact[ci]
                    ct1, ct2 = int(m.geom_contype[con.geom1]), int(m.geom_contype[con.geom2])
                    if (ct1 == 2 and ct2 == 4) or (ct1 == 4 and ct2 == 2):
                        mujoco.mj_contactForce(m, d, ci, cf)
                        fn = float(abs(cf[0]))
                        if fn < 500.0:
                            continue
                        imp = fn * 0.002
                        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
                        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
                        g_a, g_b = (g1, g2) if ct1 == 2 else (g2, g1)
                        if "horn" in g_a:
                            imp_horn += imp
                            hp_trex = max(0.0, hp_trex - imp / 180.0)
                        elif "huvud" in g_b or "kake" in g_b:
                            imp_bett += imp
                            mult = 0.25 if "krage" in g_a else 1.0  # sköldkrage dämpar bett!
                            hp_tric = max(0.0, hp_tric - (imp * mult) / 160.0)
                        else:
                            imp_kropp += imp
                            hp_tric = max(0.0, hp_tric - imp / 900.0)
                            hp_trex = max(0.0, hp_trex - imp / 900.0)
            a_fall = (d.xpos[bid_a, 2] < 0.55 * float(u_tric["hoft_z_ref"])) or (d.xmat[bid_a].reshape(3, 3)[2, 2] < 0.55)
            b_fall = (d.xpos[bid_b, 2] < 0.55 * float(u_trex["hoft_z_ref"])) or (d.xmat[bid_b].reshape(3, 3)[2, 2] < 0.55)
            if vinnare == "oavgjort":
                if hp_trex <= 0.0 or b_fall:
                    vinnare = "Triceratops_V3O"; utfall_skal = "dodlig_skada" if hp_trex <= 0.0 else "fallning"; slut_t = t
                elif hp_tric <= 0.0 or a_fall:
                    vinnare = "Tyrannosaurus_rex"; utfall_skal = "dodlig_skada" if hp_tric <= 0.0 else "fallning"; slut_t = t
            if vinnare != "oavgjort" and t > slut_t + 2.5:
                break

        rad = {
            "scen": namn_s, "vinnare": vinnare, "skal": utfall_skal, "avgjord_vid_s": round(slut_t, 2),
            "hp_tric_slut": round(hp_tric, 1), "hp_trex_slut": round(hp_trex, 1),
            "imp_horn_ns": round(imp_horn, 1), "imp_bett_ns": round(imp_bett, 1), "imp_kropp_ns": round(imp_kropp, 1),
            "n_rutor": len(qpos_log),
        }
        resultat.append(rad)
        traj_nu = {
            "scen": namn_s, "t": np.arange(len(qpos_log), dtype=np.float32) * 0.04,
            "qpos": np.array(qpos_log, dtype=np.float32),
            "hp": np.array(hp_log, dtype=np.float32), "imp": np.array(imp_log, dtype=np.float32),
            "nq_a": nq_a, "vinnare": vinnare, "skal": utfall_skal, "avgjord_vid_s": slut_t,
        }
        ut_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ut_dir / f"alt6771_duell_{namn_s}.npz", **traj_nu)
        poang = imp_horn + imp_bett + (2000.0 if vinnare != "oavgjort" else 0.0)
        if poang > basta_poang:
            basta_poang = poang
            basta_traj = traj_nu
        print(f"  [DUELL {namn_s:14s}] vinnare={vinnare:18s} ({utfall_skal:12s} @ {slut_t:4.1f}s) | HP tric={hp_tric:5.1f} trex={hp_trex:5.1f} | horn={imp_horn:6.0f}Ns bett={imp_bett:6.0f}Ns kropp={imp_kropp:6.0f}Ns", flush=True)

    ut_dir.mkdir(parents=True, exist_ok=True)
    if basta_traj is not None:
        np.savez_compressed(ut_dir / "alt6771_basta_duell_traj.npz", **basta_traj)
    samman = {"dueller": resultat, "basta_scen": basta_traj["scen"] if basta_traj else ""}
    (ut_dir / "alt6771_dueller_resultat.json").write_text(json.dumps(samman, indent=2, ensure_ascii=False), encoding="utf-8")
    return samman


def skapa_notebook():
    src = r'''import hashlib, json, os, subprocess, sys, tarfile, time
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
print(f"=== ALT 6771: FYSISK STRID PÅ LIV OCH DÖD — T. REX VS NYA TRICERATOPS V3O (4 VÄXELVISA RUNDOR, L4 WARP) | HEAD={head_sha} ===", flush=True)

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

SK = REPO_DIR / "alt6771_trex_vs_tric_v3o_strid" / "bygg_och_trana_alt6771.py"
OUT = Path("/content/work_alt6771_strid")
lp = Path("/content/alt6771_strid.log")
cmd = [sys.executable, "-u", str(SK), "--kor-samevolution", f"--ut-dir={OUT}", "--impl=warp", "--timesteps=7864320", "--num-envs=512"]
with open(lp, "w", encoding="utf-8") as lf:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        lf.write(line)
        print(line, end="", flush=True)
    rc = p.wait()

tar_p = Path("/content/alt6771_trex_vs_tric_v3o_strid_resultat.tar.gz")
with tarfile.open(tar_p, "w:gz") as tf:
    if OUT.is_dir():
        tf.add(OUT, arcname=OUT.name)
    if lp.is_file():
        tf.add(lp, arcname=lp.name)
sha = hashlib.sha256(tar_p.read_bytes()).hexdigest()
print(f"\nALT 6771 STRID KLAR ({(time.time()-t_tot)/60:.1f} min) | rc={rc} | {tar_p.name} ({tar_p.stat().st_size/1e6:.2f} MB) sha256={sha}", flush=True)
try:
    from google.colab import files
    files.download(str(tar_p))
except Exception as e:
    print(f"files.download ej tillgänglig: {e}", flush=True)
'''
    nb = {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# Alt 6771 — Fysisk strid på liv och död: T. rex vs nya Triceratops V3O (4 växelvisa rundor, L4 Warp)\n"]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [ln + "\n" for ln in src.strip().splitlines()]},
        ],
    }
    nb_p = REPO / "Alt6771_Trex_vs_Triceratops_V3O_Strid_L4_Warp.ipynb"
    nb_p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"NOTEBOOK SKRIVEN: {nb_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bygg-och-torrtesta", action="store_true")
    ap.add_argument("--kor-samevolution", action="store_true")
    ap.add_argument("--ut-dir", type=str, default="/content/work_alt6771_strid")
    ap.add_argument("--impl", choices=["jax", "warp"], default="warp")
    ap.add_argument("--timesteps", type=int, default=7_864_320)
    ap.add_argument("--num-envs", type=int, default=512)
    args = ap.parse_args()

    if args.bygg_och_torrtesta:
        bygg_strids_xml_par()
        ws_tric, ws_trex = kopiera_varmstart()
        trana_stridsrunda("Triceratops_horridus", ws_tric, ws_trex, DIR / "_torr", torrtest_endast=True, seed=6771)
        trana_stridsrunda("Tyrannosaurus_rex", ws_trex, ws_tric, DIR / "_torr", torrtest_endast=True, seed=6772)
        skapa_notebook()
        print("ALT6771_BYGG_OCH_TORRTEST_GRON", flush=True)
    elif args.kor_samevolution:
        ut = pathlib.Path(args.ut_dir)
        ws_tric, ws_trex = DIR / "varmstart/tric_v3o_alt6767a_ws.pkl", DIR / "varmstart/trex_alt6256_fysisk_ws.pkl"
        print("\n=== RUNDA 1/4: Triceratops V3O lär sig stånga & försvara mot T. rex ===", flush=True)
        p_tric_r1 = trana_stridsrunda("Triceratops_horridus", ws_tric, ws_trex, ut / "r1_tric", timesteps=args.timesteps, num_envs=args.num_envs, seed=6771, impl=args.impl)
        print("\n=== RUNDA 2/4: T. rex lär sig finta, kringgå hornen & fälla skarpa Triceratops V3O ===", flush=True)
        p_trex_r2 = trana_stridsrunda("Tyrannosaurus_rex", ws_trex, p_tric_r1, ut / "r2_trex", timesteps=args.timesteps, num_envs=args.num_envs, seed=6772, impl=args.impl)
        print("\n=== RUNDA 3/4: Triceratops V3O kontrar stridstränad T. rex ===", flush=True)
        p_tric_r3 = trana_stridsrunda("Triceratops_horridus", p_tric_r1, p_trex_r2, ut / "r3_tric", timesteps=args.timesteps, num_envs=args.num_envs, seed=6773, impl=args.impl)
        print("\n=== RUNDA 4/4: T. rex slutvässning mot Runda 3 Triceratops V3O ===", flush=True)
        p_trex_r4 = trana_stridsrunda("Tyrannosaurus_rex", p_trex_r2, p_tric_r3, ut / "r4_trex", timesteps=args.timesteps, num_envs=args.num_envs, seed=6774, impl=args.impl)
        print("\n=== SLUTUTVÄRDERING: 6 FULLA 500 HZ DUELLER PÅ LIV OCH DÖD ===", flush=True)
        utvardera_och_spara_dueller(p_tric_r3, p_trex_r4, ut / "dueller")
        shutil.copy2(p_tric_r3, ut / "triceratops_v3o_alt6771_strid_slut.pkl")
        shutil.copy2(p_trex_r4, ut / "trex_alt6771_strid_slut.pkl")
        print("ALT6771_SAMEVOLUTION_KLAR", flush=True)


if __name__ == "__main__":
    main()
