#!/usr/bin/env python3
"""Alt 3768 (K1 + K2, Rorelser): Google DeepMind mujoco_playground + Brax PPO (0 kr, Apache-2.0)
med samtliga 9 bevisade K1-rotfelsrättningar ur protokoll Alt 3757 + obligatorisk < 1 min CPU-nollgrind före GPU!

K1-rättningar:
1. Golvkalibrerad start-z (d0.qpos[2] -= min(fot_z)) -> 0,0 cm i golvet, ingen golvkatapult!
2. Ingen bakåtdrivande referens på Triceratops + äkta 4-takts skritt-fas [0, pi, 0.5*pi, 1.5*pi].
3. Äkta markvila-gångkurva med 65 % stödfas (0 % studs) + tak på feet_air_time + direkt flygfas-straff.
4. Dödzonsfri fartbelöning (breddad Gaussian + linjär +X-lutning).
5. Ingen dubbelrotering av qvel[3:6] (redan i lokal kroppsram i MuJoCo!).
6. full_reset=True i wrap_for_brax_training så step/fas/last_act/air_time alltid nollas vid fall.
7. Kalibrerad gravitations-förspänning på båda arterna (-0,15 rad T-Rex, -0,08 rad Triceratops),
   men separat _orig_pose (0,0) så vänster ORIGINAL-halva aldrig ärver förspänningen; r_pose mot q_base.
8. Kursterm (yaw) i både observation och r_ang så djuren går spikrakt mot +X.
9. Skärpt K1-grind (260/260 = 5,20 s, +X fart, tvåsidig huvudhöjd 85-115 %, |yaw|<=15°, flyg<=5 %, symmetri)
   + hela 5,20 s (156 rutor @ exakt 30 fps) utan förtida klippning!
"""
from __future__ import annotations

import argparse
import functools
import glob
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, Optional

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
# JAX 0.12+ kompatibilitet för brax 0.14.2 (1 lokal RTX 5080)
if not hasattr(jax, "device_put_replicated"):
    def _dev_put_rep(x, devices):
        return jax.device_put(jax.tree_util.tree_map(lambda a: jp.stack([jp.asarray(a)] * len(devices)), x), devices[0])
    jax.device_put_replicated = _dev_put_rep

import mujoco
from mujoco import mjx
import numpy as np
from ml_collections import config_dict
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as brax_ppo
from mujoco_playground._src import mjx_env
from mujoco_playground._src import wrapper as pg_wrapper

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)

from bygg_mjcf_fran_fysik import bygg_art_mjcf
from exportera_till_rigg import mappa_qpos_till_108_leder
from miljo_gemensam import (
    berakna_fas_frekvensskala,
    berakna_p0a_styrning,
    berakna_q_grav_ff,
    bygg_p0a_styrindex,
    interpolera_q_ref,
    interpolera_root_z_rel,
)

ROT_UE = "/home/hakan/sandbox/pi/n10/varelser-ue"
RIGGKOLL_JSON = os.path.join(ROT_UE, "riggkoll.json")
GALLERI_DIR = "/home/hakan/varelser-arb/alt3471-traningslager/galleri"
EXPORT_DIR = "/home/hakan/varelser-arb/alt3680-export"

# Skärpt hållningsgrind (2026-12-07, Håkans beslut): mot hukande bakben, bakåtlutad bål och sänkt bäcken
GRIND_FYRBENT_MAX_PITCH_GRAD = 5.0
GRIND_TVABENT_MAX_PITCH_GRAD = 10.0
GRIND_MIN_BACKEN_Z_KVOT = 0.92
GRIND_MAX_BAKFOT_DX_KVOT = 0.12
GRIND_MAX_BAKLAR_PITCH_GRAD = 10.0


def kontrollera_grind_g15_riggkoll(art: str, riggkoll_path: str = RIGGKOLL_JSON) -> tuple[bool, list[str]]:
    """Grind G15 (Alt 3920): inga nya rörelseklipp eller ny träning på en art vars rigg är RÖD i riggkoll.json."""
    if not os.path.isfile(riggkoll_path):
        return False, [f"riggkoll.json saknas ({riggkoll_path})"]
    doc = json.load(open(riggkoll_path, encoding="utf-8"))
    for post in doc.get("arter", []):
        if post.get("art") == art:
            dom = str(post.get("dom", "")).upper()
            if dom == "GRON":
                return True, []
            roda = [
                f"{r.get('regel')}: {r.get('text')}"
                for r in post.get("rader", [])
                if str(r.get("status", "")).upper() == "ROD"
            ]
            if not roda:
                roda = [f"dom={dom}"]
            return False, roda
    return False, [f"arten '{art}' saknas i riggkoll.json"]


def mat_hallning_fran_bana(env: "DinoPlaygroundEnv", q_bana: list[np.ndarray]) -> dict:
    """Mäter biologisk hållning mot hukande bakben, bakåtlutad bål och sänkt bäcken relativt neutral vila."""
    m = env.mj_model
    d = mujoco.MjData(m)
    foot_spets = np.array(env._foot_site_ids)
    foot_hal = np.array(env._foot_hal_ids)
    bak_slice = slice(2, 4) if env._ar_fyrbent else slice(0, 2)

    act_namn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(m.nu)]
    bak_lar_idx = [i for i, nm in enumerate(act_namn) if nm in ("act_bak_lar_V_pitch", "act_bak_lar_H_pitch")]

    init_q = np.array(env._init_q, dtype=np.float64)
    d.qpos[:] = init_q
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    mat0 = d.xmat[env._backen_id].reshape(3, 3)
    pb0 = d.xpos[env._backen_id].copy()
    f0_mid = 0.5 * (d.site_xpos[foot_spets] + d.site_xpos[foot_hal])
    f0_bak_lok_x = ((f0_mid - pb0) @ mat0)[bak_slice, 0]
    bak_lar_ref = np.array([init_q[7 + i] for i in bak_lar_idx], dtype=np.float64)

    sl_start = min(25, max(0, len(q_bana) - 1))
    backen_z_kvoter, pitchs, bakfot_dx_lok, bak_lar_diffs = [], [], [], []
    for q in q_bana[sl_start:]:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        mat = d.xmat[env._backen_id].reshape(3, 3)
        pb = d.xpos[env._backen_id]
        backen_z_kvoter.append(float(pb[2]) / max(0.2, env._hoft_z_ref))
        pitchs.append(math.degrees(math.asin(max(-1.0, min(1.0, float(-mat[2, 0]))))))
        fmid = 0.5 * (d.site_xpos[foot_spets] + d.site_xpos[foot_hal])
        flok_x = ((fmid - pb) @ mat)[bak_slice, 0]
        bakfot_dx_lok.append(float(np.mean(flok_x - f0_bak_lok_x)))
        if bak_lar_idx:
            q_bl = np.array([float(q[7 + i]) for i in bak_lar_idx], dtype=np.float64)
            bak_lar_diffs.append(math.degrees(float(np.mean(q_bl - bak_lar_ref))))

    backen_z_kvot = float(np.mean(backen_z_kvoter))
    pitch_med = float(np.mean(pitchs))
    bakfot_dx_m = float(np.mean(bakfot_dx_lok))
    bakfot_dx_kvot = bakfot_dx_m / max(0.2, env._hoft_m)
    bak_lar_pitch_med = float(np.mean(bak_lar_diffs)) if bak_lar_diffs else 0.0
    return {
        "backen_z_kvot": round(backen_z_kvot, 4),
        "pitch_med": round(pitch_med, 2),
        "bakfot_dx_m": round(bakfot_dx_m, 3),
        "bakfot_dx_kvot": round(bakfot_dx_kvot, 4),
        "bak_lar_pitch_med": round(bak_lar_pitch_med, 2),
    }


def utvardera_hallningsgrind(hallning: dict, ar_fyrbent: bool) -> list[str]:
    """Returnerar lista av hållningsfel; tom lista betyder att hållningskravet passerar (GRÖN)."""
    fel = []
    max_pitch = GRIND_FYRBENT_MAX_PITCH_GRAD if ar_fyrbent else GRIND_TVABENT_MAX_PITCH_GRAD
    if abs(hallning["pitch_med"]) > max_pitch:
        fel.append(f"bållutning {hallning['pitch_med']:+.1f}° (>{max_pitch:.0f}°)")
    if hallning["backen_z_kvot"] < GRIND_MIN_BACKEN_Z_KVOT:
        fel.append(
            f"sänkt bäcken {100.0 * hallning['backen_z_kvot']:.1f}% (<{100.0 * GRIND_MIN_BACKEN_Z_KVOT:.0f}%)"
        )
    if abs(hallning["bakfot_dx_kvot"]) > GRIND_MAX_BAKFOT_DX_KVOT:
        fel.append(
            f"hukande bakben (bakfot {100.0 * hallning['bakfot_dx_kvot']:+.1f}% av höfthöjd, "
            f"{hallning['bakfot_dx_m']:+.2f} m; gräns ±{100.0 * GRIND_MAX_BAKFOT_DX_KVOT:.0f}%)"
        )
    if abs(hallning["bak_lar_pitch_med"]) > GRIND_MAX_BAKLAR_PITCH_GRAD:
        fel.append(
            f"hukande baklår {hallning['bak_lar_pitch_med']:+.1f}° (gräns ±{GRIND_MAX_BAKLAR_PITCH_GRAD:.0f}°)"
        )
    return fel


def _gang_fot_hojd(phi: jax.Array, swing_height: float, duty_factor: float = 0.65) -> jax.Array:
    """K1 Fix #3: Äkta gångkurva med >= 65 % platt markvila (z=0) och 35 % mjuk svingbåge (0 % studs!)."""
    u = ((phi + jp.pi) / (2.0 * jp.pi)) % 1.0  # [0, 1)
    swing_frac = 1.0 - duty_factor
    in_swing = u >= duty_factor
    s = jp.clip((u - duty_factor) / max(1e-4, swing_frac), 0.0, 1.0)
    return jp.where(in_swing, swing_height * jp.square(jp.sin(jp.pi * s)), 0.0)


def _make_config(
    sim_dt: float,
    ctrl_dt: float,
    v_min: float,
    v_max: float,
    ar_fyrbent: bool,
    strict_b2: bool = False,
    wz_max: float = 0.0,
    cmd_v_norm: float = 0.0,
) -> config_dict.ConfigDict:
    if ar_fyrbent:
        # Alt 4220: Noll gratispoäng för att stå stilla — verklig fart framåt (9.0 + 4.0) styr träningen!
        scales = config_dict.create(
            alive=1.5,
            tracking_lin_vel=9.0,
            tracking_lin_prog=4.0,
            tracking_ang_vel=2.5,
            feet_phase=2.0,
            feet_air_time=8.0,
            feet_sym=4.0,
            feet_lr_asym=-12.0 if strict_b2 else -4.0,
            feet_min_stod=-20.0 if strict_b2 else 0.0,
            feet_drag=-3.0,
            feet_hang=-3.0,
            feet_flight=-6.0,
            feet_slip=-12.0 if strict_b2 else -2.5,
            feet_sink=-20.0 if strict_b2 else 0.0,
            orientation=-12.0,
            base_height=-3.0,
            head_height=-4.5,
            ang_vel_xy=-0.70,
            lin_vel_z=-1.0,
            pose=-0.8,
            action_rate=-0.03,
            torques=-0.0005,
        )
    else:
        # Alt 4220 / Alt 4532 tvåbenta (balanserad CoM): verklig fart framåt + rak hållning, och vid strict_b2 hård fotglids-/sjunkbroms!
        scales = config_dict.create(
            alive=1.5,
            tracking_lin_vel=15.0 if wz_max > 0.0 else (11.0 if strict_b2 else 9.0),
            tracking_lin_prog=4.0,
            tracking_ang_vel=10.5 if wz_max > 0.0 else 2.5,
            feet_phase=2.5 if strict_b2 else 2.0,
            feet_air_time=7.0 if strict_b2 else 8.0,
            feet_sym=4.0,
            feet_lr_asym=-12.0 if strict_b2 else -4.0,
            feet_min_stod=-30.0 if strict_b2 else 0.0,
            feet_drag=-3.0,
            feet_hang=-3.0,
            feet_flight=-8.0 if wz_max > 0.0 else -6.0,
            feet_slip=-18.0 if strict_b2 else -2.5,
            feet_sink=-60.0 if wz_max > 0.0 else (-34.0 if strict_b2 else 0.0),
            orientation=-34.0 if strict_b2 else -22.0,
            base_height=-14.0,
            head_height=-14.0 if strict_b2 else -10.0,
            ang_vel_xy=-0.70,
            lin_vel_z=-1.0,
            pose=-1.2,
            action_rate=-0.04 if strict_b2 else -0.03,
            torques=-0.0005,
        )
    return config_dict.create(
        ctrl_dt=ctrl_dt,
        sim_dt=sim_dt,
        episode_length=500,
        action_repeat=1,
        v_min=v_min,
        v_max=v_max,
        ar_fyrbent=ar_fyrbent,
        strict_b2=strict_b2,
        wz_max=float(wz_max),
        cmd_v_norm=float(cmd_v_norm) if cmd_v_norm > 0.0 else float(v_max),
        reward_config=config_dict.create(scales=scales),
    )


class DinoPlaygroundEnv(mjx_env.MjxEnv):
    """DeepMind mujoco_playground MjxEnv-adapter med alla K1-rättningar (Alt 3768)."""

    def __init__(
        self,
        map_doc: dict,
        config: config_dict.ConfigDict,
        ref_ga_path: Optional[str] = None,
        anvand_ref_residual: bool = False,
    ):
        super().__init__(config=config)
        self._map_doc = map_doc
        self._xml_path = map_doc["xml"]
        self._mj_model = mujoco.MjModel.from_xml_path(self._xml_path)
        self._mj_model.opt.timestep = float(config.sim_dt)
        # Alt 4255 (Rorelser): Inga dolda Python-massändringar i MuJoCo — exakt samma fysik.json-massor som Rapier i B2!
        self._ar_fyrbent = bool(config.ar_fyrbent)
        act_namn = [mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(self._mj_model.nu)]
        self._act_idx_map = {nm: i for i, nm in enumerate(act_namn)}
        self._ankylo_6296_aktiv = bool(getattr(config, "ankylo_alt6296_motor", False))
        self._ankylo_6296_cfg = None
        if self._ankylo_6296_aktiv:
            _p6296 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ankylo_alt6296_parametrar.json")
            self._ankylo_6296_cfg = json.load(open(_p6296, encoding="utf-8"))
        # Alt 3872: Stärk frambenens bärkraft (+45 %) och framkropp/hals (+35 %) på fyrfotingar mot tungt huvud
        if self._ar_fyrbent:
            _bevara_frc = bool(getattr(config, "bevara_xml_forcerange", False))
            for i, nm in enumerate(act_namn):
                if nm.startswith(("act_fram_", "act_vinge_")):
                    s = 1.45
                elif any(k in nm for k in ("rygg_", "hals_", "huvud")):
                    s = 1.35
                else:
                    s = 1.0
                if s != 1.0:
                    self._mj_model.actuator_gainprm[i, 0] *= s
                    self._mj_model.actuator_biasprm[i, 1] *= s
                    self._mj_model.actuator_biasprm[i, 2] *= s
                    if not _bevara_frc:
                        self._mj_model.actuator_forcerange[i, :] *= s
        # Alt 5119 (Astra P0.1): 0,25° ledmarginal på Triceratops bakre ryggled -> 0,00 % ledövertramp över 247 000 fysikdelsteg
        if map_doc.get("art") == "Triceratops_horridus":
            jid_rygg = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, "rygg_bak_pitch")
            if jid_rygg >= 0:
                self._mj_model.jnt_margin[jid_rygg] = math.radians(0.25)
        # Alt 5465 / Astra Alt 5415 P0.1: samordna motorns hastighetsdämpning (h*kv) med kontaktlösaren
        # (Alt 6362: kan även aktiveras för tvåbenta via config.p01_alla_arter=True; annars oförändrad fryst T. rex!)
        self._orig_armature = self._mj_model.dof_armature.copy()
        if self._ar_fyrbent or bool(getattr(config, "p01_alla_arter", False)):
            m = self._mj_model
            h_dt = float(m.opt.timestep)
            assert (abs(h_dt - 0.002) < 1e-9 or abs(h_dt - 0.001) < 1e-9) and m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            assert m.nv == m.nu + 6 and m.na == 0 and not m.ntendon
            assert np.all(m.dof_damping == 0)
            assert np.all(m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
            assert np.all(m.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)
            assert np.all(m.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED)
            assert np.all(m.actuator_gear[:, 0] == 1)
            joints_p01 = m.actuator_trnid[:, 0]
            assert np.all(m.jnt_type[joints_p01] == mujoco.mjtJoint.mjJNT_HINGE)
            ids_p01 = m.jnt_dofadr[joints_p01]
            assert np.array_equal(ids_p01, np.arange(6, m.nv))
            kv_p01 = -m.actuator_biasprm[:, 2]
            assert np.all(kv_p01 >= 0)
            m.dof_armature[ids_p01] += h_dt * kv_p01
            m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
            mujoco.mj_setConst(m, mujoco.MjData(m))
        _sol_t = float(getattr(config, "solref_kontakt_t", 0.0))
        _sol_z = float(getattr(config, "solref_kontakt_zeta", 1.0))
        if _sol_t > 0.0:
            m = self._mj_model
            _g_mp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "mark_plan")
            assert _g_mp >= 0, "Saknar mark_plan för solref_kontakt_t"
            m.geom_solref[_g_mp] = [_sol_t, _sol_z]
            _c2 = np.where(m.geom_contype == 2)[0]
            assert len(_c2) >= 2, f"För få contype==2 fotsulor: {len(_c2)}"
            m.geom_solref[_c2] = [_sol_t, _sol_z]
            mujoco.mj_setConst(m, mujoco.MjData(m))
        # Alt 5465 / Astra P0.2a: fotkapslar (contype==2) för exakt starthöjdskalibrering efter brus
        fot_k_ids = np.where(self._mj_model.geom_contype == 2)[0]
        self._fot_kapsel_ids = fot_k_ids.astype(np.int32)
        self._fot_kapsel_ids_jp = jp.array(self._fot_kapsel_ids, dtype=jp.int32)
        self._fot_kapsel_r_jp = jp.array(self._mj_model.geom_size[fot_k_ids, 0], dtype=jp.float32) if len(fot_k_ids) else jp.zeros((0,), dtype=jp.float32)
        self._fot_kapsel_hl_jp = jp.array(self._mj_model.geom_size[fot_k_ids, 1], dtype=jp.float32) if len(fot_k_ids) else jp.zeros((0,), dtype=jp.float32)
        self._mjx_impl = str(getattr(self._config, "mjx_impl", "jax")).lower()
        self._naconmax = int(getattr(self._config, "naconmax", 32768))
        self._njmax = int(getattr(self._config, "njmax", 160))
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

        self._hoft_m = float(map_doc["hoft_m"])
        self._backen_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "backen")
        self._huvud_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, "huvud_site")

        fot_sites = map_doc["fot_sites"]
        all_fot_ids = [mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]

        # K1 Fix #1: Nolla bäckenlutning & rygg/hals OCH räkna om d0.qpos[2] så fotundersidan står på exakt z = 0,0 cm!
        d0 = mujoco.MjData(self._mj_model)
        if self._mj_model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self._mj_model, d0, 0)
        if not str(map_doc.get("art", "")).startswith("Infernodrakon"):
            d0.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            for i, nm in enumerate(act_namn):
                if not nm.startswith(("act_bak_", "act_fram_")):
                    d0.qpos[7 + i] = 0.0
        mujoco.mj_forward(self._mj_model, d0)
        if not self._ar_fyrbent:
            # Alt 4399: När key0 hade lutat bäcken (t.ex. -13°) lämnar nollad qpos[3:7] fötterna sneda och bakom CoM.
            # Sätt platt neutral tvåbent stående hållning (bak_fot = -bak_lar) så fötterna står helt plant under CoM.
            sp_ids = [fid for s, fid in zip(fot_sites, all_fot_ids) if s.endswith("_spets")]
            ha_ids = [fid for s, fid in zip(fot_sites, all_fot_ids) if s.endswith("_hal")]
            if sp_ids and ha_ids:
                dz_fot = abs(float(np.mean([d0.site_xpos[i, 2] for i in sp_ids])) - float(np.mean([d0.site_xpos[i, 2] for i in ha_ids])))
                if dz_fot > 0.05:
                    idx_map = {nm: i for i, nm in enumerate(act_namn)}
                    i_lv = idx_map.get("act_bak_lar_V_pitch", -1)
                    i_lh = idx_map.get("act_bak_lar_H_pitch", -1)
                    i_sv = idx_map.get("act_bak_skank_V_pitch", -1)
                    i_sh = idx_map.get("act_bak_skank_H_pitch", -1)
                    i_fv = idx_map.get("act_bak_fot_V_pitch", -1)
                    i_fh = idx_map.get("act_bak_fot_H_pitch", -1)
                    if min(i_lv, i_lh, i_fv, i_fh) >= 0:
                        basta_fel = 1e9
                        basta_th = -0.58
                        for th_deg in np.linspace(-38.0, -10.0, 57):
                            th = math.radians(float(th_deg))
                            for i, nm in enumerate(act_namn):
                                if nm.startswith("act_bak_"):
                                    d0.qpos[7 + i] = 0.0
                            d0.qpos[7 + i_lv] = th
                            d0.qpos[7 + i_lh] = th
                            if i_sv >= 0: d0.qpos[7 + i_sv] = 0.0
                            if i_sh >= 0: d0.qpos[7 + i_sh] = 0.0
                            d0.qpos[7 + i_fv] = -th
                            d0.qpos[7 + i_fh] = -th
                            mujoco.mj_forward(self._mj_model, d0)
                            fmid = 0.5 * (float(np.mean([d0.site_xpos[i, 0] for i in sp_ids])) + float(np.mean([d0.site_xpos[i, 0] for i in ha_ids])))
                            cx = float(d0.subtree_com[1, 0])
                            # +0,10*hoft_m marginal framför CoM tar upp statisk höftfjädring vid grav_ff_ben=0
                            fel = abs(fmid - (cx + 0.10 * self._hoft_m))
                            if fel < basta_fel:
                                basta_fel = fel
                                basta_th = th
                        for i, nm in enumerate(act_namn):
                            if nm.startswith("act_bak_"):
                                d0.qpos[7 + i] = 0.0
                        d0.qpos[7 + i_lv] = basta_th
                        d0.qpos[7 + i_lh] = basta_th
                        d0.qpos[7 + i_fv] = -basta_th
                        d0.qpos[7 + i_fh] = -basta_th
                        mujoco.mj_forward(self._mj_model, d0)
        if str(map_doc.get("art", "")) == "Edmontosaurus":
            # Nivellera bäckenets pitch så både fram- och bakfötter står på marken vid t=0 (undviker 32 cm bakfotsfall)
            fram_ids = [fid for s, fid in zip(fot_sites, all_fot_ids) if s.startswith("fram_") and s.endswith("_spets")]
            bak_ids = [fid for s, fid in zip(fot_sites, all_fot_ids) if s.startswith("bak_") and s.endswith("_spets")]
            if fram_ids and bak_ids:
                xf = float(np.mean([d0.site_xpos[i, 0] for i in fram_ids]))
                zf = float(np.mean([d0.site_xpos[i, 2] for i in fram_ids]))
                xb = float(np.mean([d0.site_xpos[i, 0] for i in bak_ids]))
                zb = float(np.mean([d0.site_xpos[i, 2] for i in bak_ids]))
                dx_fb = xf - xb
                if abs(dx_fb) > 0.2:
                    # Rotation +theta kring +Y lyfter bak (-X) med -theta*dx och sänker fram (+X), så theta = atan2(zf - zb, xf - xb)
                    pitch0 = math.atan2(zf - zb, dx_fb)
                    d0.qpos[3:7] = [math.cos(0.5 * pitch0), 0.0, math.sin(0.5 * pitch0), 0.0]
                    mujoco.mj_forward(self._mj_model, d0)
        z_fot_min = min(float(d0.site_xpos[i, 2]) for i in all_fot_ids)
        d0.qpos[2] -= z_fot_min
        # Alt 6042 (Varelser/Astra 17:03): arter som vilar med öppen mun i GLB (t.ex. T. rex, jnt_range[0] = -16°)
        # ska stå och gå med STÄNGD käke som standard!
        _kake_jid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, "kake_pitch")
        if _kake_jid >= 0 and float(self._mj_model.jnt_range[_kake_jid, 0]) < -1e-4:
            d0.qpos[int(self._mj_model.jnt_qposadr[_kake_jid])] = float(self._mj_model.jnt_range[_kake_jid, 0])
        mujoco.mj_forward(self._mj_model, d0)

        self._init_q = jp.array(d0.qpos, dtype=jp.float32)
        self._hoft_z_ref = float(d0.xpos[self._backen_id, 2])
        self._huvud_z_ref = float(d0.site_xpos[self._huvud_id, 2]) if self._huvud_id >= 0 else self._hoft_z_ref
        # K1 Fix #7: Separat _orig_pose (neutral pose utan gravitations-förspänning) för ORIGINAL-halvan och q_base!
        self._orig_pose = d0.qpos[7:].copy()
        self._orig_pose_jp = jp.array(self._orig_pose, dtype=jp.float32)

        # Alt 4255 + Alt 6504: Statiskt gravitationsstöd (valfritt 4-fots ryggstöd för fyrfotingar via --fyrbent-rygg-stod)
        _fyr_rygg_st = bool(self._ar_fyrbent and getattr(config, "fyrbent_rygg_stod", False))
        q_ff_np = berakna_q_grav_ff(self._mj_model, d0.qpos, fyrbent_rygg_stod=_fyr_rygg_st)
        self._q_grav_ff_np = q_ff_np
        self._q_grav_ff = jp.array(q_ff_np, dtype=jp.float32)
        # Alt 6085 (Varelser 06:54 Borealosuchus-käke): tillåt käkmotorn att dra förbi jnt_range[0] med q_grav_ff
        # så underkäken verkligen hålls stängd mot skallens benstopp (själva jnt_range ändras inte!).
        if "act_kake_pitch" in act_namn:
            _ki = act_namn.index("act_kake_pitch")
            if q_ff_np[_ki] < -1e-4:
                _ny_lo = float(self._orig_pose[_ki] + q_ff_np[_ki] - 0.08)
                if _ny_lo < float(self._mj_model.actuator_ctrlrange[_ki, 0]):
                    self._mj_model.actuator_ctrlrange[_ki, 0] = _ny_lo
                    self._lowers = jp.array(self._mj_model.actuator_ctrlrange[:, 0], dtype=jp.float32)
                    if self._mjx_impl == "warp":
                        self._mjx_model = self._mjx_model.tree_replace({
                            "actuator_ctrlrange": jp.array(self._mj_model.actuator_ctrlrange, dtype=jp.float32)
                        })
                    else:
                        self._mjx_model = self._mjx_model.replace(
                            actuator_ctrlrange=jp.array(self._mj_model.actuator_ctrlrange, dtype=jp.float32)
                        )
        default_ctrl = np.clip(
            self._orig_pose + q_ff_np,
            self._mj_model.actuator_ctrlrange[:, 0],
            self._mj_model.actuator_ctrlrange[:, 1],
        )
        self._default_pose = jp.array(default_ctrl, dtype=jp.float32)

        self._lowers = jp.array(self._mj_model.actuator_ctrlrange[:, 0], dtype=jp.float32)
        self._uppers = jp.array(self._mj_model.actuator_ctrlrange[:, 1], dtype=jp.float32)
        jnt_ids_lim = [int(self._mj_model.actuator_trnid[i, 0]) for i in range(self._mj_model.nu)]
        _jnt_lo_np = np.array([self._mj_model.jnt_range[j, 0] for j in jnt_ids_lim], dtype=np.float32)
        _jnt_hi_np = np.array([self._mj_model.jnt_range[j, 1] for j in jnt_ids_lim], dtype=np.float32)
        self._jnt_lo = jp.array(_jnt_lo_np, dtype=jp.float32)
        self._jnt_hi = jp.array(_jnt_hi_np, dtype=jp.float32)

        # K1 Fix #2 + Alt 6501/6504 (Astra P0): Referens-förlaga med strikt namnmappnings- och ledgränsspärr!
        if anvand_ref_residual and ref_ga_path and os.path.isfile(ref_ga_path):
            _rz = np.load(ref_ga_path, allow_pickle=False)
            _q_np = _rz["q_ref"].astype(np.float32)
            assert _q_np.ndim == 2 and _q_np.shape[1] == len(act_namn), (
                f"STOPP ref_ga kolumnfel i {ref_ga_path}: q_ref={_q_np.shape}, förväntade nu={len(act_namn)}"
            )
            if "act_namn" in _rz:
                _ref_namn = [str(x) for x in _rz["act_namn"]]
                assert _ref_namn == act_namn, (
                    f"STOPP ref_ga ledordning matchar inte XML i {ref_ga_path}: "
                    f"första skillnad vid index {next((i for i, (a, b) in enumerate(zip(_ref_namn, act_namn)) if a != b), -1)}"
                )
            _bad_lo = _q_np < (_jnt_lo_np[None, :] - 1e-4)
            _bad_hi = _q_np > (_jnt_hi_np[None, :] + 1e-4)
            if bool(np.any(_bad_lo) or np.any(_bad_hi)):
                _bad = _bad_lo | _bad_hi
                _f0, _j0 = np.argwhere(_bad)[0]
                raise ValueError(
                    f"STOPP ref_ga utanför jnt_range i {ref_ga_path}: {int(np.sum(_bad))} ogiltiga värden; "
                    f"första: fas={int(_f0)}, led={act_namn[int(_j0)]} ({float(_q_np[_f0, _j0]):.4f} rad, "
                    f"tillåtet [{float(_jnt_lo_np[_j0]):.4f}, {float(_jnt_hi_np[_j0]):.4f}])"
                )
            # Håkans krav 2026-12-27: håll rygg- och halssidovridning i gångmallen lugn så träningen aldrig lär ut huvudsvaj
            _lugn_rygg_max = float(getattr(config, "lugn_rygg_ref_max_rad", 0.0))
            if _lugn_rygg_max > 0.0:
                for _ji, _nm in enumerate(act_namn):
                    if _nm.endswith("_yaw") and any(_nm.startswith(p) for p in ("act_rygg", "act_hals", "act_huvud")):
                        _col = _q_np[:, _ji]
                        _mu = float(np.mean(_col))
                        _amp = float(np.max(np.abs(_col - _mu)))
                        if _amp > _lugn_rygg_max:
                            _q_np[:, _ji] = _mu + (_col - _mu) * (_lugn_rygg_max / _amp)
            _n_ref = int(_q_np.shape[0])
            _v_ref = float(_rz["v_ref"])
            _cykel_s = float(_rz["cykel_s"])
            _rz_rel_np = _rz["root_z_rel"].astype(np.float32) if "root_z_rel" in _rz else np.zeros(_n_ref, dtype=np.float32)
            _dt_ref = _cykel_s / max(1, _n_ref)
            _dq_np = ((np.roll(_q_np, -1, axis=0) - np.roll(_q_np, 1, axis=0)) / (2.0 * _dt_ref)).astype(np.float32)
            _z_start_np = np.zeros(_n_ref, dtype=np.float32)
            _dtmp = mujoco.MjData(self._mj_model)
            for _k in range(_n_ref):
                _dtmp.qpos[:] = d0.qpos
                _dtmp.qpos[7:] = _q_np[_k]
                mujoco.mj_forward(self._mj_model, _dtmp)
                _zmin_k = min(float(_dtmp.site_xpos[fid, 2]) for fid in all_fot_ids)
                _z_start_np[_k] = float(_dtmp.qpos[2]) - _zmin_k + 0.002
            self._q_ref_tab = jp.array(_q_np, dtype=jp.float32)
            self._dq_ref_tab = jp.array(_dq_np, dtype=jp.float32)
            self._q_ref_mean = jp.mean(self._q_ref_tab, axis=0)
            self._ref_v = _v_ref
            self._ref_cykel_s = _cykel_s
            self._ref_duty_factor = float(_rz["duty_factor"]) if "duty_factor" in _rz else None
            self._root_z_rel_tab = jp.array(_rz_rel_np, dtype=jp.float32) if "root_z_rel" in _rz else None
            self._z_start_ref_tab = jp.array(_z_start_np, dtype=jp.float32)
            self._har_ref = True
        else:
            self._q_ref_tab = None
            self._dq_ref_tab = None
            self._q_ref_mean = None
            self._ref_v = 1.5
            self._ref_cykel_s = 1.5
            self._root_z_rel_tab = None
            self._z_start_ref_tab = None
            self._har_ref = False

        # Alt 6504 (Astra P1): förebyggande 10 % mjuk träningsmarginal för observerade fotroll- och svansrotleder
        self._jnt_marg_extra = jp.array(
            [
                0.10 if ((n.startswith("act_bak_fot_") and n.endswith("_roll")) or n == "act_svans_rot_pitch") else 0.0
                for n in act_namn
            ],
            dtype=jp.float32,
        )

        # Alt 4855 (Astras P0.3): ledvis begränsad residual-skala mot varje leds eget rörelseomfång
        # så t.ex. fot-roll (±5°) och höft-roll (±10°) aldrig mättas vid |act|=0,18..0,36!
        if bool(getattr(config, "ledvis_act_scale", True)):
            half_r = 0.5 * (self._mj_model.actuator_ctrlrange[:, 1] - self._mj_model.actuator_ctrlrange[:, 0])
            sc_arr = []
            for i, n in enumerate(act_namn):
                hr = max(0.02, float(half_r[i]))
                if n.startswith(("act_bak_", "act_fram_", "act_vinge_lar_", "act_vinge_skank_", "act_vinge_hand_")):
                    if "roll" in n or "yaw" in n:
                        sc_arr.append(min(0.10, 0.45 * hr))
                    else:
                        sc_arr.append(min(0.24, 0.35 * hr))
                elif n.startswith("act_arm_"):
                    # Alt 5845/5835: Riktiga aktiva armar, händer och klor (fri följsam rörelse inom ledomrade_grader)
                    sc_arr.append(min(0.45, 0.55 * hr))
                elif any(k in n for k in ("hals", "svans", "huvud")):
                    # Alt 5835/5736: Följsam, levande hals- och svansrörelse (aldrig stelnad 3-graders låsning)
                    sc_arr.append(min(0.22, 0.40 * hr))
                else:
                    sc_arr.append(min(0.08, 0.35 * hr))
            if self._ar_fyrbent and map_doc.get("art") == "Triceratops_horridus":
                # Alt 5465 / Astra P0.2: exakt verifierad likformig dämpning x 0,40 (10/10 rak, 10/10 Grind 11, 5/5 rask!)
                sc_arr = [v * 0.40 for v in sc_arr]
            elif self._ar_fyrbent and bool(getattr(config, "alt6965_universell", False)) and float(map_doc.get("massa_kg", 0.0)) >= 2000.0:
                # Alt 6965: samma mjuka, tunga 0,45x-dämpning på samtliga tunga fyrbenta elefantgångsjättar (t.ex. 10,5 t Edmontosaurus)
                # så policyn inte kan kasta frambenen i 4 BW-studs eller stegra sig!
                sc_arr = [v * 0.45 for v in sc_arr]
            self._act_scale = jp.array(sc_arr, dtype=jp.float32)
            self._pose_w = jp.array(
                [
                    0.25 if n.startswith("act_arm_")
                    else (0.80 if any(k in n for k in ("huvud", "hals", "svans"))
                    else (2.2 if "rygg" in n
                    else (2.5 if ("roll" in n or "yaw" in n) else 0.60)))
                    for n in act_namn
                ],
                dtype=jp.float32,
            )
            # Alt 5888 (Astra 6.3) + Alt 6042 (Varelser): Lugna dinosauriearmar och stängd käke under ostörd gång
            # (pose_w 3.0 överarm/underarm, 4.0 hand/klo och käke; armar återgår till 0.25 under 0,8 s efter knuff).
            self._pose_w_lugn = jp.array(
                [
                    4.0 if (n.startswith(("act_arm_hand_", "act_arm_klo_")) or n == "act_kake_pitch")
                    else (3.0 if n.startswith("act_arm_")
                    else float(self._pose_w[i]))
                    for i, n in enumerate(act_namn)
                ],
                dtype=jp.float32,
            )
            self._kake_stangd_rad = (
                float(self._orig_pose[act_namn.index("act_kake_pitch")])
                if "act_kake_pitch" in act_namn
                else 0.0
            )
            arm_act_ids = [i for i, n in enumerate(act_namn) if n.startswith("act_arm_")]
            self._arm_act_ids = jp.array(arm_act_ids, dtype=jp.int32) if arm_act_ids else None
            self._hals_bas_idx = act_namn.index("act_hals_bas_pitch") if "act_hals_bas_pitch" in act_namn else -1
            self._jnt_lim_mask = jp.array(
                [0.0 if n == "act_kake_pitch" else 1.0 for n in act_namn],
                dtype=jp.float32,
            )
        else:
            self._act_scale = jp.array(
                [0.48 if n.startswith(("act_bak_", "act_fram_", "act_vinge_lar_", "act_vinge_skank_", "act_vinge_hand_")) else 0.06 for n in act_namn],
                dtype=jp.float32,
            )
            self._pose_w = jp.array(
                [
                    3.5 if any(k in n for k in ("huvud", "hals", "rygg"))
                    else (1.5 if ("roll" in n or "yaw" in n) else 0.15)
                    for n in act_namn
                ],
                dtype=jp.float32,
            )
            self._pose_w_lugn = self._pose_w
            self._arm_act_ids = None
            self._hals_bas_idx = act_namn.index("act_hals_bas_pitch") if "act_hals_bas_pitch" in act_namn else -1
            self._jnt_lim_mask = jp.array(
                [0.0 if n == "act_kake_pitch" else 1.0 for n in act_namn],
                dtype=jp.float32,
            )

        # Alt 4855 (Astras P1/arkitektur): exakt V<->H spegelsymmetri-mappning för handling och observation
        # q_H_pitch = +q_V_pitch, q_H_roll = -q_V_roll, q_H_yaw = -q_V_yaw; mittlinje roll/yaw byter tecken!
        idx_a = {n: i for i, n in enumerate(act_namn)}
        a_perm = list(range(len(act_namn)))
        a_sign = [1.0] * len(act_namn)
        for i, n in enumerate(act_namn):
            if "_V_" in n and n.replace("_V_", "_H_") in idx_a:
                a_perm[i] = idx_a[n.replace("_V_", "_H_")]
                a_sign[i] = -1.0 if ("_roll" in n or "_yaw" in n) else 1.0
            elif "_H_" in n and n.replace("_H_", "_V_") in idx_a:
                a_perm[i] = idx_a[n.replace("_H_", "_V_")]
                a_sign[i] = -1.0 if ("_roll" in n or "_yaw" in n) else 1.0
            else:
                a_sign[i] = -1.0 if ("_roll" in n or "_yaw" in n) else 1.0
        self._spegel_act_perm = np.array(a_perm, dtype=np.int32)
        self._spegel_act_sign = np.array(a_sign, dtype=np.float32)
        self._anvand_p0a_styrning = bool(getattr(config, "anvand_p0a_styrning", False))

        # K1 Fix #2 & #3: Diagonal fyrfotatakt (FR+RL resp. FL+RR, exakt i linje med q_ref) med 62 % stödfas!
        if self._ar_fyrbent:
            grupper = [
                [s for s in fot_sites if ("fram_" in s or "vinge_hand_" in s) and "_H_" in s],  # FR
                [s for s in fot_sites if ("fram_" in s or "vinge_hand_" in s) and "_V_" in s],  # FL
                [s for s in fot_sites if "bak_" in s and "_H_" in s],   # RR
                [s for s in fot_sites if "bak_" in s and "_V_" in s],   # RL
            ]
            # Alt 3857 / Alt 4399 / Alt 5119 (Astra P0.5): Diagonal fyrfotatakt med NPZ-filens faktiska duty_factor!
            if str(map_doc.get("art", "")).startswith("Infernodrakon"):
                # Lånat (Smyth m.fl. 2025, doi:10.1016/j.cub.2025.04.017, KALLOR.md c0ecf82f): passgång (FR+RR & FL+RL ihop)
                self._base_phase = jp.array([-jp.pi, 0.0, -jp.pi, 0.0], dtype=jp.float32)
            elif bool(getattr(config, "alt6867_elefant_fas", False)):
                # Alt 6867/6886 (Håkans beslut 2026-12-27): 4-takts elefantgång (RL 0.25 -> FL 0.50 -> RR 0.75 -> FR 0.00),
                # 100 % V/H-spegelsymmetrisk och med phase[0] (FR) == -pi så fas_01(t=0) == 0.00!
                self._base_phase = jp.array([-jp.pi, 0.0, -0.5 * jp.pi, 0.5 * jp.pi], dtype=jp.float32)
            else:
                self._base_phase = jp.array([-jp.pi, 0.0, 0.0, -jp.pi], dtype=jp.float32)
            self._duty_factor = float(self._ref_duty_factor) if getattr(self, "_ref_duty_factor", None) is not None else 0.62
        else:
            grupper = [
                [s for s in fot_sites if "_V_" in s],  # L
                [s for s in fot_sites if "_H_" in s],  # R
            ]
            # Alt 4399: [-pi, 0] ger fas_01 = ((phase[0] + pi)/(2*pi)) % 1 == 0,0 på vänster (stödstart) och 0,5 på höger!
            self._base_phase = jp.array([-jp.pi, 0.0], dtype=jp.float32)
            self._duty_factor = float(self._ref_duty_factor) if getattr(self, "_ref_duty_factor", None) is not None else 0.62
        self._p0a_idx = bygg_p0a_styrindex(
            act_namn,
            mj_model=self._mj_model,
            ref_cykel_s=float(getattr(self, "_ref_cykel_s", 1.38)),
            duty_factor=float(self._duty_factor),
        )

        if map_doc.get("art")=="Edmontosaurus" and self._har_ref and self._anvand_p0a_styrning and not map_doc.get("fot_bredd_frigang_mm"):
            from miljo_gemensam import prepare
            self._p0a_idx["edmo5684"]=prepare(self)
        self._n_feet = len(grupper)
        self._foot_site_ids = jp.array(
            [mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, g[0]) for g in grupper],
            dtype=jp.int32,
        )
        self._foot_hal_ids = jp.array(
            [mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE, g[-1]) for g in grupper],
            dtype=jp.int32,
        )
        _fyrbent_sving = {"Triceratops_horridus": 0.14097, "Edmontosaurus": 0.16145}
        if self._ar_fyrbent and map_doc.get("art") in _fyrbent_sving:
            self._swing_height = float(_fyrbent_sving[map_doc["art"]])
        else:
            self._swing_height = float(max(0.06, 0.10 * self._hoft_m))
        self._contact_z = (
            float(max(0.0035, 0.003 * self._hoft_m))
            if bool(getattr(config, "strict_b2", False))
            else float(max(0.025, 0.045 * self._hoft_m))
        )
        # Alt 6886: hitta de 4 faktiska bärande fot-geometierna ([FR, FL, RR, RL], t.ex. geom_fram_fot_H)
        # så Alt 6867 stöd-/frigångsstraff mäter exakt fysisk golvkontakt (0 mm vid vila, 4/4 fötter = 100 %)!
        self._har_fot_huvud_geom = False
        if self._ar_fyrbent:
            _fh_ids, _fh_hl, _fh_r = [], [], []
            for _gn in ("geom_fram_fot_H", "geom_fram_fot_V", "geom_bak_fot_H", "geom_bak_fot_V"):
                _gid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_GEOM, _gn)
                if _gid >= 0:
                    _fh_ids.append(_gid)
                    _gtype = int(self._mj_model.geom_type[_gid])
                    _gsz = self._mj_model.geom_size[_gid]
                    if _gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                        _fh_r.append(float(_gsz[0]))
                        _fh_hl.append(float(_gsz[1]))
                    elif _gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                        _fh_r.append(float(_gsz[0]))
                        _fh_hl.append(0.0)
                    else:
                        _fh_r.append(float(_gsz[2]))
                        _fh_hl.append(0.0)
            if len(_fh_ids) == 4:
                self._har_fot_huvud_geom = True
                self._fot_huvud_ids_np = np.array(_fh_ids, dtype=np.int32)
                self._fot_huvud_ids_jp = jp.array(_fh_ids, dtype=jp.int32)
                self._fot_huvud_hl_jp = jp.array(_fh_hl, dtype=jp.float32)
                self._fot_huvud_r_jp = jp.array(_fh_r, dtype=jp.float32)
        self._gait_freq_base = float(1.0 / max(0.85, 2.45 * math.sqrt(max(0.1, self._hoft_m) / 9.81)))
        self._tot_mass = float(np.sum(self._mj_model.body_mass))
        self._tau_norm = float(max(10.0, self._tot_mass * 9.81 * self._hoft_m))
        # Alt 5871 (Rorelser): markkontaktsspärr för armar/händer/klor och svans hos tvåbenta djur
        # (hindrar att lätta arter som Saurornitholestes går på händerna eller att Dromaeosaurus släpar svansen).
        arm_ids = []
        svans_ids = []
        if not self._ar_fyrbent:
            for nm in ("arm_skank_V", "arm_skank_H", "arm_hand_V", "arm_hand_H", "arm_klo_V", "arm_klo_H"):
                bid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, nm)
                if bid >= 0:
                    arm_ids.append(bid)
            for nm in ("svans_mitt", "svans_spets"):
                bid = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, nm)
                if bid >= 0:
                    svans_ids.append(bid)
        self._arm_mark_ids = jp.array(arm_ids, dtype=jp.int32) if arm_ids else None
        self._svans_mark_ids = jp.array(svans_ids, dtype=jp.int32) if svans_ids else None
        # Alt 5888 (Astra 6.3): mät huvudets verkliga pitch för T. rex (bäckenpitch ensam ser inte noslutning!)
        self._huvud_body_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "huvud")
        self._ar_trex_head_pitch = (map_doc.get("art") == "Tyrannosaurus_rex") and (self._huvud_body_id >= 0)
        if self._huvud_body_id >= 0:
            d_hp = mujoco.MjData(self._mj_model)
            d_hp.qpos[:] = np.asarray(self._init_q)
            mujoco.mj_forward(self._mj_model, d_hp)
            _hm_init = d_hp.xmat[self._huvud_body_id].reshape(3, 3)
            self._huvud_pitch_ref = float(_hm_init[2, 0])
            self._huvud_pitch_ref_rad = float(math.atan2(-_hm_init[2, 0], math.hypot(_hm_init[2, 1], _hm_init[2, 2])))
        else:
            self._huvud_pitch_ref = 0.0
            self._huvud_pitch_ref_rad = 0.0
        # Håkans krav 2026-12-27: lugnt synfält i träningen (belöning för stilla världsblick + fria avsiktliga blickar)
        self._huvud_blick_stab_w = float(getattr(config, "huvud_blick_stab_w", 0.0))
        # Alt 6712 / Alt 6723: 50 Hz kopplad hals-/huvud-PD-regulator + träning på fria avsiktliga blickar +-20°
        self._alt6712_hals_stab = bool(getattr(config, "alt6712_hals_stab", False))
        self._alt6712_blick_prob = float(getattr(config, "alt6712_blick_prob", 0.0))
        if self._alt6712_hals_stab:
            import alt6712_hals_regulator as _h6712
            self._alt6712_meta = _h6712.bygg_hals_meta(self._mj_model)
        else:
            self._alt6712_meta = {"giltig": False}
        # Alt 7268 V2 (Runda 8): kinematisk baspose för djup drickhukning (nos till vattenytan ~0,28 m)
        # och omvänd stödfas för äkta växelvis bakåtgång (>=1,5 m) — 100 % oförändrad baspose för framåtgång/stopp!
        _nu_7268 = int(self._mj_model.nu)
        _q_huk = np.zeros(_nu_7268, dtype=np.float32)
        _q_bak = np.zeros(_nu_7268, dtype=np.float32)
        _hals_p_mask = np.zeros(_nu_7268, dtype=bool)
        for _i7268 in range(_nu_7268):
            _nm7268 = mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, _i7268) or ""
            if "bak_skank_" in _nm7268 and "pitch" in _nm7268:
                _q_huk[_i7268] = 0.55
                _q_bak[_i7268] = -0.10
            elif "bak_fot_" in _nm7268 and "pitch" in _nm7268:
                _q_huk[_i7268] = -0.45
                _q_bak[_i7268] = 0.08
            elif "bak_lar_" in _nm7268 and "pitch" in _nm7268:
                _q_huk[_i7268] = 0.25
            elif "rygg_" in _nm7268 and "pitch" in _nm7268:
                _q_huk[_i7268] = 0.26
            elif "hals_" in _nm7268 and "pitch" in _nm7268:
                _q_huk[_i7268] = 0.50
                _hals_p_mask[_i7268] = True
            elif "huvud_pitch" in _nm7268:
                _q_huk[_i7268] = 0.30
                _hals_p_mask[_i7268] = True
            elif "svans_" in _nm7268 and "pitch" in _nm7268:
                _q_huk[_i7268] = -0.08
        self._q_huk_off_7268 = jp.array(_q_huk, dtype=jp.float32)
        self._q_bak_off_7268 = jp.array(_q_bak, dtype=jp.float32)
        self._hals_pitch_mask_7268 = jp.array(_hals_p_mask, dtype=bool)

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def action_size(self) -> int:
        return int(self._mjx_model.nu)

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    def _sample_cmd(self, rng: jax.Array) -> jax.Array:
        k1, k2, k3, k4, k5, k6 = jax.random.split(rng, 6)
        vx = jax.random.uniform(k1, (), minval=float(self._config.v_min), maxval=float(self._config.v_max))
        if bool(getattr(self._config, "alt6965_universell", False)):
            # Alt 6965 (Astra 6.3 universell fartstege per episod):
            # 15 % vila/kryp, 35 % lugn skritt, 30 % rask skritt/lunk, 10 % sväng, 10 % fri
            _vk = jp.float32(float(getattr(self._config, "alt6965_v_kryp", self._config.v_min)))
            _vs = jp.float32(float(getattr(self._config, "alt6965_v_skritt", self._ref_v)))
            _vr = jp.float32(float(getattr(self._config, "alt6965_v_rask", self._config.v_max)))
            _vm = jp.float32(float(self._config.v_max))
            _u65 = jax.random.uniform(k3, ())
            _v_kr = jp.where(jax.random.uniform(k6, ()) < 0.35, jp.float32(0.0), _vk)
            _v_rk = jax.random.uniform(k2, (), minval=_vr, maxval=jp.maximum(_vr + 0.05, _vm))
            vx_sel = jp.where(
                _u65 < 0.15, _v_kr,
                jp.where(
                    _u65 < 0.50, _vs,
                    jp.where(
                        _u65 < 0.80, _v_rk,
                        jp.where(_u65 < 0.90, _vs, vx),
                    ),
                ),
            )
            wz_max_65 = float(getattr(self._config, "wz_max", 0.30))
            wz_konst_65 = jp.where(jax.random.uniform(k5, ()) < 0.5, jp.float32(min(0.22, wz_max_65)), jp.float32(-min(0.22, wz_max_65)))
            wz_raw_65 = jax.random.uniform(k4, (), minval=-wz_max_65, maxval=wz_max_65)
            if bool(getattr(self._config, "alt7268_r8_perfekt", False)):
                # Alt 7268 V2 (Runda 8): full 100 % täckning av hela repertoaren!
                # 14 % bakåtgång (-1,10..-0,55), 14 % djup drickhukning ([0, 0, +0,80]), 10 % stilla stopp/kryp,
                # 16 % skritt (1,0..1,65), 18 % mellanfart (1,65..3,25), 14 % maxrusning (3,25..4,96), 14 % jaktsvängar!
                _v_bak = jax.random.uniform(k1, (), minval=jp.float32(-1.10), maxval=jp.float32(-0.55))
                _v_sk = jax.random.uniform(k1, (), minval=jp.float32(1.0), maxval=jp.float32(1.65))
                _v_mel = jax.random.uniform(k2, (), minval=jp.float32(1.65), maxval=jp.float32(3.25))
                _v_max = jax.random.uniform(k6, (), minval=jp.float32(3.25), maxval=_vm)
                _v_sv = jax.random.uniform(k1, (), minval=jp.float32(1.0), maxval=jp.minimum(_vm - jp.float32(0.4), jp.float32(4.2)))
                vx_sel = jp.where(
                    _u65 < 0.14, _v_bak,
                    jp.where(
                        _u65 < 0.28, jp.float32(0.0),
                        jp.where(
                            _u65 < 0.38, _v_kr,
                            jp.where(
                                _u65 < 0.54, _v_sk,
                                jp.where(
                                    _u65 < 0.72, _v_mel,
                                    jp.where(_u65 < 0.86, _v_max, _v_sv),
                                ),
                            ),
                        ),
                    ),
                )
                wz_sel = jp.where(
                    (_u65 >= 0.14) & (_u65 < 0.28), jp.float32(0.80),
                    jp.where(_u65 < 0.86, jp.float32(0.0), wz_raw_65),
                )
                return jp.array([vx_sel, 0.0, wz_sel], dtype=jp.float32)
            if bool(getattr(self._config, "alt7216_r2", False)):
                # Alt 7216 R2: glappfri kontinuerlig fartsampling över HELA spannet (0 -> 4,96 m/s):
                # 10 % kryp/vila, 20 % skritt (1,0..1,6), 25 % mellanfart/rask (1,6..3,2),
                # 25 % maxrusning (3,2..4,96), 20 % jaktsvängar i ALLA farter (1,0..4,2, ±0,55 rad/s)!
                _v_sk = jax.random.uniform(k1, (), minval=jp.float32(1.0), maxval=jp.float32(1.65))
                _v_mel = jax.random.uniform(k2, (), minval=jp.float32(1.65), maxval=jp.float32(3.25))
                _v_max = jax.random.uniform(k6, (), minval=jp.float32(3.25), maxval=_vm)
                _v_sv = jax.random.uniform(k1, (), minval=jp.float32(1.0), maxval=jp.minimum(_vm - jp.float32(0.4), jp.float32(4.2)))
                vx_sel = jp.where(
                    _u65 < 0.10, _v_kr,
                    jp.where(
                        _u65 < 0.30, _v_sk,
                        jp.where(
                            _u65 < 0.55, _v_mel,
                            jp.where(_u65 < 0.80, _v_max, _v_sv),
                        ),
                    ),
                )
                wz_sel = jp.where(_u65 < 0.80, jp.float32(0.0), wz_raw_65)
                return jp.array([vx_sel, 0.0, wz_sel], dtype=jp.float32)
            if bool(getattr(self._config, "alt7216_maxformaga", False)):
                # Alt 7216: full fysisk förmåga — 12 % kryp/vila, 22 % skritt, 36 % rask->maxrusning (2,8..4,96 m/s),
                # 30 % jaktsvängar i ALLA farter (1,0..4,6 m/s, ±0,55 rad/s)!
                _v_sv = jax.random.uniform(k1, (), minval=jp.float32(1.0), maxval=jp.maximum(jp.float32(1.5), _vm - jp.float32(0.35)))
                vx_sel = jp.where(
                    _u65 < 0.12, _v_kr,
                    jp.where(
                        _u65 < 0.34, _vs,
                        jp.where(
                            _u65 < 0.70, _v_rk,
                            _v_sv,
                        ),
                    ),
                )
                wz_sel = jp.where(_u65 < 0.70, jp.float32(0.0), wz_raw_65)
                return jp.array([vx_sel, 0.0, wz_sel], dtype=jp.float32)
            wz_sel = jp.where(_u65 < 0.80, jp.float32(0.0), jp.where(_u65 < 0.90, wz_konst_65, jp.where(vx_sel > 0.15, wz_raw_65, jp.float32(0.0))))
            return jp.array([vx_sel, 0.0, wz_sel], dtype=jp.float32)

        wz_max = float(getattr(self._config, "wz_max", 0.0))
        if wz_max > 0.0:
            u_mode = jax.random.uniform(k3, ())
            wz_raw = jax.random.uniform(k4, (), minval=-wz_max, maxval=wz_max)
            wz_konst = jp.where(jax.random.uniform(k5, ()) < 0.5, jp.float32(min(0.25, wz_max)), jp.float32(-min(0.25, wz_max)))
            if bool(getattr(self._config, "fyrbent_beloning_alt5095", False)):
                # Alt 5119 (Astra §11.1): 5 % stilla, 35 % exakt marschfart, 20 % exakt rask fart, 25 % marsch+±0,25 sväng, 15 % fri
                v_rask_cmd = jp.float32(float(getattr(self._config, "v_rask_cmd", float(self._config.v_max))))
                vx_sel = jp.where(
                    u_mode < 0.05, 0.0,
                    jp.where(
                        u_mode < 0.40, jp.float32(self._ref_v),
                        jp.where(
                            u_mode < 0.60, v_rask_cmd,
                            jp.where(u_mode < 0.85, jp.float32(self._ref_v), vx),
                        ),
                    ),
                )
                wz_free = jp.where((vx_sel > 0.15) & (jax.random.uniform(k2, ()) >= 0.30), wz_raw, 0.0)
                wz_sel = jp.where(
                    u_mode < 0.60, 0.0,
                    jp.where(u_mode < 0.85, wz_konst, wz_free),
                )
            else:
                # Alt 4902 (Astras P0-D): balanserad blandning av rak normalgång, omedelbar jakt, konstant ±0,25-sväng, stilla och fri gång/sväng
                v_jakt = jax.random.uniform(k6, (), minval=max(float(self._config.v_min), 0.85 * float(self._config.v_max)), maxval=float(self._config.v_max))
                vx_sel = jp.where(
                    u_mode < 0.08, 0.0,
                    jp.where(
                        u_mode < 0.30, jp.float32(self._ref_v),
                        jp.where(
                            u_mode < 0.46, v_jakt,
                            jp.where(u_mode < 0.64, jp.float32(self._ref_v), vx),
                        ),
                    ),
                )
                wz_free = jp.where((vx_sel > 0.15) & (jax.random.uniform(k2, ()) >= 0.30), wz_raw, 0.0)
                wz_sel = jp.where(
                    u_mode < 0.46, 0.0,
                    jp.where(u_mode < 0.64, wz_konst, wz_free),
                )
            vx, wz = vx_sel, wz_sel
        else:
            vx = jp.where(jax.random.uniform(k2, ()) < 0.08, 0.0, vx)
            wz = jp.float32(0.0)
        rak_andel = float(getattr(self._config, "alt6058_rak_andel", 0.0))
        rak_v_mal = float(getattr(self._config, "rak_v_mal", 0.0))
        v_rak_target = rak_v_mal if rak_v_mal > 0.0 else float(self._ref_v)
        if rak_andel > 0.0:
            k_rak = jax.random.fold_in(rng, 6058)
            ar_rak_spec = jax.random.uniform(k_rak, ()) < rak_andel
            vx = jp.where(ar_rak_spec, jp.float32(v_rak_target), vx)
            wz = jp.where(ar_rak_spec, jp.float32(0.0), wz)
        return jp.array([vx, 0.0, wz], dtype=jp.float32)

    def _get_obs(self, data: mjx.Data, info: Dict[str, Any]) -> jax.Array:
        mat = data.xmat[self._backen_id].reshape(3, 3)
        grav = mat[2, :]
        linvel = mat.T @ data.qvel[:3]
        # K1 Fix #5: MuJoCo data.qvel[3:6] är REDAN vinkelhastighet i kroppens lokala ram (ingen mat.T!)
        angvel = data.qvel[3:6]
        # K1 Fix #8 / Alt 4584: kursfel mot rörlig målkurs target_yaw (== yaw mot +X när target_yaw == 0)
        yaw_now = jp.arctan2(mat[1, 0], mat[0, 0])
        target_yaw = info.get("target_yaw", jp.float32(0.0))
        yaw_err = jp.arctan2(jp.sin(yaw_now - target_yaw), jp.cos(yaw_now - target_yaw))
        q_rel = data.qpos[7:] - self._default_pose
        qd = data.qvel[6:] * 0.2
        phase_obs = jp.concatenate([jp.sin(info["phase"]), jp.cos(info["phase"])])
        v_norm = max(0.5, float(getattr(self._config, "cmd_v_norm", self._config.v_max)))
        cmd_obs = jp.array([info["command"][0] / v_norm, yaw_err, info["command"][2]])
        obs = jp.concatenate([
            grav, linvel * 0.5, angvel * 0.25,
            q_rel, qd, info["last_act"], phase_obs, cmd_obs,
        ])
        return jp.clip(jp.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k_q, k_cmd, k_fas, k_dur, k_vstart = jax.random.split(rng, 6)
        cmd = self._sample_cmd(k_cmd)
        rak_andel = float(getattr(self._config, "alt6058_rak_andel", 0.0))
        rak_v_mal = float(getattr(self._config, "rak_v_mal", 0.0))
        v_rak_target = rak_v_mal if rak_v_mal > 0.0 else float(self._ref_v)
        dur_mix = jp.array([250, 500, 1000], dtype=jp.int32)[jax.random.randint(k_dur, (), 0, 3)]
        dur_val = jp.where(
            (rak_andel > 0.0) & (jp.abs(cmd[2]) < 1e-4) & (jp.abs(cmd[0] - v_rak_target) < 1e-3),
            jp.int32(1000),
            dur_mix,
        )
        q_noise = jax.random.normal(k_q, (self._mj_model.nq - 7,)) * 0.005
        if self._har_ref:
            is_walk = jp.abs(cmd[0]) > 0.10
            fas0 = jax.random.uniform(k_fas, (), minval=0.0, maxval=1.0)
            n = self._q_ref_tab.shape[0]
            f = fas0 * n
            i0 = jp.floor(f).astype(jp.int32) % n
            i1 = (i0 + 1) % n
            w = (f - jp.floor(f)).astype(jp.float32)
            q_ref0 = (1.0 - w) * self._q_ref_tab[i0] + w * self._q_ref_tab[i1]
            dq_ref0 = (1.0 - w) * self._dq_ref_tab[i0] + w * self._dq_ref_tab[i1]
            z0 = (1.0 - w) * self._z_start_ref_tab[i0] + w * self._z_start_ref_tab[i1]
            qpos_walk = self._init_q.at[2].set(z0).at[7:].set(q_ref0 + q_noise)
            # Alt 4902 (Astras P0-D): 50 % accelererad jaktstart (från <= ref_v), 50 % omedelbar jaktstart — alltid gemensam Froude-frekvensskala!
            v_acc = jp.minimum(cmd[0], jp.float32(max(1.3, self._ref_v)))
            v_start = jp.where(jax.random.uniform(k_vstart, ()) < 0.5, cmd[0], v_acc)
            freq_scale0 = berakna_fas_frekvensskala(v_start, self._ref_v, jp)
            qvel_walk = jp.zeros(self._mj_model.nv, dtype=jp.float32).at[0].set(v_start).at[6:].set(dq_ref0 * freq_scale0)
            qpos_stand = self._init_q.at[7:].add(q_noise)
            qvel_stand = jp.zeros(self._mj_model.nv, dtype=jp.float32)
            qpos = jp.where(is_walk, qpos_walk, qpos_stand)
            qvel = jp.where(is_walk, qvel_walk, qvel_stand)
            q_base0 = jp.where(is_walk, q_ref0, self._orig_pose_jp)
            ctrl0 = jp.clip(q_base0 + self._q_grav_ff, self._lowers, self._uppers)
            if self._anvand_p0a_styrning and int(self._p0a_idx.get("kake", -1)) >= 0:
                ctrl0 = ctrl0.at[int(self._p0a_idx["kake"])].set(float(getattr(self, "_kake_stangd_rad", 0.0)))
            phase_walk = jp.mod(self._base_phase + 2.0 * jp.pi * fas0 + jp.pi, 2.0 * jp.pi) - jp.pi
            phase0 = jp.where(is_walk, phase_walk, self._base_phase)
        else:
            qpos = self._init_q.at[7:].add(q_noise * 2.0)
            qvel = jp.zeros(self._mj_model.nv, dtype=jp.float32)
            ctrl0 = self._default_pose
            phase0 = self._base_phase

        if self._mjx_impl == "warp":
            data = mjx.make_data(
                self._mj_model,
                impl="warp",
                naconmax=self._naconmax,
                njmax=self._njmax,
            )
            data = data.replace(qpos=qpos, qvel=qvel, ctrl=ctrl0)
        else:
            data = mjx.make_data(self._mjx_model)
            data = data.replace(qpos=qpos, qvel=qvel, ctrl=ctrl0)
        data = mjx.forward(self._mjx_model, data)
        if bool(getattr(self._config, "zfix_v2", False)):
            _ki_z = int(self._p0a_idx.get("kake", -1))
            if _ki_z >= 0 and float(getattr(self._config, "kake_marginal_rad", 0.0)) > 0.0:
                _klo_z = self._jnt_lo[_ki_z] + jp.float32(0.020)
                qpos = qpos.at[7 + _ki_z].set(jp.maximum(qpos[7 + _ki_z], _klo_z))
                data = data.replace(qpos=qpos)
                data = mjx.forward(self._mjx_model, data)
            if not self._ar_fyrbent:
                _z_low_b = jp.minimum(
                    jp.min(data.site_xpos[self._foot_site_ids, 2]),
                    jp.min(data.site_xpos[self._foot_hal_ids, 2]),
                )
                _lift_b = jp.maximum(jp.float32(0.0), jp.float32(0.002) - _z_low_b)
                qpos = qpos.at[2].add(_lift_b)
                data = data.replace(qpos=qpos)
                data = mjx.forward(self._mjx_model, data)
        if self._ar_fyrbent and self._fot_kapsel_ids.size > 0:
            z_k = (
                data.geom_xpos[self._fot_kapsel_ids_jp, 2]
                - self._fot_kapsel_hl_jp * jp.abs(data.geom_xmat[self._fot_kapsel_ids_jp, 2, 2])
                - self._fot_kapsel_r_jp
            )
            low_z = jp.min(z_k)
            qpos = qpos.at[2].add(jp.float32(0.002) - low_z)
            data = data.replace(qpos=qpos)
            data = mjx.forward(self._mjx_model, data)

        foot_pos = 0.5 * (data.site_xpos[self._foot_site_ids] + data.site_xpos[self._foot_hal_ids])
        rng, k_bp, k_bs, k_bm, k_bt = jax.random.split(rng, 5)
        if (self._alt6712_hals_stab and self._alt6712_meta.get("giltig", False)) or (self._huvud_blick_stab_w > 0.0 and self._huvud_body_id >= 0):
            _hid_r = self._alt6712_meta["huv_id"] if self._alt6712_meta.get("giltig", False) else self._huvud_body_id
            _hm0 = data.xmat[_hid_r].reshape(3, 3)
            _hy0 = jp.arctan2(_hm0[1, 0], _hm0[0, 0])
            _hp0 = jp.arctan2(-_hm0[2, 0], jp.sqrt(_hm0[2, 1] * _hm0[2, 1] + _hm0[2, 2] * _hm0[2, 2]))
            _b_akt = jax.random.uniform(k_bp, ()) < jp.float32(self._alt6712_blick_prob)
            _b_sgn = jp.where(jax.random.uniform(k_bs, ()) < 0.5, jp.float32(-1.0), jp.float32(1.0))
            _b_mag = jax.random.uniform(k_bm, (), minval=0.18, maxval=0.38)
            _b_amp = jp.where(_b_akt, _b_sgn * _b_mag, jp.float32(0.0))
            _b_t0 = jax.random.uniform(k_bt, (), minval=2.0, maxval=10.0)
        else:
            _hy0 = jp.float32(0.0)
            _hp0 = jp.float32(0.0)
            _b_amp = jp.float32(0.0)
            _b_t0 = jp.float32(0.0)
        info = {
            "rng": rng,
            "step": jp.int32(0),
            "command": cmd,
            "cmd_dur": dur_val,
            "target_yaw": jp.float32(0.0),
            "last_act": jp.zeros(self.action_size, dtype=jp.float32),
            "phase": phase0,
            "feet_air_time": jp.zeros(self._n_feet, dtype=jp.float32),
            "feet_stance_time": jp.zeros(self._n_feet, dtype=jp.float32),
            "foot_step_ema": jp.zeros(self._n_feet, dtype=jp.float32),
            "foot_contact_ema": jp.full(self._n_feet, 0.65, dtype=jp.float32),
            "sole_duty_ema": jp.full(self._n_feet, 0.76, dtype=jp.float32),
            "foot_swing_peak_z": jp.full(self._n_feet, 0.15, dtype=jp.float32),
            "start_y": data.xpos[self._backen_id, 1],
            "last_contact": jp.ones(self._n_feet, dtype=bool),
            "prev_foot_xy": foot_pos[:, :2],
            "last_plant_xy": foot_pos[:, :2],
            "prev_hoft_z": data.xpos[self._backen_id, 2],
            "vbar": data.qvel[0],
            "knuff_kvar": jp.int32(0),
            "prev_huv_yaw": _hy0,
            "prev_huv_pitch": _hp0,
            "blick_amp": _b_amp,
            "blick_t0": _b_t0,
        }
        metrics = {f"reward/{k}": jp.zeros(()) for k in self._config.reward_config.scales.keys()}
        obs = self._get_obs(data, info)
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        act = jp.clip(action, -1.0, 1.0)
        act_filt = 0.5 * act + 0.5 * state.info["last_act"]
        cmd = state.info["command"]
        _ar_7268 = bool(getattr(self._config, "alt7268_r8_perfekt", False))
        ar_huk_7268 = _ar_7268 & (jp.abs(cmd[0]) < jp.float32(0.06)) & (cmd[2] > jp.float32(0.35))
        ar_bak_7268 = _ar_7268 & (cmd[0] < jp.float32(-0.10))
        wz_eff_cmd = jp.where(ar_huk_7268, jp.float32(0.0), cmd[2])
        if self._har_ref:
            fas_01 = ((state.info["phase"][0] + jp.pi) / (2.0 * jp.pi)) % 1.0
            # Alt 4255 / Alt 6999: RSI startar redan på q_ref(fas0); vid alt6965_universell skalas
            # stegamplituden mjukt med sqrt(v/v_ref) ovanför v_ref (exakt 1,00x i lugn skritt)!
            _f_steg = bool(getattr(self._config, "alt6965_universell", False))
            q_base = interpolera_q_ref(
                fas_01, self._q_ref_tab, self._q_ref_mean, self._orig_pose_jp, jp.abs(cmd[0]), self._ref_v, jp,
                ramp=1.0, fart_steglangd=_f_steg,
            )
            # Alt 6291 (Astra Omg3 §4.3): förskjut framskenbenets (och ev. framfotens) gångfas på fyrbenta
            # (-0,32 cykler på Ankylosaurus: 22,75 % -> 0,00 % flygfas och 37,9 % -> 51,5 % framstöd i 10/10 starter!)
            _fsf = float(getattr(self._config, "fram_skank_fas", 0.0))
            if self._ar_fyrbent and abs(_fsf) > 1e-6 and self._p0a_idx.get("fram_skank_pitch") is not None:
                _qf = interpolera_q_ref(
                    (fas_01 + _fsf) % 1.0, self._q_ref_tab, self._q_ref_mean, self._orig_pose_jp, jp.abs(cmd[0]), self._ref_v, jp, ramp=1.0
                )
                _sv, _sh = self._p0a_idx["fram_skank_pitch"]
                q_base = q_base.at[_sv].set(_qf[_sv]).at[_sh].set(_qf[_sh])
            _fff = float(getattr(self._config, "fram_fot_fas", 0.0))
            if self._ar_fyrbent and abs(_fff) > 1e-6 and self._p0a_idx.get("fram_fot_pitch") is not None:
                _qff = interpolera_q_ref(
                    (fas_01 + _fff) % 1.0, self._q_ref_tab, self._q_ref_mean, self._orig_pose_jp, jp.abs(cmd[0]), self._ref_v, jp, ramp=1.0
                )
                _fv, _fh = self._p0a_idx["fram_fot_pitch"]
                q_base = q_base.at[_fv].set(_qff[_fv]).at[_fh].set(_qff[_fh])
            if self._z_start_ref_tab is not None:
                _nf = self._z_start_ref_tab.shape[0]
                _ff = (fas_01 % 1.0) * _nf
                _i0 = jp.floor(_ff).astype(jp.int32) % _nf
                _i1 = (_i0 + 1) % _nf
                _ww = (_ff - jp.floor(_ff)).astype(jp.float32)
                _z_walk = (1.0 - _ww) * self._z_start_ref_tab[_i0] + _ww * self._z_start_ref_tab[_i1]
                hoft_z_mal = jp.where(jp.abs(cmd[0]) > 0.10, _z_walk, self._hoft_z_ref)
            else:
                hoft_z_mal = self._hoft_z_ref
        else:
            fas_01 = jp.float32(0.0)
            q_base = self._orig_pose_jp
            hoft_z_mal = self._hoft_z_ref
        if _ar_7268:
            q_base = jp.clip(
                q_base
                + jp.where(ar_huk_7268, self._q_huk_off_7268, jp.zeros_like(q_base))
                + jp.where(ar_bak_7268, self._q_bak_off_7268, jp.zeros_like(q_base)),
                self._lowers,
                self._uppers,
            )
            hoft_z_mal = jp.where(ar_huk_7268, jp.float32(2.15), hoft_z_mal)
        # Alt 6058 (Astra 6.3): mjukt huvudlyft (-0,040 rad på hals_bas_pitch i gång) + 0,050 rad lugnt armutslag
        # vid ostörd gång (full rörlighet under 40 steg efter knuff och 10 steg mjuk kubisk återgång u*u*(3-2*u))!
        _hals_lyft = float(getattr(self._config, "hals_lyft_rad", -0.040))
        if self._hals_bas_idx >= 0 and self._arm_act_ids is not None:
            _u_hl = jp.clip((jp.abs(cmd[0]) - jp.float32(0.02)) / jp.float32(0.26), jp.float32(0.0), jp.float32(1.0))
            _s_hl = _u_hl * _u_hl * (jp.float32(3.0) - jp.float32(2.0) * _u_hl)
            q_base = q_base.at[self._hals_bas_idx].add(_s_hl * jp.float32(_hals_lyft))
        kk_pre = state.info.get("knuff_kvar", jp.int32(0))
        u_lugn = jp.clip((10.0 - kk_pre.astype(jp.float32)) / 10.0, 0.0, 1.0)
        lugn_arm = u_lugn * u_lugn * (3.0 - 2.0 * u_lugn)
        if bool(getattr(self._config, "alt6965_universell", False)) and not self._ar_fyrbent:
            # Alt 7001 (Håkan 2026-12-29): Full rörlighet i T. rex framben & klor (200 kg/arm) under utfall/jakt (>1,85 m/s) och stridsknuff!
            _jakt_arm = jp.clip((jp.abs(cmd[0]) - 1.85) / 0.45, 0.0, 1.0)
            lugn_arm = lugn_arm * (1.0 - _jakt_arm)
        scale_eff = self._act_scale
        if bool(getattr(self._config, "alt6965_universell", False)) and self._ar_fyrbent:
            # Alt 6999: behåll exakt 1,00x mjuk dämpning i lugn skritt (<= v_ref), men öppna gradvis
            # upp till +45 % mer frånskjutsauktoritet i rask lunk (v_ref -> v_max) så toppfarten når 2,0–2,5 m/s!
            _v_span = max(0.5, float(self._config.v_max) - float(self._ref_v))
            _fast_u = jp.clip((jp.abs(cmd[0]) - float(self._ref_v)) / _v_span, 0.0, 1.0)
            scale_eff = scale_eff * (1.0 + 0.45 * _fast_u)
        if self._arm_act_ids is not None:
            scale_eff = scale_eff.at[self._arm_act_ids].set(
                scale_eff[self._arm_act_ids]
                + lugn_arm * (jp.minimum(scale_eff[self._arm_act_ids], 0.050) - scale_eff[self._arm_act_ids])
            )
        if self._anvand_p0a_styrning:
            # Alt 4902 (Astras P0-A & P0-B): fasberoende sväng, rak återkoppling, stängd käke och riktad marginalskala!
            mat_pre = state.data.xmat[self._backen_id].reshape(3, 3)
            grav_pre = mat_pre[2, :]
            yaw_pre = jp.arctan2(mat_pre[1, 0], mat_pre[0, 0])
            target_yaw_pre = state.info.get("target_yaw", jp.float32(0.0))
            yaw_err_pre = jp.arctan2(jp.sin(yaw_pre - target_yaw_pre), jp.cos(yaw_pre - target_yaw_pre))
            if getattr(self._config, "trex_d58_motor", False):
                import trex_motor
                q_mod, sc_mod = trex_motor.korrigera(q_base, scale_eff, fas_01,
                    state.info["step"].astype(jp.float32) * self.dt, grav_pre, state.data.qpos, jp)
                if getattr(self._config, "trex_d58_motor_alltid", False):
                    q_base = q_mod
                    scale_eff = sc_mod
                else:
                    rak = (jp.abs(cmd[0]-1.30)<1e-4) & (jp.abs(cmd[2])<1e-4)
                    q_base = jp.where(rak, q_mod, q_base)
                    scale_eff = jp.where(rak, sc_mod, scale_eff)
            raw_ctrl, q_pose_mal, _, _ = berakna_p0a_styrning(
                q_base, self._q_grav_ff, act_filt, scale_eff,
                self._lowers, self._uppers, fas_01, wz_eff_cmd, yaw_err_pre, grav_pre, cmd[0],
                self._p0a_idx, jp, ar_fyrbent=self._ar_fyrbent,
                angvel_z=state.data.qvel[5],
                yaw_lar_kp=float(getattr(self._config, "yaw_lar_kp", 0.0)),
                yaw_lar_kd=float(getattr(self._config, "yaw_lar_kd", 0.0)),
                yaw_lar_cos=float(getattr(self._config, "yaw_lar_cos", 0.0)),
                kake_marginal_rad=float(getattr(self._config, "kake_marginal_rad", 0.0)),
            )
            if self._ankylo_6296_aktiv and self._ankylo_6296_cfg is not None:
                import ankylo_alt6296_motor as _m6296
                raw_ctrl = _m6296.korrigera(
                    raw_ctrl, fas_01, self._act_idx_map, self._ankylo_6296_cfg["coef"],
                    state.info["step"].astype(jp.float32) * self.dt,
                    ramp=float(self._ankylo_6296_cfg["ramp"]), xp=jp,
                )
            _b_rel = jp.float32(0.0)
            if self._alt6712_hals_stab and self._alt6712_meta.get("giltig", False):
                import alt6712_hals_regulator as _h6712
                _t_now_h = state.info["step"].astype(jp.float32) * self.dt
                _b_rel = _h6712.blick_puls(
                    _t_now_h,
                    state.info.get("blick_t0", jp.float32(0.0)),
                    state.info.get("blick_amp", jp.float32(0.0)),
                    dur=4.0, ramp=0.6, xp=jp,
                )
                _hm_pre_h = state.data.xmat[self._alt6712_meta["huv_id"]].reshape(3, 3)
                _huv_pitch_ny = jp.arctan2(-_hm_pre_h[2, 0], jp.sqrt(_hm_pre_h[2, 1] * _hm_pre_h[2, 1] + _hm_pre_h[2, 2] * _hm_pre_h[2, 2]))
                _pitch_stab = (len(self._alt6712_meta.get("pitch_ids", ())) > 0)
                _pitch_mal_h = jp.where(ar_huk_7268, self._huvud_pitch_ref_rad + jp.float32(0.72), self._huvud_pitch_ref_rad)
                _raw_ctrl_h, _huv_yaw_ny = _h6712.korrigera(
                    raw_ctrl,
                    state.data.xmat[self._alt6712_meta["brost_id"]],
                    state.data.xmat[self._alt6712_meta["huv_id"]],
                    state.info.get("prev_huv_yaw", jp.float32(0.0)),
                    target_yaw_pre,
                    wz_eff_cmd,
                    _b_rel,
                    self.dt,
                    self._lowers,
                    self._uppers,
                    self._alt6712_meta,
                    xp=jp,
                    kp_pitch=0.65 if _pitch_stab else 0.0,
                    kd_pitch=0.28 if _pitch_stab else 0.0,
                    ff_pitch_brost=1.00 if _pitch_stab else 0.0,
                    blend_pitch=0.88 if _pitch_stab else 0.0,
                    pitch_mal=_pitch_mal_h,
                    prev_huv_pitch=state.info.get("prev_huv_pitch", jp.float32(self._huvud_pitch_ref_rad)),
                )
                raw_ctrl = jp.where(ar_huk_7268 & self._hals_pitch_mask_7268, raw_ctrl, _raw_ctrl_h)
            else:
                if self._huvud_blick_stab_w > 0.0 and self._huvud_body_id >= 0:
                    import alt6712_hals_regulator as _h6712
                    _t_now_h = state.info["step"].astype(jp.float32) * self.dt
                    _b_rel = _h6712.blick_puls(
                        _t_now_h,
                        state.info.get("blick_t0", jp.float32(0.0)),
                        state.info.get("blick_amp", jp.float32(0.0)),
                        dur=4.0, ramp=0.6, xp=jp,
                    )
                    _hm_pre = state.data.xmat[self._huvud_body_id].reshape(3, 3)
                    _huv_yaw_ny = jp.arctan2(_hm_pre[1, 0], _hm_pre[0, 0])
                    _huv_pitch_ny = jp.arctan2(-_hm_pre[2, 0], jp.sqrt(_hm_pre[2, 1] * _hm_pre[2, 1] + _hm_pre[2, 2] * _hm_pre[2, 2]))
                else:
                    _huv_yaw_ny = state.info.get("prev_huv_yaw", jp.float32(0.0))
                    _huv_pitch_ny = state.info.get("prev_huv_pitch", jp.float32(0.0))
            ctrl = jp.clip(raw_ctrl, self._lowers, self._uppers)
        else:
            q_pose_mal = q_base
            _b_rel = jp.float32(0.0)
            _huv_yaw_ny = state.info.get("prev_huv_yaw", jp.float32(0.0))
            _huv_pitch_ny = state.info.get("prev_huv_pitch", jp.float32(0.0))
            ctrl = jp.clip(q_base + self._q_grav_ff + act_filt * scale_eff, self._lowers, self._uppers)
        data = mjx_env.step(self._mjx_model, state.data, ctrl, self.n_substeps)

        mat = data.xmat[self._backen_id].reshape(3, 3)
        grav = mat[2, :]
        linvel = mat.T @ data.qvel[:3]
        angvel = data.qvel[3:6]  # K1 Fix #5: ingen dubbelrotering!
        yaw_now = jp.arctan2(mat[1, 0], mat[0, 0])
        target_yaw_prev = state.info.get("target_yaw", jp.float32(0.0))
        target_yaw_step = jp.arctan2(
            jp.sin(target_yaw_prev + wz_eff_cmd * self.dt),
            jp.cos(target_yaw_prev + wz_eff_cmd * self.dt),
        )
        yaw_err = jp.arctan2(jp.sin(yaw_now - target_yaw_step), jp.cos(yaw_now - target_yaw_step))
        is_moving = jp.abs(cmd[0]) > 0.15

        # Fothöjder och verklig markkontakt
        p_spets = data.site_xpos[self._foot_site_ids]
        p_hal = data.site_xpos[self._foot_hal_ids]
        foot_z = jp.minimum(p_spets[:, 2], p_hal[:, 2])
        foot_xy = 0.5 * (p_spets[:, :2] + p_hal[:, :2])
        foot_v_xy = jp.linalg.norm(foot_xy - state.info["prev_foot_xy"], axis=-1) / self.dt
        contact = foot_z < self._contact_z
        first_contact = (state.info["feet_air_time"] > 0.0) & contact
        air_time = state.info["feet_air_time"] + self.dt

        # K1 Fix #3: Direkt flygfas-detektion vid gång
        if self._ar_fyrbent:
            # Minst 1 framfot OCH 1 bakfot i marken i gång
            flygfas = ((~contact[0] & ~contact[1]) | (~contact[2] & ~contact[3])).astype(jp.float32)
        else:
            flygfas = (~contact[0] & ~contact[1]).astype(jp.float32)
        strict_b2 = bool(getattr(self._config, "strict_b2", False))
        # Alt 4584 / Sellers m.fl. 2017 / Alt 7001 / Alt 7216 / Alt 7220: 8,5-tons T. rex har 0 % svävfas ända upp till maxrusning (~5,5 m/s)
        _flyg_tak = 6.0 if bool(getattr(self._config, "alt7216_maxformaga", False)) else (3.6 if bool(getattr(self._config, "alt6965_universell", False)) else (3.0 if strict_b2 else 2.4))
        r_flight = flygfas * (cmd[0] <= _flyg_tak).astype(jp.float32)
        if bool(getattr(self._config, "alt7220_polering", False)):
            r_flight = r_flight * jp.float32(12.0)
        elif bool(getattr(self._config, "alt7216_r2", False)):
            r_flight = r_flight * jp.float32(5.0)
        elif bool(getattr(self._config, "alt7216_maxformaga", False)):
            r_flight = r_flight * jp.where(cmd[0] > 2.2, jp.float32(2.0), jp.float32(1.0))

        # K1 Fix #4 / Alt 4532: Dödzonsfri fartbelöning (vid strict_b2: exakt målfart utan +10 %-överslag!)
        sc = self._config.reward_config.scales
        wz_aktiv = float(getattr(self._config, "wz_max", 0.0)) > 0.0
        if strict_b2:
            sig_v = jp.maximum(0.20, 0.18 * jp.abs(cmd[0])) if wz_aktiv else jp.maximum(0.25, 0.22 * jp.abs(cmd[0]))
            r_lin = jp.exp(-(jp.square(linvel[0] - cmd[0]) + 2.0 * jp.square(linvel[1] - cmd[1])) / jp.square(sig_v))
            ratio = linvel[0] / jp.maximum(0.4, cmd[0])
            over_k = 1.6 if wz_aktiv else 0.8
            r_prog = jp.where(
                is_moving,
                jp.clip(ratio, -1.0, 1.0) - over_k * jp.maximum(0.0, ratio - 1.0),
                jp.exp(-4.0 * jp.square(linvel[0])),
            )
        else:
            sig_v = jp.maximum(0.60, 0.55 * jp.abs(cmd[0]))
            r_lin = jp.exp(-(jp.square(linvel[0] - cmd[0]) + 1.5 * jp.square(linvel[1] - cmd[1])) / jp.square(sig_v))
            # Linjär lutning med rätt tecken (+X): ger stark gradient även om v <= 0!
            r_prog = jp.where(
                is_moving,
                jp.clip(linvel[0] / jp.maximum(0.4, cmd[0]), -1.0, 1.10),
                jp.exp(-4.0 * jp.square(linvel[0])),
            )
        # K1 Fix #8 / Alt 4584 / Alt 4590: Kurshållning och skarp svängföljning (angvel[2] mot cmd[2] och yaw_err mot target_yaw)
        if wz_aktiv:
            r_ang = jp.exp(-(jp.square(angvel[2] - wz_eff_cmd) + 4.0 * jp.square(yaw_err)) / 0.12)
        else:
            r_ang = jp.exp(-(jp.square(angvel[2] - wz_eff_cmd) + 3.0 * jp.square(yaw_err)) / 0.35)

        # Alt 3872 / Alt 4532 Omg 2: skarp stödfas-skala i strict_b2 (hindrar svävande fot 2-10 cm över marken!)
        rz = _gang_fot_hojd(state.info["phase"], swing_height=self._swing_height, duty_factor=self._duty_factor)
        rz_target = jp.where(is_moving, rz, jp.zeros_like(rz))
        if strict_b2:
            z_scale = jp.where(rz_target <= 1e-4, 0.025, max(0.05, self._swing_height))
            r_phase = jp.exp(-jp.sum(jp.square((foot_z - rz_target) / z_scale)) * 1.2)
        else:
            r_phase = jp.exp(-jp.sum(jp.square((foot_z - rz_target) / max(0.05, self._swing_height))) * 1.2)
        valid_land = first_contact & (air_time >= 0.16)
        r_air = jp.sum(jp.clip(air_time - 0.16, 0.0, 0.32) * valid_land) * is_moving
        r_hang = jp.sum(jp.maximum(0.0, air_time - 0.60)) * is_moving
        stance_time = (state.info["feet_stance_time"] + self.dt) * contact
        r_drag = jp.sum(jp.maximum(0.0, stance_time - 0.85)) * is_moving
        foot_step_ema_ny = 0.985 * state.info["foot_step_ema"] + valid_land.astype(jp.float32)
        r_sym = jp.clip(jp.min(foot_step_ema_ny), 0.0, 1.0) * is_moving
        foot_contact_ema_ny = 0.98 * state.info["foot_contact_ema"] + 0.02 * contact.astype(jp.float32)
        r_min_stod = jp.maximum(0.0, 0.56 - jp.min(foot_contact_ema_ny)) * is_moving if strict_b2 else jp.zeros(())
        if self._ar_fyrbent:
            r_lr_asym = (
                jp.abs(foot_contact_ema_ny[0] - foot_contact_ema_ny[1])
                + jp.abs(foot_contact_ema_ny[2] - foot_contact_ema_ny[3])
            ) * is_moving
        else:
            r_lr_asym = jp.abs(foot_contact_ema_ny[0] - foot_contact_ema_ny[1]) * is_moving

        fot_skala = 2.0 / float(max(2, len(self._foot_site_ids)))
        # Alt 6058 (Astra 6.3): exakt samma kontaktgräns som C-utvärderingen (8,36 mm på T. rex, ej 41,8 mm!)
        kontakt_golv_2 = jp.maximum(0.0035, 0.003 * self._hoft_m)
        slip_contact = foot_z <= kontakt_golv_2
        if strict_b2:
            r_slip = jp.sum((foot_v_xy + 3.0 * jp.square(foot_v_xy)) * slip_contact) * fot_skala
            if wz_aktiv:
                r_sink = jp.sum(jp.square(jp.maximum(0.0, -foot_z - 0.0020) / 0.0045)) * fot_skala
            else:
                r_sink = jp.sum(jp.square(jp.maximum(0.0, -foot_z - 0.0025) / 0.005)) * fot_skala
        else:
            r_slip = jp.sum(jp.square(foot_v_xy) * contact) * fot_skala
            r_sink = jp.zeros(())
        # Alt 3902: 2,5x hårdare straff på sidolutning (roll = grav[1]) än på fram/bak-lutning (pitch = grav[0])
        r_orient = jp.where(ar_huk_7268, 2.5 * jp.square(grav[1]), jp.square(grav[0]) + 2.5 * jp.square(grav[1]))
        r_height = jp.square((data.xpos[self._backen_id, 2] - hoft_z_mal) / max(0.2, self._hoft_m))
        huv_z = data.site_xpos[self._huvud_id, 2] if self._huvud_id >= 0 else data.xpos[self._backen_id, 2]
        r_head = jp.where(ar_huk_7268, jp.float32(0.0), jp.square((huv_z - self._huvud_z_ref) / max(0.2, self._hoft_m)))
        r_ang_xy = jp.sum(jp.square(angvel[:2]))
        r_lin_z = jp.square(linvel[2])
        # Alt 6058 (Astra 6.3): använd mjuk lugn_arm ovan och återställ 90*mean(e²) + 6*mean(da²) (ingen nollklippning!)
        pose_w_eff = self._pose_w + lugn_arm * (self._pose_w_lugn - self._pose_w)
        # K1 Fix #7 / Alt 4902 (Astras P0-B): r_pose mot kommandoanpassad referens q_pose_mal!
        r_pose = jp.mean(pose_w_eff * jp.square(data.qpos[7:] - q_pose_mal))
        r_rate = jp.mean(jp.square(act - state.info["last_act"]))
        r_tau = jp.sum(jp.square(data.qfrc_actuator[6:] / self._tau_norm))
        if self._arm_act_ids is not None:
            e_arm = data.qpos[7:][self._arm_act_ids] - q_pose_mal[self._arm_act_ids]
            da_arm = (act - state.info["last_act"])[self._arm_act_ids]
            _arm_sk = bool(getattr(self._config, "arm_skarp", False))
            _arm_max_w = 240.0 if _arm_sk else 120.0
            _arm_max_th = 0.08727 if _arm_sk else 0.10472
            c_arm_lugn = lugn_arm * (
                90.0 * jp.mean(jp.square(e_arm))
                + 6.0 * jp.mean(jp.square(da_arm))
                + _arm_max_w * jp.square(jp.maximum(0.0, jp.max(jp.abs(e_arm)) - _arm_max_th))
            )
        else:
            c_arm_lugn = jp.zeros(())

        arm_fall = jp.array(False)
        r_arm_svans_mark = jp.zeros(())
        if self._arm_mark_ids is not None:
            arm_z_min = jp.min(data.xpos[self._arm_mark_ids, 2])
            arm_golv = float(max(0.04, 0.14 * self._hoft_m))
            r_arm_svans_mark = r_arm_svans_mark + 40.0 * jp.maximum(0.0, arm_golv - arm_z_min) / arm_golv
            arm_fall = arm_z_min < float(max(0.02, 0.06 * self._hoft_m))
        if self._svans_mark_ids is not None:
            svans_z_min = jp.min(data.xpos[self._svans_mark_ids, 2])
            svans_golv = float(max(0.04, 0.12 * self._hoft_m))
            r_arm_svans_mark = r_arm_svans_mark + 25.0 * jp.maximum(0.0, svans_golv - svans_z_min) / svans_golv

        _z_backen_min = jp.where(ar_huk_7268, jp.float32(0.45 * self._hoft_z_ref), jp.float32(0.60 * self._hoft_z_ref))
        _grav_z_min = jp.where(ar_huk_7268, jp.float32(0.50), jp.float32(0.65))
        _huv_z_min = jp.where(ar_huk_7268, jp.float32(0.14), jp.float32(0.35 * self._huvud_z_ref))
        fallen = (
            (data.xpos[self._backen_id, 2] < _z_backen_min)
            | (grav[2] < _grav_z_min)
            | (huv_z < _huv_z_min)
            | (arm_fall & (~ar_huk_7268))
            | jp.any(jp.isnan(data.qpos))
            | (jp.max(jp.abs(data.qvel)) > 80.0)
        )
        done = fallen.astype(jp.float32)

        # Alt 4220 / Alt 4719 / Alt 5119 / Alt 7268 (R8): v_along_cmd gör move_gate symmetrisk för bakåtgång (cmd[0] < 0)!
        vbar = 0.96 * state.info.get("vbar", linvel[0]) + 0.04 * linvel[0]
        ar_alt5095 = bool(getattr(self._config, "fyrbent_beloning_alt5095", False))
        ar_tvabent_glid = bool(getattr(self._config, "tvabent_glid_ledbroms", False))
        if ar_alt5095 or ar_tvabent_glid:
            v0 = jp.abs(cmd[0])
            v_along = jp.where(_ar_7268 & (cmd[0] < jp.float32(-0.10)), -vbar, vbar)
            move_gate = jp.where(is_moving, jp.clip(v_along / jp.maximum(0.25, 0.50 * v0), 0.0, 1.0), 1.0)
        else:
            gate_v = jp.maximum(0.3, (0.70 if wz_aktiv else 1.0) * cmd[0])
            move_gate = jp.where(
                is_moving,
                jp.clip(linvel[0] / gate_v, 0.0, 1.0),
                1.0,
            )
        rew_dict = {
            "alive": (1.0 - done) * move_gate,
            "tracking_lin_vel": r_lin * move_gate,
            "tracking_lin_prog": r_prog,
            "tracking_ang_vel": r_ang * move_gate,
            "feet_phase": r_phase * move_gate,
            "feet_air_time": r_air * jp.where(is_moving, jp.clip(linvel[0] / 0.25, 0.0, 1.0), 1.0),
            "feet_sym": r_sym * move_gate,
            "feet_lr_asym": r_lr_asym,
            "feet_min_stod": r_min_stod,
            "feet_drag": r_drag,
            "feet_hang": r_hang,
            "feet_flight": r_flight,
            "feet_slip": r_slip,
            "feet_sink": r_sink,
            "orientation": r_orient,
            "base_height": r_height,
            "head_height": r_head,
            "ang_vel_xy": r_ang_xy,
            "lin_vel_z": r_lin_z,
            "pose": r_pose,
            "action_rate": r_rate,
            "torques": r_tau,
        }
        _sole_duty_ny = state.info.get("sole_duty_ema", jp.full(self._n_feet, 0.76, dtype=jp.float32))
        _peak_z_ny = state.info.get("foot_swing_peak_z", jp.full(self._n_feet, 0.15, dtype=jp.float32))
        raw_sum = sum(rew_dict[k] * float(sc[k]) for k in rew_dict)
        if bool(getattr(self._config, "positiv_exp_beloning", False)):
            # Alt 4855 (Astras P0.3): komplett positiv belöning (summa max 76,0 * dt = +1,52/steg) som inkluderar
            # sidofartsbroms (linvel[1]), V/H-kontaktasymmetri, vinkel-/vertikalhastighet och momentdämpning,
            # utan att ge 1,0 gratis glidpoäng för avlastad fot!
            r_p_vel = (
                10.0
                * jp.exp(-jp.square((linvel[0] - cmd[0]) / 0.35) - jp.square((linvel[1] - cmd[1]) / 0.20))
                * move_gate
            )
            # Alt 4902 (Astras P0-C): separera girhastighetsbelöning och kursbelöning så girsignalen aldrig släcks vid stort kursfel!
            r_p_wz = 9.0 * jp.exp(-jp.square((angvel[2] - wz_eff_cmd) / 0.18)) * move_gate
            r_p_heading = (5.0 / (1.0 + jp.square(yaw_err / 0.30))) * move_gate
            r_p_yaw = r_p_wz + r_p_heading
            # Glidpoäng enbart över faktisk kontakt (avlastad fot ger 0 extra vinst, inget kryphål att lyfta fötterna!)
            kontakt_vikt = jp.maximum(1.0, jp.sum(slip_contact.astype(jp.float32)))
            medel_kontakt_glid = jp.sum(foot_v_xy * slip_contact.astype(jp.float32)) / kontakt_vikt
            har_kontakt = (jp.sum(slip_contact.astype(jp.float32)) > 0.0).astype(jp.float32)
            r_p_slip = 12.0 * jp.exp(-medel_kontakt_glid / 0.16) * har_kontakt * move_gate
            sink_excess = jp.maximum(0.0, -foot_z - 0.0015 * self._hoft_m)
            r_p_sink = 10.0 * jp.mean(jp.exp(-sink_excess / jp.maximum(0.003, 0.004 * self._hoft_m))) * move_gate
            r_p_stod = 10.0 * jp.mean(jp.clip(foot_contact_ema_ny / 0.50, 0.0, 1.0)) * (1.0 - 0.85 * r_flight) * move_gate
            r_p_sym = 6.0 * jp.exp(-r_lr_asym / 0.08) * move_gate
            r_p_phase = 4.0 * r_phase * move_gate
            r_p_pose = 6.0 * jp.exp(-r_pose / 0.18) * move_gate
            r_p_bal = 6.0 * jp.exp(-r_orient / 0.06) * jp.exp(-r_head / 0.04) * move_gate
            r_p_stab = 4.0 * jp.exp(-(r_ang_xy / 0.40 + r_lin_z / 0.25 + r_tau * 0.05)) * move_gate
            r_p_mjuk = 2.0 * jp.exp(-r_rate / 0.15) * move_gate
            def _B(x):
                x2 = jp.square(x)
                return x2 / (1.0 + x2)
            # Håkans krav 2026-12-27 + Alt 6790 (Astra): tydlig synfälts- och blickstabilitet i både sidled, lutning och nickning (pitch)
            if self._huvud_blick_stab_w > 0.0 and self._huvud_body_id >= 0:
                _hm_p = data.xmat[self._huvud_body_id].reshape(3, 3)
                _hy_p = jp.arctan2(_hm_p[1, 0], _hm_p[0, 0])
                _hr_p = jp.arctan2(_hm_p[2, 1], _hm_p[2, 2])
                _hp_p = jp.arctan2(-_hm_p[2, 0], jp.sqrt(_hm_p[2, 1] * _hm_p[2, 1] + _hm_p[2, 2] * _hm_p[2, 2]))
                _eh_p = _hp_p - jp.float32(self._huvud_pitch_ref_rad)
                _dh_y = jp.arctan2(jp.sin(_hy_p - _huv_yaw_ny), jp.cos(_hy_p - _huv_yaw_ny))
                _hw_z = _dh_y / self.dt
                _hmal = target_yaw_step + 0.35 * wz_eff_cmd + _b_rel
                _eh_y = jp.arctan2(jp.sin(_hy_p - _hmal), jp.cos(_hy_p - _hmal))
                r_p_blick = (
                    self._huvud_blick_stab_w
                    * jp.exp(
                        -jp.square(_eh_y / 0.08)
                        - jp.square((_hw_z - wz_eff_cmd) / 0.45)
                        - jp.square(_hr_p / 0.10)
                        - jp.square(_eh_p / 0.10)
                    )
                    * move_gate * (1.0 - ar_huk_7268.astype(jp.float32))
                )
                r_blick_cost = (
                    (0.85 * self._huvud_blick_stab_w)
                    * (
                        _B(_eh_y / 0.08727)
                        + 0.50 * _B((_hw_z - wz_eff_cmd) / 0.50)
                        + 0.35 * _B(_hr_p / 0.10)
                        + 0.65 * _B(_eh_p / 0.10)
                    )
                    * move_gate * (1.0 - ar_huk_7268.astype(jp.float32))
                )
            else:
                r_p_blick = 0.0
                r_blick_cost = 0.0
            # Koefficientsumma: 84,0 (Alt 5119 / Astra §10.3 för fyrfotingar, oförändrad för tvåbenta T. rex!)
            if ar_alt5095:
                # Alt 5298 (Rorelser): Astra §10.3 + Alt 5227 bevisad icke-mättad Huber+linjär fotglidskostnad,
                # full posereferens (6,0 i stället för 2,0), bredare MJX-glidkontakt (1,5 cm) och mjuk ledgränsbroms.
                v0 = jp.abs(cmd[0])
                L_glid = jp.where(
                    jp.abs(cmd[2]) > 0.01,
                    0.12,
                    jp.where(v0 > 1.5 * self._ref_v, 0.14, 0.08),
                )
                # Alt 6218 (Astra 6.3): enhetlig kontaktgräns max(0,0035 m, 0,003*hoft_m) för samtliga fyrfotingar
                # (matchar C-utvärderingens kontakt_m; tidigare fick Torosaurus 28,4 mm och Edmontosaurus 36,1 mm).
                c_kon_golv = max(0.0035, 0.003 * self._hoft_m)
                C_kon = foot_z <= c_kon_golv
                if "edmo5684" in self._p0a_idx:
                    C_kon = foot_z <= self._contact_z
                n_kon = jp.sum(C_kon.astype(jp.float32))
                u_glid = jp.where(C_kon, foot_v_xy / L_glid, 0.0)
                rv_ny = (
                    20.0 / (1.0 + jp.square((vbar - cmd[0]) / jp.maximum(0.12, 0.12 * v0)))
                    + 4.0 / (1.0 + jp.square(linvel[1] / 0.25))
                )
                rs_ny = (
                    16.0 * jp.sum(jp.where(C_kon, 1.0 / (1.0 + u_glid), 0.0)) / jp.maximum(n_kon, 1.0)
                    + 8.0 * (n_kon > 0.0).astype(jp.float32) / (1.0 + jp.square(jp.maximum(0.0, jp.max(u_glid) - 0.6)))
                )
                # Alt 5414: breddad sjunk-belöning + icke-mättad linjär sjunkbroms under -0,4 cm (löser z_min=-1,9cm!)
                rz_ny = 8.0 * jp.exp(-jp.maximum(0.0, -jp.min(foot_z) / self._hoft_m - 0.0015) / 0.004)
                sink_m = jp.maximum(0.0, -foot_z - 0.004)
                r_sink_cost = 650.0 * (jp.mean(sink_m) + jp.max(sink_m)) * move_gate
                # Alt 5414: skärpt icke-mättad fotglidsbroms (både snitt + värsta glidande fot, brant ned till 0,03 m/s!)
                slip_err = jp.maximum(0.0, foot_v_xy - 0.03) * C_kon.astype(jp.float32)
                slip_huber = jp.where(slip_err <= 0.08, 0.5 * jp.square(slip_err) / 0.08, slip_err - 0.04)
                _slip_m4 = float(getattr(self._config, "feet_slip_mult", 1.0))
                _jnt_m4 = float(getattr(self._config, "jnt_lim_mult", 1.0))
                r_slip_cost = _slip_m4 * (
                    32.0 * jp.sum(slip_huber) / jp.maximum(n_kon, 1.0)
                    + 20.0 * jp.max(slip_huber)
                ) * move_gate
                # Mjuk ledgränsbroms (4 % marginal innanför jnt_range; Alt 6504 P1: valfritt 10 % på bak_fot_*_roll & svans_rot_pitch)
                jnt_span = jp.maximum(0.08, self._jnt_hi - self._jnt_lo)
                if bool(getattr(self._config, "fot_svans_marg_10", False)):
                    jnt_marg = jp.where(self._jnt_marg_extra > 0.0, self._jnt_marg_extra, 0.04) * jnt_span
                else:
                    jnt_marg = 0.04 * jnt_span
                over_lo = jp.maximum(0.0, (self._jnt_lo + jnt_marg) - data.qpos[7:])
                over_hi = jp.maximum(0.0, data.qpos[7:] - (self._jnt_hi - jnt_marg))
                r_jnt_lim_cost = (10.0 * _jnt_m4) * jp.sum(jp.square((over_lo + over_hi) / jnt_marg))
                # Alt 5612 (Rorelser): Täpp till framfotslyfts-kryphålet (upptäckt i Alt 5578 där Edmontosaurus
                # skummade framfötterna 2-4 cm över golvet med 13 % stöd för att slippa r_slip_cost):
                # 1) Mjukt golv på värsta fotens stödandel (min_stod_ema) grindar både fart- och glidbelöning.
                # 2) Icke-mättad kostnad r_min_stod_cost under 42 % stödandel gör lyft fot alltid dyrare än markglid.
                # Vid ren 4-fotagång (>= 42 % på alla 4 fötter, t.ex. gröna Triceratops 54 %) är påverkan exakt 0,0!
                min_stod_ema = jp.min(foot_contact_ema_ny)
                stod_port = jp.where(is_moving, jp.clip(min_stod_ema / 0.38, 0.15, 1.0), 1.0)
                # Alt 6218 + Alt 6249: skärpt stödkrav (45->70), starkare direkt fartbrist utan move_gate (18->45 så
                # Didelphodon faktiskt når målfart >= 0,52 m/s!) och mjukt logaddexp-golv så gradienten inte släcks.
                r_min_stod_cost = 70.0 * jp.maximum(0.0, 0.42 - min_stod_ema) * move_gate
                # Alt 6291 (Astra Omg3 §4.3): direkt flygkostnad i fyrbent net_4 (täpper belöningsluckan mot hoppande gång!)
                _fyr_flyg_w = float(getattr(self._config, "fyrbent_flyg_kostnad", 0.0))
                all_air_4 = (~contact[0] & ~contact[1] & ~contact[2] & ~contact[3]).astype(jp.float32)
                r_flight_cost_4 = (_fyr_flyg_w * (all_air_4 + 0.35 * r_flight)) * move_gate if _fyr_flyg_w > 0.0 else 0.0
                want_move_4 = (jp.abs(cmd[0]) > 0.10).astype(jp.float32)
                r_v_brist_4 = want_move_4 * 45.0 * jp.square(
                    jp.maximum(0.0, 0.90 * jp.abs(cmd[0]) - vbar) / jp.maximum(0.25, jp.abs(cmd[0]))
                )
                # Alt 6504 (Astra P3): riktad rakgångskostnad mot sidofart och kroppsroll för stora fyrfotingar
                _fyr_rak_w = float(getattr(self._config, "fyrbent_rak_w", 0.0))
                if _fyr_rak_w > 0.0:
                    _is_str_4 = (jp.abs(cmd[2]) < 0.01).astype(jp.float32)
                    r_rak_4 = _is_str_4 * _fyr_rak_w * (_B(linvel[1] / 0.20) + _B(grav[1] / 0.05236)) * move_gate
                else:
                    r_rak_4 = 0.0
                # Alt 6730 (Håkans fynd 2026-12-26): återinför höfthöjdsbelöning + hukbroms i fyrbenta net_4
                # (r_height saknades helt i positiv_exp_beloning, vilket fick Triceratops att sjunka 26 cm
                # under gång: 1,64 m -> 1,40 m med ständigt +28° böjda bakknän). Valbar via fyrbent_hoft_hojd_w.
                _hoft_w4 = float(getattr(self._config, "fyrbent_hoft_hojd_w", 0.0))
                if _hoft_w4 > 0.0:
                    r_p_hoft_4 = _hoft_w4 * jp.exp(-r_height / 0.008) * move_gate
                    _huk_brist = jp.maximum(
                        0.0, (0.96 * hoft_z_mal - data.xpos[self._backen_id, 2]) / max(0.2, self._hoft_m)
                    )
                    r_huk_cost_4 = (2.5 * _hoft_w4) * _huk_brist * move_gate
                else:
                    r_p_hoft_4 = 0.0
                    r_huk_cost_4 = 0.0
                # Alt 6965: när djuret beordras gå framåt (want_move_4=1) får stå-stilla INTE skörda fulla pose-/balanspoäng
                _gate_bas_65 = (0.20 + 0.80 * move_gate) if bool(getattr(self._config, "alt6965_universell", False)) else 1.0
                pos_sum_raw = (
                    move_gate * (stod_port * (rv_ny + rs_ny) + rz_ny)
                    + _gate_bas_65 * (
                        1.45 * r_p_yaw
                        + 0.70 * r_p_stod
                        + 0.75 * r_p_sym
                        + 0.65 * r_p_phase
                        + 1.00 * r_p_pose
                        + 0.75 * r_p_bal
                        + 0.35 * r_p_stab
                        + 0.60 * r_p_mjuk
                        + r_p_hoft_4
                        + r_p_blick
                    )
                )
                # Alt 6838 + Alt 6842 (Håkans fasta skyddsstandard): tramp på stället, stillastående, svingryck & höftsänkning
                _ny_plant_4 = C_kon & (~state.info["last_contact"])
                _min_stegl_4 = 0.35 if self._hoft_m >= 1.60 else max(0.06, min(0.35, 0.22 * self._hoft_m))
                _d_steg_4 = jp.linalg.norm(foot_xy - state.info["last_plant_xy"], axis=-1)
                _w_tramp_4 = float(getattr(self._config, "alt6838_tramp_w", 0.0))
                _w_stilla_4 = float(getattr(self._config, "alt6838_stilla_w", 0.0))
                _w_sving_4 = float(getattr(self._config, "alt6842_sving_w", 0.0))
                _w_hryck_4 = float(getattr(self._config, "alt6842_hoft_ryck_w", 0.0))
                r_tramp_4 = _w_tramp_4 * jp.sum(
                    jp.maximum(0.0, (_min_stegl_4 - _d_steg_4) / _min_stegl_4) * _ny_plant_4.astype(jp.float32)
                )
                r_stilla_4 = _w_stilla_4 * (1.0 - move_gate) * (
                    jp.mean(contact.astype(jp.float32)) - 1.5 * jp.sum(_ny_plant_4.astype(jp.float32))
                )
                _v_fot_max_4 = 10.0 * math.sqrt(max(0.15, self._hoft_m / 2.0))
                r_sving_4 = _w_sving_4 * jp.sum(jp.maximum(0.0, foot_v_xy - _v_fot_max_4))
                _dz_ned_4 = jp.maximum(0.0, state.info["prev_hoft_z"] - data.xpos[self._backen_id, 2])
                _gr_dz_4 = max(0.012, 0.050 * (self._hoft_m / 2.2))
                r_hryck_4 = _w_hryck_4 * jp.maximum(0.0, (_dz_ned_4 - _gr_dz_4) / _gr_dz_4)

                # Alt 6867/6886 (Håkans beslut 2026-12-27): trygg elefant-/noshörningsgång för tunga fyrbenta
                # Mäter exakt fysisk golvkontakt på de 4 bärande fotkapslarna ([FR, FL, RR, RL]) -> 4/4 fötter = 100 % vid vila!
                _w_enfot_6867 = float(getattr(self._config, "alt6867_enfot_w", 0.0))
                _w_trefot_6867 = float(getattr(self._config, "alt6867_trefot_w", 0.0))
                _w_roll_6867 = float(getattr(self._config, "alt6867_roll_w", 0.0))
                _w_duns_6867 = float(getattr(self._config, "alt6867_duns_w", 0.0))
                _w_frigang_6867 = float(getattr(self._config, "alt6867_frigang_w", 0.0))
                if getattr(self, "_har_fot_huvud_geom", False):
                    _fz_eff_6867 = jp.maximum(
                        0.0,
                        data.geom_xpos[self._fot_huvud_ids_jp, 2]
                        - self._fot_huvud_hl_jp * jp.abs(data.geom_xmat[self._fot_huvud_ids_jp, 2, 2])
                        - self._fot_huvud_r_jp,
                    )
                    _stod_6867 = _fz_eff_6867 <= 0.015
                else:
                    _fz_eff_6867 = jp.maximum(0.0, foot_z)
                    _stod_6867 = _fz_eff_6867 <= 0.045
                _n_stod_6867 = jp.sum(_stod_6867.astype(jp.float32))
                if bool(getattr(self._config, "alt6956_fart_stod", False)):
                    # Alt 6956 (Astra 6.3 §3): hastighetsberoende stödkrav — 75–80 % 3-fots elefantgång i skritt (<=1,2 m/s),
                    # mjuk övergång till snabb 2–3-fots elefantlunk (>1,5 m/s) med HÅRT 0 %-svävfasförbud på alla farter!
                    _s_fast_6956 = jp.clip((jp.abs(cmd[0]) - 1.20) / 0.40, 0.0, 1.0)
                    _r_flyg_6956 = 45.0 * (_n_stod_6867 < 0.5).astype(jp.float32)
                    r_enfot_6867 = (_w_enfot_6867 * (1.0 - 0.45 * _s_fast_6956) * (_n_stod_6867 <= 1.5).astype(jp.float32) if _w_enfot_6867 > 0.0 else 0.0) + _r_flyg_6956
                    if _w_trefot_6867 > 0.0:
                        _lag_fart_6867 = (jp.abs(cmd[0]) < 0.85).astype(jp.float32)
                        r_trefot_6867 = _w_trefot_6867 * (1.0 - _s_fast_6956) * (_n_stod_6867 < 2.5).astype(jp.float32) * (0.45 + 0.55 * _lag_fart_6867)
                    else:
                        r_trefot_6867 = 0.0
                else:
                    r_enfot_6867 = _w_enfot_6867 * (_n_stod_6867 <= 1.5).astype(jp.float32) if _w_enfot_6867 > 0.0 else 0.0
                    if _w_trefot_6867 > 0.0:
                        _lag_fart_6867 = (jp.abs(cmd[0]) < 0.85).astype(jp.float32)
                        r_trefot_6867 = _w_trefot_6867 * (_n_stod_6867 < 2.5).astype(jp.float32) * (0.45 + 0.55 * _lag_fart_6867)
                    else:
                        r_trefot_6867 = 0.0
                if _w_roll_6867 > 0.0:
                    r_roll_6867 = _w_roll_6867 * (
                        jp.square(jp.maximum(0.0, jp.abs(grav[1]) - 0.025) / 0.030)
                        + 0.40 * jp.square(data.qvel[3] / 0.28)
                        + 0.30 * jp.square(data.qvel[2] / 0.22)
                    )
                else:
                    r_roll_6867 = 0.0
                if _w_duns_6867 > 0.0:
                    r_duns_6867 = _w_duns_6867 * jp.sum(
                        _ny_plant_4.astype(jp.float32)
                        * jp.maximum(0.0, jp.abs(data.qvel[2]) + 0.35 * foot_v_xy - 0.20)
                    )
                else:
                    r_duns_6867 = 0.0
                if _w_frigang_6867 > 0.0:
                    _mal_frigang_6867 = max(0.040, 0.032 * self._hoft_m)
                    r_frigang_6867 = _w_frigang_6867 * move_gate * jp.sum(
                        (~_stod_6867).astype(jp.float32)
                        * (foot_v_xy > 0.25).astype(jp.float32)
                        * jp.maximum(0.0, (_mal_frigang_6867 - _fz_eff_6867) / _mal_frigang_6867)
                    )
                else:
                    r_frigang_6867 = 0.0

                # Alt 6965 (Astra 6.3 universella skalningslagar): per-fot duty (både min & max!),
                # separat per-fot svinglyft (fram vs bak!), hårt kurs-/sidodriftslås och dämpade nedslag.
                _sole_duty_ny = 0.985 * state.info.get("sole_duty_ema", jp.full(self._n_feet, 0.76, dtype=jp.float32)) + 0.015 * _stod_6867.astype(jp.float32)
                _peak_z_prev = state.info.get("foot_swing_peak_z", jp.full(self._n_feet, 0.15, dtype=jp.float32))
                _peak_z_ny = jp.where(_stod_6867, jp.zeros_like(_peak_z_prev), jp.maximum(_peak_z_prev, _fz_eff_6867))
                if bool(getattr(self._config, "alt6965_universell", False)):
                    _fr_cmd = jp.square(jp.abs(cmd[0])) / (9.81 * max(0.05, self._hoft_m))
                    # Froude-beroende per-fot duty-mål (0.86 kryp -> 0.76 skritt -> 0.66 rask -> 0.58 lunk)
                    _duty_mal_65 = jp.where(
                        _fr_cmd <= 0.02, 0.85,
                        jp.where(_fr_cmd <= 0.08, 0.82 - 0.08 * ((_fr_cmd - 0.02) / 0.06),
                        jp.where(_fr_cmd <= 0.20, 0.74 - 0.10 * ((_fr_cmd - 0.08) / 0.12),
                                 jp.maximum(0.56, 0.64 - 0.08 * ((_fr_cmd - 0.20) / 0.25))))
                    )
                    _duty_lo_65 = _duty_mal_65 - 0.05
                    _duty_hi_65 = jp.minimum(0.86, _duty_mal_65 + 0.06)
                    _under_duty_65 = jp.maximum(0.0, _duty_lo_65 - _sole_duty_ny)
                    _over_duty_65 = jp.maximum(0.0, _sole_duty_ny - _duty_hi_65)
                    # Positiv per-fot duty-belöning (kräver move_gate!) + måttlig straffterm på want_move_4 (kan ej smitas undan via stå-stilla!)
                    r_duty_pos_65 = move_gate * (
                        16.0 * jp.mean(jp.exp(-jp.square((_sole_duty_ny - _duty_mal_65) / 0.10)))
                        + 12.0 * jp.exp(-jp.square((jp.min(_sole_duty_ny) - _duty_mal_65) / 0.10))
                    )
                    r_duty_perfot_65 = want_move_4 * (
                        20.0 * (jp.sum(_under_duty_65) + jp.max(_under_duty_65))
                        + 16.0 * (jp.sum(_over_duty_65) + jp.max(_over_duty_65))
                    )
                    # Separat svinglyft fram vs bak (z_lyft_fram, z_lyft_bak) + tak mot studsiga framben!
                    _zf_mal = float(getattr(self._config, "alt6965_z_lyft_fram", 0.13))
                    _zb_mal = float(getattr(self._config, "alt6965_z_lyft_bak", 0.18))
                    _z_mal_vec = jp.array([_zf_mal, _zf_mal, _zb_mal, _zb_mal], dtype=jp.float32)
                    _rz_norm = rz / max(1e-4, float(self._swing_height))
                    _z_ref_perfot = _rz_norm * _z_mal_vec * is_moving.astype(jp.float32)
                    _i_sving_ref = (_z_ref_perfot > 0.025).astype(jp.float32)
                    _lyft_brist = jp.maximum(0.0, (_z_ref_perfot - _fz_eff_6867) / jp.maximum(0.05, _z_mal_vec))
                    _lyft_over = jp.maximum(0.0, (_fz_eff_6867 - 1.35 * _z_mal_vec) / jp.maximum(0.05, _z_mal_vec))
                    r_lyft_perfot_65 = want_move_4 * (
                        8.0 * jp.sum(_i_sving_ref * jp.square(_lyft_brist))
                        + 8.0 * jp.sum(jp.square(_lyft_over))
                    )
                    # Hårt kurs- & sidodriftslås vid rak gång (mål |yaw| <= 4°, sido <= 20 cm)
                    _is_rak_65 = (jp.abs(cmd[2]) < 0.01).astype(jp.float32)
                    _y_drift_65 = data.xpos[self._backen_id, 1] - state.info.get("start_y", jp.float32(0.0))
                    r_kurs_65 = _is_rak_65 * want_move_4 * (
                        10.0 * _B(_y_drift_65 / 0.16)
                        + 14.0 * _B(yaw_err / 0.05236)
                    )
                    # Mjuk 4-fots/3-fots tyngdöverföring i skritt (Fr <= 0.09) + hårt 0 %-svävfasförbud
                    _i_skritt_65 = (_fr_cmd <= 0.09).astype(jp.float32)
                    r_stod_pos_65 = move_gate * _i_skritt_65 * (
                        6.0 * (_n_stod_6867 >= 2.5).astype(jp.float32)
                        + 4.0 * (_n_stod_6867 >= 3.5).astype(jp.float32)
                    )
                    r_stod_balans_65 = (
                        want_move_4 * _i_skritt_65 * 8.0 * (_n_stod_6867 < 2.5).astype(jp.float32)
                        + 50.0 * (_n_stod_6867 < 0.5).astype(jp.float32)
                    )
                    r_alt6965_cost = (r_duty_perfot_65 + r_lyft_perfot_65 + r_kurs_65 + r_stod_balans_65) - (r_duty_pos_65 + r_stod_pos_65)
                else:
                    r_alt6965_cost = 0.0

                net_4 = (
                    pos_sum_raw + r_stilla_4
                    - r_slip_cost - r_sink_cost - r_jnt_lim_cost - r_min_stod_cost
                    - r_flight_cost_4 - r_v_brist_4 - r_rak_4 - r_huk_cost_4 - r_blick_cost
                    - r_tramp_4 - r_sving_4 - r_hryck_4
                    - r_enfot_6867 - r_trefot_6867 - r_roll_6867 - r_duns_6867 - r_frigang_6867
                    - r_alt6965_cost
                )
                pos_sum = 5.0 * jp.logaddexp(0.0, net_4 / 5.0)
                # Alt 6504 (Astra P2 + 0.5-golv mot tidiga fall): frekvenskostnad för p90-överskridanden efter logaddexp
                _gf_w4 = float(getattr(self._config, "glid_frekv_w", 0.0))
                if _gf_w4 > 0.0:
                    _gk_w4 = float(getattr(self._config, "glid_kant_w", 0.0))
                    _e_gf4 = jp.clip((foot_v_xy - 0.09) / 0.06, 0.0, 1.0)
                    _kant_gf4 = C_kon & (~state.info["last_contact"])
                    _p_gf4 = C_kon.astype(jp.float32) * _e_gf4 * (1.0 + _gk_w4 * _kant_gf4.astype(jp.float32))
                    _rak_gf4 = ((jp.abs(cmd[2]) < 0.01) & (cmd[0] > 0.10)).astype(jp.float32)
                    pos_sum = jp.maximum(0.5, pos_sum - _gf_w4 * _rak_gf4 * jp.max(_p_gf4))
                rew_dict["tracking_lin_vel"] = move_gate * rv_ny
                rew_dict["feet_slip"] = move_gate * rs_ny - r_slip_cost
                rew_dict["feet_sink"] = move_gate * rz_ny - r_sink_cost
            else:
                if ar_tvabent_glid:
                    # Alt 5888 (Astra 6.3): omättade mjuka kurs-/pitch-/fartkostnader (B(x)=x^2/(1+x^2)) så girgradienten
                    # inte slocknar vid 2,36° och rovdinosaurierna håller målfarten utan att sakta in!
                    v0_3 = jp.maximum(0.5, jp.abs(cmd[0]))
                    dv_3 = (vbar - cmd[0]) / v0_3
                    r_vel_tight_2 = (30.0 / (1.0 + jp.square(dv_3 / 0.14))) * move_gate
                    r_vel_cost_2 = 42.0 * jp.maximum(0.0, jp.abs(dv_3) - 0.07) * move_gate
                    pos_sum_base = (
                        r_vel_tight_2 + r_p_yaw + r_p_slip + r_p_sink + r_p_stod
                        + r_p_sym + r_p_phase + r_p_pose + r_p_bal + r_p_stab + r_p_mjuk + r_p_blick
                    )
                    C_kon_2 = foot_z <= kontakt_golv_2
                    n_kon_2 = jp.sum(C_kon_2.astype(jp.float32))
                    slip_err_2 = jp.maximum(0.0, foot_v_xy - 0.020) * C_kon_2.astype(jp.float32)
                    slip_hub_2 = jp.where(
                        slip_err_2 <= 0.08,
                        0.5 * jp.square(slip_err_2) / 0.08,
                        slip_err_2 - 0.04,
                    )
                    # Alt 6058 + Alt 6218/6249: måttlig kant-/överskottsbroms (8/4 i stället för 24/12 som fick T. rex/Nano
                    # att börja hoppa vid steg 60-100 % i Alt 6218) + starkare flygfasbroms (25->45)!
                    kant_2 = C_kon_2 & (~state.info["last_contact"])
                    overskott_2 = jp.maximum(foot_v_xy - 0.10, 0.0)
                    _slip_m2 = float(getattr(self._config, "feet_slip_mult", 1.0))
                    _jnt_m2 = float(getattr(self._config, "jnt_lim_mult", 1.0))
                    r_slip_cost_2 = _slip_m2 * (
                        30.0 * jp.sum(slip_hub_2) / jp.maximum(n_kon_2, 1.0)
                        + 19.0 * jp.max(slip_hub_2)
                        + 12.0 * jp.max(jp.maximum(foot_v_xy - 0.14, 0.0) * C_kon_2.astype(jp.float32))
                        + 8.0 * jp.max(overskott_2 * C_kon_2.astype(jp.float32))
                        + 4.0 * jp.max(overskott_2 * kant_2.astype(jp.float32))
                    ) * move_gate
                    # Alt 5888 (Astra 6.3): icke-mättad fotsjunkbroms under -2 mm
                    sink_m_2 = jp.maximum(0.0, -foot_z - 0.002)
                    r_sink_cost_2 = 1300.0 * (jp.mean(sink_m_2) + jp.max(sink_m_2)) * move_gate
                    jnt_span_2 = jp.maximum(0.08, self._jnt_hi - self._jnt_lo)
                    if bool(getattr(self._config, "fot_svans_marg_10", False)):
                        jnt_marg_2 = jp.where(self._jnt_marg_extra > 0.0, self._jnt_marg_extra, 0.05) * jnt_span_2
                    else:
                        jnt_marg_2 = 0.05 * jnt_span_2
                    over_lo_2 = jp.maximum(0.0, (self._jnt_lo + jnt_marg_2) - data.qpos[7:]) * self._jnt_lim_mask
                    over_hi_2 = jp.maximum(0.0, data.qpos[7:] - (self._jnt_hi - jnt_marg_2)) * self._jnt_lim_mask
                    r_jnt_lim_2 = (12.0 * _jnt_m2) * jp.sum(jp.square((over_lo_2 + over_hi_2) / jnt_marg_2))
                    r_flight_cost_2 = 45.0 * r_flight * move_gate
                    is_straight_2 = (jp.abs(cmd[2]) < 0.01).astype(jp.float32)
                    # Alt 6291 (Astra Omg3 §5.4): omättad mjuk girkostnad (undviker -104,5-mättningen vid 11° i Alt 6278a!)
                    ar_steg2_rak = float(getattr(self._config, "rak_v_mal", 0.0)) > 0.0
                    w_yaw_s2 = 10.0 if ar_steg2_rak else 10.0
                    w_yaw_b_s2 = 16.0 if ar_steg2_rak else 0.0
                    s_yaw_s2 = 0.05236
                    w_roll_s2 = 22.0 if ar_steg2_rak else 14.0
                    s_roll_s2 = 0.042 if ar_steg2_rak else 0.052
                    _yaw_k_w = jp.where(kk_pre > 0, jp.float32(0.25), jp.float32(1.0))
                    _push_bal_w = jp.where(kk_pre > 0, jp.float32(1.50), jp.float32(1.0))
                    r_yaw_vy_2 = (
                        is_straight_2 * (
                            _yaw_k_w * w_yaw_s2 * (jp.sqrt(1.0 + jp.square(yaw_err / s_yaw_s2)) - 1.0) * move_gate
                            + _yaw_k_w * w_yaw_b_s2 * _B(yaw_err / 0.05236) * move_gate
                            + _push_bal_w * 26.0 * _B(linvel[1] / 0.14)
                            + _push_bal_w * 24.0 * _B(grav[1] / s_roll_s2)
                        )
                        + (1.0 - is_straight_2) * _push_bal_w * (10.0 * _B(linvel[1] / 0.20) + 14.0 * _B(grav[1] / 0.070))
                        + (1.0 - move_gate) * (14.0 * _B(linvel[0] / 0.18)) * (1.0 - ar_huk_7268.astype(jp.float32))
                    )
                    r_mjuk_2 = 5.0 * jp.minimum(3.0, r_rate / 0.10) * move_gate
                    r_pitch_2 = 16.0 * _B(grav[0] / 0.09) * (1.0 - ar_huk_7268.astype(jp.float32))
                    if self._ar_trex_head_pitch:
                        huv_pitch_now = data.xmat[self._huvud_body_id].reshape(3, 3)[2, 0]
                        r_pitch_2 = r_pitch_2 + 8.0 * _B((huv_pitch_now - self._huvud_pitch_ref) / 0.12) * move_gate * (1.0 - ar_huk_7268.astype(jp.float32))
                    # Alt 6838 + Alt 6842 (Håkans fasta skyddsstandard): tramp på stället, stillastående, svingryck & höftsänkning
                    _ny_plant_2 = C_kon_2 & (~state.info["last_contact"])
                    _min_stegl_2 = 0.35 if self._hoft_m >= 1.60 else max(0.06, min(0.35, 0.22 * self._hoft_m))
                    _d_steg_2 = jp.linalg.norm(foot_xy - state.info["last_plant_xy"], axis=-1)
                    _w_tramp_2 = float(getattr(self._config, "alt6838_tramp_w", 0.0))
                    _w_stilla_2 = float(getattr(self._config, "alt6838_stilla_w", 0.0))
                    _w_sving_2 = float(getattr(self._config, "alt6842_sving_w", 0.0))
                    _w_hryck_2 = float(getattr(self._config, "alt6842_hoft_ryck_w", 0.0))
                    r_tramp_2 = _w_tramp_2 * jp.sum(
                        jp.maximum(0.0, (_min_stegl_2 - _d_steg_2) / _min_stegl_2) * _ny_plant_2.astype(jp.float32)
                    )
                    r_stilla_2 = _w_stilla_2 * (1.0 - move_gate) * (
                        jp.mean(contact.astype(jp.float32)) - 1.5 * jp.sum(_ny_plant_2.astype(jp.float32))
                    )
                    _v_fot_max_2 = 10.0 * math.sqrt(max(0.15, self._hoft_m / 2.0))
                    r_sving_2 = _w_sving_2 * jp.sum(jp.maximum(0.0, foot_v_xy - _v_fot_max_2))
                    _dz_ned_2 = jp.maximum(0.0, state.info["prev_hoft_z"] - data.xpos[self._backen_id, 2])
                    _gr_dz_2 = max(0.012, 0.050 * (self._hoft_m / 2.2))
                    r_hryck_2 = _w_hryck_2 * jp.maximum(0.0, (_dz_ned_2 - _gr_dz_2) / _gr_dz_2)
                    r_7268_bonus = jp.float32(0.0)
                    if _ar_7268 and self._huvud_body_id >= 0:
                        _hm_7268 = data.xmat[self._huvud_body_id].reshape(3, 3)
                        _nos_z_7268 = data.xpos[self._huvud_body_id, 2] + jp.float32(1.15) * _hm_7268[2, 0]
                        _both_on_7268 = (contact[0] & contact[1]).astype(jp.float32)
                        _v_xy_7268 = jp.sqrt(linvel[0] * linvel[0] + linvel[1] * linvel[1] + jp.float32(1e-8))
                        _r_huk_7268 = ar_huk_7268.astype(jp.float32) * (
                            jp.float32(38.0) * jp.exp(-jp.square((_nos_z_7268 - jp.float32(0.28)) / jp.float32(0.42))) * _both_on_7268 * jp.exp(-_v_xy_7268 / jp.float32(0.14)) * jp.exp(-jp.abs(grav[1]) / jp.float32(0.08))
                            + jp.float32(12.0) * _both_on_7268 * jp.exp(-_v_xy_7268 / jp.float32(0.12))
                            - jp.float32(25.0) * jp.maximum(jp.float32(0.0), jp.float32(0.08) - _nos_z_7268) / jp.float32(0.08)
                            - jp.float32(18.0) * (jp.float32(1.0) - _both_on_7268)
                        )
                        _r_bak_7268 = ar_bak_7268.astype(jp.float32) * (
                            jp.float32(18.0) * jp.exp(-jp.square((linvel[0] - cmd[0]) / jp.float32(0.35))) * jp.exp(-jp.square(grav[1] / jp.float32(0.09))) * (jp.float32(1.0) - jp.float32(0.85) * r_flight)
                        )
                        r_7268_bonus = _r_huk_7268 + _r_bak_7268

                    net_2 = pos_sum_base + r_stilla_2 + r_7268_bonus - r_vel_cost_2 - r_slip_cost_2 - r_sink_cost_2 - r_jnt_lim_2 - r_flight_cost_2 - r_yaw_vy_2 - r_mjuk_2 - r_pitch_2 - r_arm_svans_mark - c_arm_lugn - r_blick_cost - r_tramp_2 - r_sving_2 - r_hryck_2
                    # Alt 6058 (Astra 6.3): mjukt golv 5*logaddexp(0, net/5) så gradienten aldrig släcks vid noll!
                    pos_sum = 5.0 * jp.logaddexp(0.0, net_2 / 5.0)
                    # Alt 6504 (Astra P2 + 0.5-golv mot tidiga fall): frekvenskostnad för p90-överskridanden efter logaddexp
                    _gf_w2 = float(getattr(self._config, "glid_frekv_w", 0.0))
                    if _gf_w2 > 0.0:
                        _gk_w2 = float(getattr(self._config, "glid_kant_w", 0.0))
                        _e_gf2 = jp.clip((foot_v_xy - 0.09) / 0.06, 0.0, 1.0)
                        _kant_gf2 = C_kon_2 & (~state.info["last_contact"])
                        _p_gf2 = C_kon_2.astype(jp.float32) * _e_gf2 * (1.0 + _gk_w2 * _kant_gf2.astype(jp.float32))
                        _rak_gf2 = ((jp.abs(cmd[2]) < 0.01) & (cmd[0] > 0.10)).astype(jp.float32)
                        pos_sum = jp.maximum(0.5, pos_sum - _gf_w2 * _rak_gf2 * jp.max(_p_gf2))
                else:
                    pos_sum = jp.maximum(
                        0.0,
                        r_p_vel + r_p_yaw + r_p_slip + r_p_sink + r_p_stod
                        + r_p_sym + r_p_phase + r_p_pose + r_p_bal + r_p_stab + r_p_mjuk - r_arm_svans_mark - c_arm_lugn,
                    )
            total = (1.0 - done) * (pos_sum * self.dt) - 5.0 * done
        else:
            # Självmordsskydd (Alt 4757/4759): när raw_sum < 0 begränsas steggolv-straffet till högst -0,004/steg
            # (max -2,0 över 500 levande steg) medan fall (done=1) kostar -5,0 -> att kasta sig i backen kan ALDRIG
            # bli mer lönsamt än att stå kvar och lära sig gå, samtidigt som stå still (move_gate=0) ger 0 gratispoäng!
            neg_step = -0.004 * jp.tanh(jp.maximum(0.0, -raw_sum) / 80.0)
            total_step = jp.where(raw_sum >= 0.0, raw_sum * self.dt, neg_step)
            total = total_step - 5.0 * done
        reward = jp.where(jp.isnan(total), -5.0, jp.clip(total, -5.0, 5.0))

        if self._har_ref:
            # Alt 4902 / Alt 7268: vid bakåtgång (cmd[0] < -0,10) körs gångfasen BAKLÄNGES så fötterna lyfter & backar naturligt!
            _v_fas_in = jp.abs(cmd[0]) if _ar_7268 else cmd[0]
            freq_scale = berakna_fas_frekvensskala(_v_fas_in, self._ref_v, jp)
            freq = freq_scale / max(0.3, self._ref_cykel_s)
        else:
            freq = self._gait_freq_base * jp.clip(jp.abs(cmd[0]) / max(0.5, 0.7 * float(self._config.v_max)), 0.75, 1.35)
        _sgn_fas = jp.where(_ar_7268 & (cmd[0] < jp.float32(-0.10)), jp.float32(-1.0), jp.float32(1.0))
        phase_ny = jp.where(
            is_moving,
            jp.mod(state.info["phase"] + _sgn_fas * 2.0 * jp.pi * self.dt * freq + jp.pi, 2.0 * jp.pi) - jp.pi,
            self._base_phase,
        )
        rng, k_cmd = jax.random.split(state.info["rng"])
        step_ny = state.info["step"] + 1
        cmd_dur = state.info.get("cmd_dur", jp.int32(250))
        bytt_cmd = (step_ny % cmd_dur) == 0
        cmd_ny = jp.where(bytt_cmd, self._sample_cmd(k_cmd), cmd)
        target_yaw_ny = jp.where(bytt_cmd, yaw_now, target_yaw_step)

        _ny_plant_upd = slip_contact & (~state.info["last_contact"])
        info_ny = dict(state.info)
        info_ny.update({
            "rng": rng,
            "step": step_ny,
            "command": cmd_ny,
            "target_yaw": target_yaw_ny,
            "last_act": act_filt,
            "phase": phase_ny,
            "feet_air_time": air_time * (~contact),
            "feet_stance_time": stance_time,
            "foot_step_ema": foot_step_ema_ny,
            "foot_contact_ema": foot_contact_ema_ny,
            "sole_duty_ema": _sole_duty_ny if ar_alt5095 else state.info.get("sole_duty_ema", jp.full(self._n_feet, 0.76, dtype=jp.float32)),
            "foot_swing_peak_z": _peak_z_ny if ar_alt5095 else state.info.get("foot_swing_peak_z", jp.full(self._n_feet, 0.15, dtype=jp.float32)),
            "start_y": jp.where(bytt_cmd, data.xpos[self._backen_id, 1], state.info.get("start_y", jp.float32(0.0))),
            "last_contact": slip_contact,
            "prev_foot_xy": foot_xy,
            "last_plant_xy": jp.where(_ny_plant_upd[:, None], foot_xy, state.info["last_plant_xy"]),
            "prev_hoft_z": data.xpos[self._backen_id, 2],
            "vbar": jp.where(bytt_cmd, linvel[0], vbar),
            "prev_huv_yaw": _huv_yaw_ny,
            "prev_huv_pitch": _huv_pitch_ny,
        })
        metrics_ny = dict(state.metrics)
        for k in rew_dict:
            metrics_ny[f"reward/{k}"] = rew_dict[k]
        obs = self._get_obs(data, info_ny)
        return state.replace(data=data, obs=obs, reward=reward, done=done, metrics=metrics_ny, info=info_ny)


def k1_cpu_nollprov(env: DinoPlaygroundEnv, namn: str, v_test: float) -> bool:
    """K1 Obligatorisk < 1 min CPU-nollgrind som MÅSTE vara GRÖN före varje GPU-start!"""
    m = env.mj_model
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    d.qpos[:] = np.array(env._init_q)
    d.qvel[:] = 0.0
    d.ctrl[:] = np.array(env._default_pose)
    mujoco.mj_forward(m, d)

    all_fids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in env._map_doc["fot_sites"]]
    z_fot_start = min(float(d.site_xpos[i, 2]) for i in all_fids)
    x0 = float(d.xpos[env._backen_id, 0])
    max_vz = 0.0
    huvs, pitchs = [], []
    steg = 0
    substeps = int(env.n_substeps)
    for s in range(260):
        d.ctrl[:] = np.array(env._default_pose)
        for _ in range(substeps):
            mujoco.mj_step(m, d)
        steg += 1
        max_vz = max(max_vz, abs(float(d.qvel[2])))
        mat = d.xmat[env._backen_id].reshape(3, 3)
        pitchs.append(math.degrees(math.asin(max(-1.0, min(1.0, float(-mat[2, 0]))))))
        huvs.append(float(d.site_xpos[env._huvud_id, 2]))
        if d.xpos[env._backen_id, 2] < 0.60 * env._hoft_z_ref or mat[2, 2] < 0.65:
            break
    dx = float(d.xpos[env._backen_id, 0]) - x0
    huv_kvot = float(np.mean(huvs[25:])) / max(0.02, env._huvud_z_ref)
    pitch_med = float(np.mean(pitchs[25:]))

    fel = []
    if abs(z_fot_start) > 0.01:
        fel.append(f"start-z i golvet ({z_fot_start*100:+.1f} cm)")
    if max_vz > 1.0:
        fel.append(f"golvkatapult max|vz|={max_vz:.2f} m/s (>1.0)")
    if steg < 260:
        fel.append(f"föll vid act=0 ({steg}/260)")
    if dx < -0.50:
        fel.append(f"driver baklänges vid act=0 (dx={dx:+.2f} m)")
    huv_max_k1 = 1.25 if env._hoft_m < 0.25 else 1.15
    if not (0.80 <= huv_kvot <= huv_max_k1):
        fel.append(f"huvudhöjd {100*huv_kvot:.0f}% utanför 80-{int(round(100*huv_max_k1))}%")

    # Kontrollera också att vår 65 % gångkurva verkligen har >= 60 % platt nolla
    phis = np.linspace(-math.pi, math.pi, 100, endpoint=False)
    rz_vals = np.array(_gang_fot_hojd(jp.array(phis), env._swing_height, env._duty_factor))
    stod_pct = 100.0 * float(np.mean(rz_vals < 1e-5))
    if stod_pct < 58.0:
        fel.append(f"stödfas {stod_pct:.0f}% < 58%")

    status = "GRÖN" if not fel else "RÖD: " + "; ".join(fel)
    print(
        f"  [K1 CPU-NOLLPROV {namn}] {status} | z_fot0={z_fot_start*100:+.2f}cm max|vz|={max_vz:.2f}m/s "
        f"steg={steg}/260 dx={dx:+.2f}m huv={100*huv_kvot:.0f}% pitch={pitch_med:+.1f}° stödfas={stod_pct:.0f}%",
        flush=True,
    )
    return len(fel) == 0


def _eval_cpu_och_rendera(
    art: str,
    visningsnamn: str,
    slug: str,
    map_doc: dict,
    env: DinoPlaygroundEnv,
    inference_fn,
    farter: list[tuple[str, float]],
    ref_ga: str,
    fbx_path: str,
    ut_dir: str,
) -> dict:
    """K1/K2 deterministisk 5,20 s (260 steg) MuJoCo CPU-utvärdering + HELA 5,20 s (156 rutor @ 30 fps)!"""
    m = env.mj_model
    d = mujoco.MjData(m)
    act_scale_np = np.array(env._act_scale)
    default_pose_np = np.array(env._default_pose)
    orig_pose_np = np.array(env._orig_pose)  # K1 Fix #7: REN original-pose utan gravitations-förspänning!
    q_grav_ff_np = np.array(env._q_grav_ff_np)
    lowers_np = np.array(env._lowers)
    uppers_np = np.array(env._uppers)
    foot_spets = np.array(env._foot_site_ids)
    foot_hal = np.array(env._foot_hal_ids)
    base_phase_np = np.array(env._base_phase)
    dt = float(env.dt)
    substeps = int(env.n_substeps)
    m_kg = float(env._tot_mass)

    rz = np.load(ref_ga, allow_pickle=False)
    q_ref_tab = rz["q_ref"].astype(np.float64)
    q_ref_mean = np.mean(q_ref_tab, axis=0)
    ref_v = float(rz["v_ref"])
    ref_cykel_s = float(rz["cykel_s"])

    # K1 Fix #9: Rendera HELA 5,20 s (156 rutor @ exakt 30 fps) — klipp ALDRIG vid 3,0 s före ett fall!
    fps_vid = 30
    sek_per = 5.20
    n_rutor_vid = int(round(sek_per * fps_vid))  # 156 rutor!
    n_steg_vid = 260
    namn_map = {"langsam": "Långsam gång", "gang": "Naturlig gång", "rask": "Rask gång", "sprint": "Löpning / Sprint"}

    meta_list = []
    qpos_orig_all = []
    qpos_ny_all = []
    rng_key = jax.random.PRNGKey(0)

    print(f"\n=== Alt 3768 (K1+K2 DeepMind mujoco_playground + Brax PPO) CPU-UTVÄRDERING: {visningsnamn} ===")
    for gid, v_mal in farter:
        mujoco.mj_resetData(m, d)
        if env._har_ref and v_mal > 0.10:
            d.qpos[:] = np.array(env._init_q)
            d.qpos[2] = float(np.array(env._z_start_ref_tab)[0])
            d.qpos[7:] = q_ref_tab[0]
            d.qvel[:] = 0.0
            d.qvel[0] = float(v_mal)
            d.qvel[6:] = np.array(env._dq_ref_tab)[0] * (abs(v_mal) / max(0.3, ref_v))
            d.ctrl[:] = np.clip(q_ref_tab[0] + q_grav_ff_np, lowers_np, uppers_np)
        else:
            d.qpos[:] = np.array(env._init_q)
            d.qvel[:] = 0.0
            d.ctrl[:] = default_pose_np
        mujoco.mj_forward(m, d)

        last_act = np.zeros(m.nu, dtype=np.float32)
        phase = base_phase_np.copy()
        prev_foot_xy = 0.5 * (d.site_xpos[foot_spets, :2] + d.site_xpos[foot_hal, :2])
        x0 = float(d.xpos[env._backen_id, 0])

        q_50hz = []
        vs, pitchs, rolls, yaws, huvs, glids, flygs, powers = [], [], [], [], [], [], [], []
        foot_contacts_log = []
        steg = 0
        for s in range(260):
            mat = d.xmat[env._backen_id].reshape(3, 3)
            grav = mat[2, :]
            linvel = mat.T @ d.qvel[:3]
            angvel = d.qvel[3:6]  # K1 Fix #5: ingen dubbelrotering!
            yaw_err = math.atan2(float(mat[1, 0]), float(mat[0, 0]))  # K1 Fix #8
            q_rel = d.qpos[7:] - default_pose_np
            qd = d.qvel[6:] * 0.2
            phase_obs = np.concatenate([np.sin(phase), np.cos(phase)])
            cmd_obs = np.array([v_mal / max(0.5, float(env._config.v_max)), yaw_err, 0.0], dtype=np.float32)
            obs = np.clip(
                np.concatenate([grav, linvel * 0.5, angvel * 0.25, q_rel, qd, last_act, phase_obs, cmd_obs]).astype(np.float32),
                -10.0, 10.0,
            )
            act, _ = inference_fn(jp.array(obs), rng_key)
            act_np = np.clip(np.array(act, dtype=np.float32), -1.0, 1.0)
            act_filt = 0.5 * act_np + 0.5 * last_act
            last_act = act_filt
            if env._har_ref:
                fas_01 = ((float(phase[0]) + math.pi) / (2.0 * math.pi)) % 1.0
                q_base = interpolera_q_ref(fas_01, q_ref_tab, q_ref_mean, orig_pose_np, abs(v_mal), ref_v, np, ramp=1.0)
            else:
                q_base = orig_pose_np
            d.ctrl[:] = np.clip(q_base + q_grav_ff_np + act_filt * act_scale_np, lowers_np, uppers_np)
            for _ in range(substeps):
                mujoco.mj_step(m, d)
            steg += 1
            q_50hz.append(d.qpos.copy())

            mat = d.xmat[env._backen_id].reshape(3, 3)
            linvel = mat.T @ d.qvel[:3]
            vs.append(float(linvel[0]))
            pitchs.append(math.degrees(math.asin(max(-1.0, min(1.0, float(-mat[2, 0]))))))
            rolls.append(abs(math.degrees(math.asin(max(-1.0, min(1.0, float(mat[2, 1])))))))
            yaws.append(abs(math.degrees(math.atan2(float(mat[1, 0]), float(mat[0, 0])))))
            huv_z = float(d.site_xpos[env._huvud_id, 2]) if env._huvud_id >= 0 else float(d.xpos[env._backen_id, 2])
            huvs.append(huv_z)
            powers.append(float(np.sum(np.abs(d.qfrc_actuator[6:] * d.qvel[6:]))))

            fz = np.minimum(d.site_xpos[foot_spets, 2], d.site_xpos[foot_hal, 2])
            fxy = 0.5 * (d.site_xpos[foot_spets, :2] + d.site_xpos[foot_hal, :2])
            fv_xy = np.linalg.norm(fxy - prev_foot_xy, axis=-1) / dt
            prev_foot_xy = fxy
            # Alt 4233 / rorelsemall.md: husets kontaktgräns = 0,3 % av höfthöjden (inte _contact_z!)
            kontakt_hus = 0.003 * float(env._hoft_m)
            cont = fz <= kontakt_hus
            foot_contacts_log.append(cont.astype(np.float32))
            if np.any(cont):
                glids.append(float(np.max(fv_xy * cont)))
            if env._ar_fyrbent:
                flygs.append(1.0 if ((not cont[0] and not cont[1]) or (not cont[2] and not cont[3])) else 0.0)
            else:
                flygs.append(1.0 if (not cont[0] and not cont[1]) else 0.0)

            if env._har_ref:
                freq = (abs(v_mal) / max(0.3, float(env._ref_v))) / max(0.3, float(env._ref_cykel_s))
            else:
                freq = env._gait_freq_base * float(np.clip(abs(v_mal) / max(0.5, 0.7 * float(env._config.v_max)), 0.75, 1.35))
            if v_mal > 0.15:
                phase = np.mod(phase + 2.0 * math.pi * dt * freq + math.pi, 2.0 * math.pi) - math.pi

            fallen = (
                d.xpos[env._backen_id, 2] < 0.60 * env._hoft_z_ref
                or mat[2, 2] < 0.65
                or huv_z < 0.35 * env._huvud_z_ref
                or np.isnan(d.qpos).any()
            )
            if fallen:
                break

        dx = float(d.xpos[env._backen_id, 0]) - x0
        sl = slice(min(25, len(vs) - 1), None)
        v_ny = float(np.mean(vs[sl]))
        p_ny_kw = float(np.mean(powers[sl])) / 1000.0
        cot_ny = (p_ny_kw * 1000.0) / (m_kg * 9.81 * max(0.2, abs(v_ny)))
        glid_ny = float(np.mean(glids[sl])) if glids[sl] else 99.0
        flyg_pct = 100.0 * float(np.mean(flygs[sl]))
        pitch_med = float(np.mean(pitchs[sl]))
        roll_max = float(max(rolls[sl]))
        yaw_max = float(max(yaws[sl]))
        huv_med = float(np.mean(huvs[sl]))
        huv_kvot = huv_med / max(0.02, env._huvud_z_ref)
        fc_arr = np.array(foot_contacts_log[min(25, len(foot_contacts_log) - 1):])
        stod_per_fot = [round(100.0 * float(np.mean(fc_arr[:, i])), 1) for i in range(fc_arr.shape[1])]
        sym_diff = abs(stod_per_fot[0] - stod_per_fot[1])

        # Skärpt gång- och hållningsgrind (Alt 3827 + 2026-12-07 mot hukande bakben & bakåtlutad bål)
        hallning = mat_hallning_fran_bana(env, q_50hz)
        grind_fel = []
        if steg < 260:
            grind_fel.append(f"FÖLL efter {steg*0.02:.2f} s ({steg}/260)")
        if v_ny < 0.70 * v_mal or dx <= 0.0:
            grind_fel.append(f"fel fart/riktning ({v_ny:+.2f} m/s, dx={dx:+.2f} m)")
        if not (0.85 <= huv_kvot <= 1.15):
            grind_fel.append(f"huvudhöjd {100*huv_kvot:.0f}% (utanför 85-115%)")
        if glid_ny > 0.45:
            grind_fel.append(f"fotglid {glid_ny:.2f} m/s (>0.45)")
        if flyg_pct > 0.0:
            grind_fel.append(f"studs/flygfas {flyg_pct:.1f}% (>0.0%)")
        if yaw_max > 15.0:
            grind_fel.append(f"vridning {yaw_max:.1f}° (>15°)")
        grind_fel.extend(utvardera_hallningsgrind(hallning, env._ar_fyrbent))
        if env._ar_fyrbent:
            if roll_max > 8.0:
                grind_fel.append(f"sidovaj {roll_max:.1f}° (>8°)")
            hasande = [f"f{i}={p:.0f}%" for i, p in enumerate(stod_per_fot) if not (45.0 <= p <= 92.0)]
            if hasande:
                grind_fel.append(f"benstöd utanför 45-92% ({', '.join(hasande)})")
        else:
            hasande = [f"f{i}={p:.0f}%" for i, p in enumerate(stod_per_fot) if not (40.0 <= p <= 88.0)]
            if hasande:
                grind_fel.append(f"benstöd utanför 40-88% ({', '.join(hasande)})")
        if sym_diff > 20.0:
            grind_fel.append(f"asymmetri {sym_diff:.0f}%")

        os.makedirs(EXPORT_DIR, exist_ok=True)
        exp_json = os.path.join(EXPORT_DIR, f"{slug}_{gid}_50hz_rigg.json")
        json.dump(mappa_qpos_till_108_leder(np.array(q_50hz), map_doc, fps=50.0), open(exp_json, "w"))
        q_ny_vid = [q_50hz[min(len(q_50hz) - 1, int(round(k * 50.0 / fps_vid)))] for k in range(n_rutor_vid)]

        # K1 Fix #7 + Alt 4233: ORIGINAL-sidan använder REN orig_pose_np och valfritt root_z_rel (bäckenhöjd)!
        root_z_rel_tab = rz["root_z_rel"].astype(np.float64) if "root_z_rel" in rz else None
        qpos0 = np.array(env._init_q, dtype=np.float64)
        qpos0[3:7] = [1.0, 0.0, 0.0, 0.0]
        dfas = 0.02 * (v_mal / max(0.3, ref_v)) / max(0.3, ref_cykel_s)
        p_orig_l, glid_orig_l, q_orig_50 = [], [], []
        prev_q, prev_dq = None, None
        d.qpos[:] = qpos0
        if root_z_rel_tab is not None:
            d.qpos[2] = qpos0[2] + float(interpolera_root_z_rel(0.0, root_z_rel_tab, v_mal, np))
        mujoco.mj_forward(m, d)
        prev_f = 0.5 * (d.site_xpos[foot_spets, :2] + d.site_xpos[foot_hal, :2])
        for s in range(n_steg_vid):
            fas_01 = (s * dfas) % 1.0
            q_ref_nu = interpolera_q_ref(fas_01, q_ref_tab, q_ref_mean, orig_pose_np, v_mal, ref_v, np)
            d.qpos[:] = qpos0
            d.qpos[0] = qpos0[0] + v_mal * (s * dt)
            if root_z_rel_tab is not None:
                d.qpos[2] = qpos0[2] + float(interpolera_root_z_rel(fas_01, root_z_rel_tab, v_mal, np))
            d.qpos[7:] = q_ref_nu
            dq = np.zeros_like(q_ref_nu) if prev_q is None else (q_ref_nu - prev_q) / dt
            ddq = np.zeros_like(dq) if prev_dq is None else (dq - prev_dq) / dt
            prev_q, prev_dq = q_ref_nu.copy(), dq.copy()
            d.qvel[:] = 0.0; d.qvel[0] = v_mal; d.qvel[6:] = dq
            d.qacc[:] = 0.0; d.qacc[6:] = ddq
            mujoco.mj_forward(m, d)
            mujoco.mj_inverse(m, d)
            p_orig_l.append(float(np.sum(np.abs(d.qfrc_inverse[6:] * d.qvel[6:]))))
            fxy = 0.5 * (d.site_xpos[foot_spets, :2] + d.site_xpos[foot_hal, :2])
            fz = np.minimum(d.site_xpos[foot_spets, 2], d.site_xpos[foot_hal, 2])
            # Alt 4233 / rorelsemall.md: husets kontaktgräns = 0,3 % av höfthöjden (inte _contact_z + 0,08 m!)
            kontakt_hus = 0.003 * float(env._hoft_m)
            cont = fz <= kontakt_hus
            fv = np.linalg.norm(fxy - prev_f, axis=-1) / dt
            prev_f = fxy
            if s >= 15 and np.any(cont):
                glid_orig_l.append(float(np.max(fv * cont)))
            q_orig_50.append(d.qpos.copy())
        q_orig_vid = [q_orig_50[min(len(q_orig_50) - 1, int(round(k * 50.0 / fps_vid)))] for k in range(n_rutor_vid)]

        p_orig_kw = float(np.mean(p_orig_l[15:])) / 1000.0
        cot_orig = (p_orig_kw * 1000.0) / (m_kg * 9.81 * max(0.2, v_mal))
        glid_orig = float(np.mean(glid_orig_l)) if glid_orig_l else 99.0

        qpos_orig_all.extend(q_orig_vid)
        qpos_ny_all.extend(q_ny_vid)
        meta_list.append({
            "id": gid, "namn": f"{namn_map.get(gid, gid)} ({v_mal:.1f} m/s)", "v_mal": v_mal, "rutor": len(q_ny_vid),
            "steg": steg, "tid_s": round(steg * 0.02, 2), "dx": round(dx, 2),
            "flygfas_pct": round(flyg_pct, 1), "stod_per_fot": stod_per_fot,
            "pitch_med": round(pitch_med, 1), "roll_max": round(roll_max, 1), "yaw_max": round(yaw_max, 1),
            "huv_med": round(huv_med, 2), "huv_kvot": round(huv_kvot, 2),
            "hallning": hallning,
            "grind_fel": grind_fel, "grind_ok": len(grind_fel) == 0,
            "orig": {"v": round(v_mal, 2), "p_kw": round(p_orig_kw, 1), "cot": round(cot_orig, 2), "glid": round(glid_orig, 2)},
            "ny": {"v": round(v_ny, 2), "p_kw": round(p_ny_kw, 1), "cot": round(cot_ny, 2), "glid": round(glid_ny, 2)},
        })
        g_str = "GRIND_OK" if not grind_fel else "GRIND_FEL: " + "; ".join(grind_fel)
        print(
            f"  {gid:8s} ({v_mal:.1f} m/s) | steg={steg:3d}/260 | dx={dx:+5.2f}m v={v_ny:+.2f} ({100*v_ny/v_mal:4.0f}%) "
            f"| pitch={pitch_med:+5.1f}° roll={roll_max:4.1f}° yaw={yaw_max:4.1f}° huv={huv_med:.2f}m ({100*huv_kvot:.0f}%) "
            f"flyg={flyg_pct:4.1f}% stöd={stod_per_fot} | NY P={p_ny_kw:5.1f}kW CoT={cot_ny:.2f} glid={glid_ny:.2f} | {g_str}",
            flush=True,
        )

    import evaluera_och_publicera_alt3680 as ev3680
    sub_tmp = os.path.join(ut_dir, "render_30fps")
    os.makedirs(sub_tmp, exist_ok=True)
    orig_j = os.path.join(sub_tmp, "orig.json")
    ny_j = os.path.join(sub_tmp, "ny.json")
    meta_j = os.path.join(sub_tmp, "meta.json")
    json.dump(mappa_qpos_till_108_leder(np.array(qpos_orig_all), map_doc, fps=float(fps_vid)), open(orig_j, "w"))
    json.dump(mappa_qpos_till_108_leder(np.array(qpos_ny_all), map_doc, fps=float(fps_vid)), open(ny_j, "w"))
    json.dump(meta_list, open(meta_j, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    n_tot = len(qpos_ny_all)
    for tag, jpath in [("orig_rutor", orig_j), ("ny_rutor", ny_j)]:
        od = os.path.join(sub_tmp, tag)
        shutil.rmtree(od, ignore_errors=True)
        subprocess.run(
            ["blender", "--background", "--python", ev3680.BLENDER_WORKER, "--", jpath, od, fbx_path, str(n_tot)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    import galleri_sparr as _gs
    sparr_ok, sparr_fel = _gs.kontrollera_publicering(meta_list)
    alla_grona = all(bool(m.get("godkand", False)) for m in meta_list) and sparr_ok
    mal_video_dir = GALLERI_DIR if alla_grona else os.path.join(ut_dir, "underkand_debug")
    os.makedirs(mal_video_dir, exist_ok=True)
    montera = f"""
import glob, json, os, subprocess
from PIL import Image, ImageDraw, ImageFont

sub_tmp = {sub_tmp!r}
galleri_dir = {mal_video_dir!r}
alla_grona = {alla_grona!r}
slug = {slug!r}
visningsnamn = {visningsnamn!r}
meta = json.load(open(os.path.join(sub_tmp, "meta.json"), encoding="utf-8"))
f_o = sorted(glob.glob(os.path.join(sub_tmp, "orig_rutor", "ruta_*.png")))
f_n = sorted(glob.glob(os.path.join(sub_tmp, "ny_rutor", "ruta_*.png")))
try:
    fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
    fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
except Exception:
    fb = fs = ImageFont.load_default()

sbs_dir = os.path.join(sub_tmp, "sbs")
os.makedirs(sbs_dir, exist_ok=True)
idx_cur = 0
seg_ranges = []
for m in meta:
    r_cnt = m["rutor"]
    seg_ranges.append((m, idx_cur, idx_cur + r_cnt))
    for k in range(r_cnt):
        i = idx_cur + k
        if i >= len(f_o) or i >= len(f_n): break
        c = Image.new("RGB", (1280, 420), (18, 22, 28))
        c.paste(Image.open(f_o[i]).resize((640, 360)), (0, 60))
        c.paste(Image.open(f_n[i]).resize((640, 360)), (640, 60))
        d = ImageDraw.Draw(c)
        d.line([(640, 0), (640, 420)], fill=(220, 220, 220), width=2)
        d.rectangle([0, 0, 1280, 28], fill=(28, 36, 48))
        d.text((14, 4), f"{{visningsnamn}} (Alt 3902 30 fps, full 5.20s)  |  {{m['namn']}}", fill=(255, 255, 255), font=fb)
        o, n = m["orig"], m["ny"]
        d.text((10, 34), f"ORIGINAL  |  {{o['v']:.2f}} m/s  |  Effekt: {{o['p_kw']:.1f}} kW  |  Glid: {{o['glid']:.2f}} m/s", fill=(255, 215, 130), font=fs)
        if m["steg"] < 260:
            d.text((650, 34), f"Alt 3902  |  FÖLL efter {{m['tid_s']:.2f}} s ({{m['steg']}}/260)", fill=(255, 110, 110), font=fs)
        elif not m["grind_ok"]:
            d.text((650, 34), f"Alt 3902  |  EJ GODKÄND: {{', '.join(m['grind_fel'])}}", fill=(255, 180, 90), font=fs)
        else:
            d.text((650, 34), f"Alt 3902  |  {{n['v']:+.2f}} m/s | dx {{m['dx']:+.1f}}m | {{n['p_kw']:.1f}} kW | CoT {{n['cot']:.2f}} | Glid {{n['glid']:.2f}} | Flyg {{m['flygfas_pct']:.1f}}% | Huv {{100*m['huv_kvot']:.0f}}%", fill=(140, 255, 170), font=fs)
        c.save(os.path.join(sbs_dir, f"sbs_{{i+1:04d}}.png"))
    idx_cur += r_cnt

all_mp4 = os.path.join(galleri_dir, f"{{slug}}_alt3902_30fps.mp4")
subprocess.run([
    "ffmpeg", "-y", "-framerate", "30", "-i", os.path.join(sbs_dir, "sbs_%04d.png"),
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "21", all_mp4,
], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# Alt 3902: 6 rutor jämnt fördelade över hela 5,20 s (156 rutor) i naturlig gång!
m_g, i0, i1 = seg_ranges[min(1, len(seg_ranges)-1)]
r_idxs = [i0 + int(k * (i1 - i0 - 1) / 5) for k in range(6)]
k_img = Image.new("RGB", (1280, 420 * 6))
for row, ri in enumerate(r_idxs):
    k_img.paste(Image.open(os.path.join(sbs_dir, f"sbs_{{ri+1:04d}}.png")), (0, row * 420))
k_path = os.path.join(sub_tmp, f"kontakt_{{slug}}_alt3902.png")
k_img.save(k_path)
print("PILOT_ALT3902_VIDEO_OK:", all_mp4, "KONTAKT:", k_path)
"""
    subprocess.run(["python3", "-c", montera], check=True)
    video_path = os.path.join(mal_video_dir, f"{slug}_alt3902_30fps.mp4")
    if not alla_grona:
        print(f"STOPP_GALLERISPARR (Regel 7): {art} är EJ GODKÄND — blockerad från {GALLERI_DIR} (endast debug i {video_path})", flush=True)
    return {"art": art, "godkand": alla_grona, "publicerad_i_galleri": alla_grona, "meta": meta_list,
            "kontakt": os.path.join(sub_tmp, f"kontakt_{slug}_alt3902.png"), "video": video_path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", required=True, choices=["Tyrannosaurus", "Triceratops_horridus", "Edmontosaurus", "Ankylosaurus_magniventris", "Thescelosaurus_neglectus", "Acheroraptor_temertyorum"])
    ap.add_argument("--ut", required=True)
    ap.add_argument("--timesteps", type=int, default=10_000_000)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--bara-k1-nollprov", action="store_true")
    ap.add_argument("--bara-hallningsprov", default="", help="Kör bara CPU-rött-till-grönt hållningsprov på en sparad params.pkl mot ORIGINAL (0 % GPU)")
    ap.add_argument("--ref-ga", default="", help="Godkänd gångförlaga (*.npz) som passerar forlage_koll.py (krävs för träning enligt Alt 4233)")
    args = ap.parse_args()

    if not args.bara_hallningsprov:
        g15_ok, g15_fel = kontrollera_grind_g15_riggkoll(args.art)
        if not g15_ok:
            print(f"STOPP (Grind G15 riggkoll): {args.art} är RÖD i {RIGGKOLL_JSON} — ingen ny träning tillåten!", flush=True)
            for rad in g15_fel:
                print(f"  - {rad}", flush=True)
            sys.exit(3)

    os.makedirs(args.ut, exist_ok=True)
    mod_dir = os.path.join(args.ut, "modeller")
    os.makedirs(mod_dir, exist_ok=True)
    if args.bara_hallningsprov and os.path.isfile(os.path.join(mod_dir, f"{args.art}_mappning.json")):
        map_doc = json.load(open(os.path.join(mod_dir, f"{args.art}_mappning.json"), encoding="utf-8"))
    else:
        map_doc = bygg_art_mjcf(args.art, ROT_UE, mod_dir, balanserad_pd=True)

    # K2 / Alt 3815: Ren DeepMind mujoco_playground + Brax PPO (anvand_ref=False på BÅDA arterna!)
    if args.art == "Tyrannosaurus":
        ar_fyrbent = False
        visningsnamn, slug = "Tyrannosaurus rex", "trex"
        v_min, v_max = 0.8, 1.9
        farter = [("langsam", 1.0), ("gang", 1.6)]
        ref_ga = "/home/hakan/varelser-arb/alt3636-trex/Tyrannosaurus_ref_ga.npz"
        fbx = f"{ROT_UE}/Tyrannosaurus/Tyrannosaurus.fbx"
        anvand_ref = False  # Alt 3815: stäng av gamla referenskurvan som tvångsaccelererade T-Rex!
    elif args.art == "Triceratops_horridus":
        ar_fyrbent = True
        visningsnamn, slug = "Triceratops horridus", "triceratops"
        v_min, v_max = 0.6, 1.4
        farter = [("langsam", 0.7), ("gang", 1.1)]
        ref_ga = "/home/hakan/varelser-arb/alt3680-refs/Triceratops_horridus_ref_ga_diag_clean.npz"
        fbx = f"{ROT_UE}/Triceratops_horridus/Triceratops_horridus.fbx"
        anvand_ref = False  # K1 Fix #2: ingen bakåtdrivande referens på Triceratops!
    elif args.art == "Edmontosaurus":
        ar_fyrbent = True
        visningsnamn, slug = "Edmontosaurus annectens", "edmontosaurus"
        v_min, v_max = 0.7, 1.6
        farter = [("langsam", 0.8), ("gang", 1.3)]
        ref_ga = "/home/hakan/varelser-arb/alt3680-refs/Edmontosaurus_ref_ga_diag_clean.npz"
        fbx = f"{ROT_UE}/Edmontosaurus/Edmontosaurus.fbx"
        anvand_ref = False
    elif args.art == "Ankylosaurus_magniventris":
        ar_fyrbent = True
        visningsnamn, slug = "Ankylosaurus magniventris", "ankylosaurus"
        v_min, v_max = 0.5, 1.3
        farter = [("langsam", 0.6), ("gang", 1.0)]
        ref_ga = "/home/hakan/varelser-arb/alt3680-refs/Ankylosaurus_magniventris_ref_ga_diag_clean.npz"
        fbx = f"{ROT_UE}/Ankylosaurus_magniventris/Ankylosaurus_magniventris.fbx"
        anvand_ref = False
    elif args.art == "Thescelosaurus_neglectus":
        ar_fyrbent = False
        visningsnamn, slug = "Thescelosaurus neglectus", "thescelosaurus"
        v_min, v_max = 0.6, 1.8
        farter = [("langsam", 0.7), ("gang", 1.2)]
        ref_ga = ""
        fbx = f"{ROT_UE}/Thescelosaurus_neglectus/Thescelosaurus_neglectus.fbx"
        anvand_ref = False
    else:
        ar_fyrbent = False
        visningsnamn, slug = "Acheroraptor temertyorum", "acheroraptor"
        v_min, v_max = 0.8, 2.5
        farter = [("langsam", 1.0), ("gang", 2.0)]
        ref_ga = ""
        fbx = f"{ROT_UE}/Acheroraptor_temertyorum/Acheroraptor_temertyorum.fbx"
        anvand_ref = False

    if args.ref_ga:
        ref_ga = args.ref_ga
        anvand_ref = True

    sim_dt = float(map_doc["dt_sim_s"])
    cfg = _make_config(sim_dt=sim_dt, ctrl_dt=0.02, v_min=v_min, v_max=v_max, ar_fyrbent=ar_fyrbent)
    env = DinoPlaygroundEnv(map_doc, cfg, ref_ga_path=ref_ga, anvand_ref_residual=anvand_ref)

    if args.bara_hallningsprov:
        from brax.training.acme import running_statistics
        params = pickle.load(open(args.bara_hallningsprov, "rb"))
        st0 = env.reset(jax.random.PRNGKey(0))
        obs_size = int(env._get_obs(st0.data, st0.info).shape[0])
        ppo_net = ppo_networks.make_ppo_networks(
            obs_size, env.action_size,
            preprocess_observations_fn=running_statistics.normalize,
            policy_hidden_layer_sizes=(256, 256, 128),
            value_hidden_layer_sizes=(256, 256, 128),
        )
        inf_fn = jax.jit(ppo_networks.make_inference_fn(ppo_net)(params, deterministic=True))
        m = env.mj_model
        d = mujoco.MjData(m)
        rz = np.load(ref_ga, allow_pickle=False)
        q_ref_tab = rz["q_ref"].astype(np.float64)
        q_ref_mean = np.mean(q_ref_tab, axis=0)
        ref_v = float(rz["v_ref"])
        ref_cykel_s = float(rz["cykel_s"])
        orig_pose_np = np.array(env._orig_pose)
        default_pose_np = np.array(env._default_pose)
        act_scale_np = np.array(env._act_scale)
        lowers_np = np.array(env._lowers)
        uppers_np = np.array(env._uppers)
        base_phase_np = np.array(env._base_phase)
        dt = float(env.dt)
        substeps = int(env.n_substeps)
        rng_key = jax.random.PRNGKey(0)
        print(f"=== RÖTT-TILL-GRÖNT HÅLLNINGSPROV (CPU): {visningsnamn} ===", flush=True)
        for gid, v_mal in farter:
            qpos0 = np.array(env._init_q, dtype=np.float64)
            qpos0[3:7] = [1.0, 0.0, 0.0, 0.0]
            dfas = 0.02 * (v_mal / max(0.3, ref_v)) / max(0.3, ref_cykel_s)
            q_orig = []
            for s in range(260):
                fas_01 = (s * dfas) % 1.0
                q_ref_nu = interpolera_q_ref(fas_01, q_ref_tab, q_ref_mean, orig_pose_np, v_mal, ref_v, np)
                q = qpos0.copy()
                q[0] = qpos0[0] + v_mal * (s * dt)
                q[7:] = q_ref_nu
                q_orig.append(q)
            h_orig = mat_hallning_fran_bana(env, q_orig)
            f_orig = utvardera_hallningsgrind(h_orig, env._ar_fyrbent)
            print(
                f"  ORIGINAL {gid:7s} ({v_mal:.1f} m/s): {'GRÖN (GODKÄND)' if not f_orig else 'RÖD (UNDERKÄND)'} "
                f"| pitch={h_orig['pitch_med']:+.2f}° backen_z={100*h_orig['backen_z_kvot']:.1f}% "
                f"bakfot_dx={100*h_orig['bakfot_dx_kvot']:+.1f}% ({h_orig['bakfot_dx_m']:+.3f}m) "
                f"bak_lar={h_orig['bak_lar_pitch_med']:+.1f}°"
                + ("" if not f_orig else " | FEL: " + "; ".join(f_orig)),
                flush=True,
            )

            mujoco.mj_resetData(m, d)
            d.qpos[:] = np.array(env._init_q)
            d.qvel[:] = 0.0
            d.ctrl[:] = default_pose_np
            mujoco.mj_forward(m, d)
            last_act = np.zeros(m.nu, dtype=np.float32)
            phase = base_phase_np.copy()
            q_ny = []
            for s in range(260):
                mat = d.xmat[env._backen_id].reshape(3, 3)
                grav = mat[2, :]
                linvel = mat.T @ d.qvel[:3]
                angvel = d.qvel[3:6]
                yaw_err = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
                q_rel = d.qpos[7:] - default_pose_np
                qd = d.qvel[6:] * 0.2
                phase_obs = np.concatenate([np.sin(phase), np.cos(phase)])
                cmd_obs = np.array([v_mal / max(0.5, float(env._config.v_max)), yaw_err, 0.0], dtype=np.float32)
                obs = np.clip(
                    np.concatenate([grav, linvel * 0.5, angvel * 0.25, q_rel, qd, last_act, phase_obs, cmd_obs]).astype(np.float32),
                    -10.0, 10.0,
                )
                act, _ = inf_fn(jp.array(obs), rng_key)
                act_np = np.clip(np.array(act, dtype=np.float32), -1.0, 1.0)
                act_filt = 0.5 * act_np + 0.5 * last_act
                last_act = act_filt
                d.ctrl[:] = np.clip(default_pose_np + act_filt * act_scale_np, lowers_np, uppers_np)
                for _ in range(substeps):
                    mujoco.mj_step(m, d)
                q_ny.append(d.qpos.copy())
                if env._har_ref:
                    freq = (abs(v_mal) / max(0.3, float(env._ref_v))) / max(0.3, float(env._ref_cykel_s))
                else:
                    freq = env._gait_freq_base * float(np.clip(abs(v_mal) / max(0.5, 0.7 * float(env._config.v_max)), 0.75, 1.35))
                if v_mal > 0.15:
                    phase = np.fmod(phase + 2.0 * math.pi * dt * freq + math.pi, 2.0 * math.pi) - math.pi
            h_ny = mat_hallning_fran_bana(env, q_ny)
            f_ny = utvardera_hallningsgrind(h_ny, env._ar_fyrbent)
            print(
                f"  POLICY   {gid:7s} ({v_mal:.1f} m/s): {'GRÖN (GODKÄND)' if not f_ny else 'RÖD (UNDERKÄND)'} "
                f"| pitch={h_ny['pitch_med']:+.2f}° backen_z={100*h_ny['backen_z_kvot']:.1f}% "
                f"bakfot_dx={100*h_ny['bakfot_dx_kvot']:+.1f}% ({h_ny['bakfot_dx_m']:+.3f}m) "
                f"bak_lar={h_ny['bak_lar_pitch_med']:+.1f}°"
                + ("" if not f_ny else " | FEL: " + "; ".join(f_ny)),
                flush=True,
            )
        return

    # Alt 4233 hård förlagespärr FÖRE träning (snabbt stopp innan K1/GPU):
    if not args.bara_k1_nollprov:
        if not anvand_ref:
            print(
                f"STOPP_FORLAGESPARR (Alt 4233): {visningsnamn} har anvand_ref=False (drar mot stillastående ställning) — "
                f"träning VÄGRAS! Skicka in en förlagekoll-godkänd gångförlaga med --ref-ga.",
                flush=True,
            )
            sys.exit(2)
        import forlage_koll as _fk
        import hashlib as _hashlib
        mapp_json_path = os.path.join(mod_dir, f"{args.art}_mappning.json")
        ref_sha256 = _hashlib.sha256(open(ref_ga, "rb").read()).hexdigest() if os.path.isfile(ref_ga) else "SAKNAS"
        print(
            f"REF_FORLAGA_START: art={args.art} | anvand_ref={anvand_ref} | "
            f"fil={os.path.basename(ref_ga)} | sokvag={ref_ga} | sha256={ref_sha256}",
            flush=True,
        )
        try:
            f_res = _fk.krava_gron_forlaga(args.art, mapp_json_path, map_doc["xml"], ref_ga)
            print(
                f"FORLAGE_KOLL_GRON: {args.art} v={f_res['v_ref_m_s']} p90_max={f_res['fotglid_p90_max_m_s']} "
                f"min_z={100*f_res['min_fot_z_m']:+.2f}cm min_stod={100*f_res['min_stod_andel']:.1f}%",
                flush=True,
            )
        except PermissionError as e:
            print(str(e), flush=True)
            sys.exit(2)

    # K1 Obligatorisk CPU-nollgrind FÖRE varje GPU-start!
    ok_k1 = k1_cpu_nollprov(env, visningsnamn, v_test=farter[-1][1])
    if not ok_k1:
        print(f"STOPP: K1 CPU-NOLLPROV RÖD för {visningsnamn} — startar INTE GPU!", flush=True)
        sys.exit(2)
    if args.bara_k1_nollprov:
        print(f"K1_NOLLPROV_GRON: {visningsnamn}")
        return

    eval_env = DinoPlaygroundEnv(map_doc, cfg, ref_ga_path=ref_ga, anvand_ref_residual=anvand_ref)
    t0 = time.time()
    print(f"=== Alt 3768 K2 (DeepMind mujoco_playground + Brax PPO, full_reset=True): {visningsnamn} (envs={args.num_envs}, steps={args.timesteps:,}, v=[{v_min},{v_max}], huv_ref={env._huvud_z_ref:.2f}m) ===", flush=True)

    def progress(num_steps, metrics):
        el = time.time() - t0
        rew = float(metrics.get("eval/episode_reward", 0.0))
        print(f"  [{slug}] step={num_steps:>10,d} ({el:5.0f}s) eval_reward={rew:+8.2f}", flush=True)

    make_networks = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )
    # K1 Fix #6: full_reset=True så step/fas/last_act/air_time alltid nollställs vid fall!
    wrap_fn = functools.partial(pg_wrapper.wrap_for_brax_training, full_reset=True)

    make_inference_fn, params, _ = brax_ppo.train(
        environment=env,
        eval_env=eval_env,
        wrap_env_fn=wrap_fn,
        num_timesteps=args.timesteps,
        num_evals=8,
        reward_scaling=1.0,
        episode_length=500,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=20,
        num_minibatches=32,
        num_updates_per_batch=4,
        discounting=0.97,
        learning_rate=3e-4,
        entropy_cost=0.005,
        num_envs=args.num_envs,
        batch_size=256,
        network_factory=make_networks,
        progress_fn=progress,
        seed=42,
    )
    print(f"  [{slug}] BRAX PPO KLAR på {time.time()-t0:.1f} s!", flush=True)

    with open(os.path.join(args.ut, f"{slug}_brax_params.pkl"), "wb") as f:
        pickle.dump(params, f)

    inf_fn = jax.jit(make_inference_fn(params, deterministic=True))
    res = _eval_cpu_och_rendera(args.art, visningsnamn, slug, map_doc, env, inf_fn, farter, ref_ga, fbx, args.ut)
    json.dump(res, open(os.path.join(args.ut, f"{slug}_pilot_k2_res.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"ALT3768_K2_KLAR: {slug} -> {res['video']} | {res['kontakt']}", flush=True)


if __name__ == "__main__":
    main()
