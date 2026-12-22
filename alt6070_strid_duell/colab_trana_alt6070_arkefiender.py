#!/usr/bin/env python3
"""Alt 6070 Del 2 (Rorelser): Fysiska motattacker och försvar för Hell Creeks stora
fyrbenta ärkefiender mot en solid kolliderande 9 146 kg Tyrannosaurus rex-kropp
(mocap med låst huvudradie 0,4047 m, 0 extra DOF, exakt 155-dim spegelsymmetri,
förlustfri 155->155 varmstart från Alt 6060 Del 1).

Roller:
  - Ankylosaurus_magniventris (7 000 kg): klubba_forsvar  (aktiv svansklubbsving + stabilt stöd)
  - Torosaurus_latus          (8 000 kg): horn_forsvar    (sänkt frontal hornstöt + mothåll)
  - Edmontosaurus            (10 562 kg): flykt_svansslag (aktivt svansslag + snabb undanmanöver)
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import pickle
import shutil
import sys
import time
from typing import Any, Dict, Optional

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as brax_ppo
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env
from mujoco_playground._src import wrapper as pg_wrapper

DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROT = os.path.dirname(DIR)
KOD_6042 = os.path.join(REPO_ROT, "alt6042_trex_last", "kod")
PKG_6060 = os.path.join(REPO_ROT, "alt6060_16arter_last")
for p in (DIR, KOD_6042):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import alt4759_art_miljo as am
import colab_trana_alt4890_trex_p0_omg2 as sym_p0
from miljo_gemensam import berakna_fas_frekvensskala, berakna_p0a_styrning, interpolera_q_ref

ARKEFIENDE_ROLLER = {
    "Ankylosaurus_magniventris": "klubba_forsvar",
    "Torosaurus_latus": "horn_forsvar",
    "Edmontosaurus": "flykt_svansslag",
}


class Alt6070ArkefiendeEnv(am.Alt4759ArtEnv):
    """Fyrbent ärkefiende (låst nu=45, obs=155) mot solid anstormande 9-tons T. rex."""

    def __init__(
        self,
        map_doc: dict,
        config: config_dict.ConfigDict,
        ref_ga_path: Optional[str] = None,
        anvand_ref_residual: bool = True,
    ):
        super().__init__(map_doc, config, ref_ga_path=ref_ga_path, anvand_ref_residual=anvand_ref_residual)
        self._har_rovdjur = bool(self._mj_model.nmocap > 0)
        self._rovdjur_andel = float(getattr(config, "rovdjur_andel", 0.85))
        self._roll_typ = str(getattr(config, "arkefiende_roll", "klubba_forsvar"))
        self._stott_min = float(getattr(config, "rovdjur_stott_min", 0.85))
        self._stott_max = float(getattr(config, "rovdjur_stott_max", 1.75))
        act_namn = [
            mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
            for i in range(self._mj_model.nu)
        ]
        self._svans_yaw_idx = jp.array(
            [i for i, n in enumerate(act_namn) if n.startswith("act_svans_") and n.endswith("_yaw")],
            dtype=jp.int32,
        )
        self._huvud_pitch_idx = jp.array(
            [i for i, n in enumerate(act_namn) if n in ("act_hals_bas_pitch", "act_hals_topp_pitch", "act_huvud_pitch")],
            dtype=jp.int32,
        )
        self._svans_yaw_idx_np = np.asarray(self._svans_yaw_idx, dtype=np.int32)
        self._huvud_pitch_idx_np = np.asarray(self._huvud_pitch_idx, dtype=np.int32)

        # Ge aktiv svans/huvud-rörelsefrihet i försvarsrollen (exakt V/H-symmetriskt!)
        scales = np.asarray(self._act_scale, dtype=np.float32).copy()
        for i, n in enumerate(act_namn):
            if self._roll_typ in ("klubba_forsvar", "flykt_svansslag") and n.startswith("act_svans_") and n.endswith("_yaw"):
                scales[i] = max(scales[i], 0.42 if self._roll_typ == "klubba_forsvar" else 0.35)
            elif self._roll_typ == "horn_forsvar" and n in ("act_hals_bas_pitch", "act_hals_topp_pitch", "act_huvud_pitch", "act_hals_topp_yaw", "act_huvud_yaw"):
                scales[i] = max(scales[i], 0.30)
        self._act_scale = jp.array(scales, dtype=jp.float32)

    @staticmethod
    def _rovdjur_mocap(rov_pos: jax.Array, p_pel: jax.Array, aktiv_f: jax.Array):
        dxy = p_pel[:2] - rov_pos[:2]
        nxy = jp.sqrt(dxy[0] * dxy[0] + dxy[1] * dxy[1] + 1e-6)
        u = dxy / nxy
        yaw_r = jp.arctan2(-u[1], -u[0])
        quat_a = jp.array([jp.cos(0.5 * yaw_r), 0.0, 0.0, jp.sin(0.5 * yaw_r)], dtype=jp.float32)
        pos_p = jp.array([500.0, 0.0, 5.0], dtype=jp.float32)
        quat_p = jp.array([1.0, 0.0, 0.0, 0.0], dtype=jp.float32)
        ak = aktiv_f > 0.5
        return jp.where(ak, rov_pos, pos_p), jp.where(ak, quat_a, quat_p)

    def _spawn_rovdjur(self, rng: jax.Array, p_pel: jax.Array, yaw: jax.Array) -> jax.Array:
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        dist0 = jax.random.uniform(k1, (), minval=3.2, maxval=5.4)
        if self._roll_typ == "horn_forsvar":
            ang_rel = jax.random.uniform(k2, (), minval=-0.65, maxval=0.65)
        elif self._roll_typ == "klubba_forsvar":
            # Både bakifrån och från flankerna (exakt V/H-symmetrisk)
            side = jp.where(jax.random.uniform(k2, ()) < 0.5, jp.float32(1.0), jp.float32(-1.0))
            ang_rel = side * jax.random.uniform(k3, (), minval=1.25, maxval=2.95)
        else:
            ang_rel = jax.random.uniform(k2, (), minval=-jp.pi, maxval=jp.pi)
        ang_w = yaw + ang_rel
        z_rov = jax.random.uniform(k4, (), minval=max(0.85, 0.72 * self._hoft_m), maxval=max(1.30, 1.15 * self._hoft_m))
        return jp.array([p_pel[0] + dist0 * jp.cos(ang_w), p_pel[1] + dist0 * jp.sin(ang_w), z_rov], dtype=jp.float32)

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k_act, k_sp = jax.random.split(rng, 3)
        state = super().reset(rng)
        data0 = state.data
        p_pel = data0.xpos[self._backen_id]
        mat = data0.xmat[self._backen_id].reshape(3, 3)
        yaw0 = jp.arctan2(mat[1, 0], mat[0, 0])
        rov_aktiv = (
            (jax.random.uniform(k_act, ()) < self._rovdjur_andel).astype(jp.float32)
            if self._har_rovdjur else jp.float32(0.0)
        )
        rov_pos0 = self._spawn_rovdjur(k_sp, p_pel, yaw0)
        if self._har_rovdjur:
            mp0, mq0 = self._rovdjur_mocap(rov_pos0, p_pel, rov_aktiv)
            data0 = data0.replace(mocap_pos=mp0[None, :], mocap_quat=mq0[None, :])
            data0 = mjx.forward(self._mjx_model, data0)
        info = dict(state.info)
        info.update({"rov_aktiv": rov_aktiv, "rov_pos": rov_pos0, "rov_krock": jp.float32(0.0)})
        return state.replace(data=data0, obs=self._get_obs(data0, info), info=info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        rng, k_sx, k_sy, k_sp = jax.random.split(state.info["rng"], 4)
        rov_aktiv = state.info.get("rov_aktiv", jp.float32(0.0))
        rov_pos = state.info.get("rov_pos", jp.array([500.0, 0.0, 5.0], dtype=jp.float32))
        rov_krock = state.info.get("rov_krock", jp.float32(0.0))
        p_pel0 = state.data.xpos[self._backen_id]
        mat0 = state.data.xmat[self._backen_id].reshape(3, 3)
        yaw0 = jp.arctan2(mat0[1, 0], mat0[0, 0])

        dxy = p_pel0[:2] - rov_pos[:2]
        dist = jp.sqrt(dxy[0] * dxy[0] + dxy[1] * dxy[1] + 1e-6)
        u = dxy / dist
        stop_dist = jp.float32(max(1.85, 1.15 * self._hoft_m + 0.65))
        brake = jp.clip((dist - stop_dist) / 0.45, 0.0, 1.0)
        v_anfall = jp.where(rov_aktiv > 0.5, 1.50 * brake, jp.float32(0.0))
        rov_pos_ny = rov_pos + jp.array([u[0] * v_anfall, u[1] * v_anfall, 0.0], dtype=jp.float32) * self.dt

        krock_nu = (rov_aktiv > 0.5) & (dist <= stop_dist + 0.30) & (rov_krock < 0.5)
        rov_krock_ny = jp.where(krock_nu, jp.float32(1.0), rov_krock)
        stott_mag = jax.random.uniform(k_sx, (), minval=self._stott_min, maxval=self._stott_max)
        lat_mag = jax.random.uniform(k_sy, (), minval=-0.70, maxval=0.70)
        u_perp = jp.array([-u[1], u[0]], dtype=jp.float32)
        dv_krock = jp.where(krock_nu, stott_mag * u + lat_mag * u_perp, jp.zeros((2,), dtype=jp.float32))

        step_i = state.info["step"] + 1
        ny_anfall = (rov_aktiv > 0.5) & ((step_i % 220) == 0)
        rov_pos_final = jp.where(ny_anfall, self._spawn_rovdjur(k_sp, p_pel0, yaw0), rov_pos_ny)
        rov_krock_final = jp.where(ny_anfall, jp.float32(0.0), rov_krock_ny)

        data_in = state.data
        if self._har_rovdjur:
            mp, mq = self._rovdjur_mocap(rov_pos_final, p_pel0, rov_aktiv)
            data_in = data_in.replace(mocap_pos=mp[None, :], mocap_quat=mq[None, :])
        data_in = data_in.replace(qvel=data_in.qvel.at[0:2].add(dv_krock))

        st_ut = super().step(state.replace(data=data_in, info={**state.info, "rng": rng}), action)

        # Artspecifik, exakt V/H-spegelsymmetrisk försvars- och motattackbelöning
        nara = (rov_aktiv > 0.5) & (dist <= stop_dist + 0.95)
        mat_n = st_ut.data.xmat[self._backen_id].reshape(3, 3)
        r_extra = jp.float32(0.0)
        if self._roll_typ == "klubba_forsvar" and self._svans_yaw_idx.size > 0:
            sv_vel = jp.mean(jp.abs(st_ut.data.qvel[6 + self._svans_yaw_idx]))
            r_extra = jp.where(nara, 4.0 * jp.clip(sv_vel / 1.4, 0.0, 1.0) + 1.5 * jp.clip(mat_n[2, 2], 0.0, 1.0), jp.float32(0.0))
        elif self._roll_typ == "horn_forsvar" and self._huvud_pitch_idx.size > 0:
            # Sänkt hornhållning (positiv pitch = sänkt nos) + aktiv stöt + stadig upprätt balans
            hp_q = jp.mean(st_ut.data.qpos[7 + self._huvud_pitch_idx] - self._orig_pose_jp[self._huvud_pitch_idx])
            hp_v = jp.mean(jp.abs(st_ut.data.qvel[6 + self._huvud_pitch_idx]))
            r_horn = jp.clip(hp_q / 0.18, 0.0, 1.0) + 0.5 * jp.clip(hp_v / 0.8, 0.0, 1.0)
            r_extra = jp.where(nara, 3.0 * r_horn + 2.0 * jp.clip(mat_n[2, 2], 0.0, 1.0), jp.float32(0.0))
        else:
            # Edmontosaurus: aktivt svansslag + upprätt flyktbalans under rovdjursstöt
            sv_vel = jp.mean(jp.abs(st_ut.data.qvel[6 + self._svans_yaw_idx])) if self._svans_yaw_idx.size > 0 else jp.float32(0.0)
            r_extra = jp.where(nara, 3.0 * jp.clip(sv_vel / 1.2, 0.0, 1.0) + 2.0 * jp.clip(mat_n[2, 2], 0.0, 1.0), jp.float32(0.0))

        rew_raw = st_ut.reward + r_extra * self.dt
        rew_ny = jp.where(jp.isfinite(rew_raw), jp.clip(rew_raw, -5.0, 5.0), jp.float32(-5.0))
        info_ut = dict(st_ut.info)
        info_ut.update({"rov_aktiv": rov_aktiv, "rov_pos": rov_pos_final, "rov_krock": rov_krock_final})
        return st_ut.replace(reward=rew_ny, info=info_ut)


def kor_rovdjur_prov_c_alt6070(env: Alt6070ArkefiendeEnv, infer_fn, v_cmd: float, n_prov: int = 10) -> dict:
    """Deterministiskt 10-starters 500 Hz MuJoCo C-prov mot anstormande 9-tons T. rex + 1,35 m/s stöt."""
    m = env.mj_model
    d = mujoco.MjData(m)
    lo, hi = np.asarray(env._lowers, dtype=np.float64), np.asarray(env._uppers, dtype=np.float64)
    q_ref_tab = np.asarray(env._q_ref_tab, dtype=np.float64)
    q_ref_mean = np.asarray(env._q_ref_mean, dtype=np.float64)
    orig_pose = np.asarray(env._orig_pose, dtype=np.float64)
    default_pose = np.asarray(env._default_pose, dtype=np.float64)
    grav_ff = np.asarray(env._q_grav_ff_np, dtype=np.float64)
    act_scale = np.asarray(env._act_scale, dtype=np.float64)
    sp_ids, ha_ids = np.asarray(env._foot_site_ids), np.asarray(env._foot_hal_ids)
    dt, substeps = float(env.dt), int(env.n_substeps)
    n_steg = 600  # 12 s
    stop_dist = max(1.85, 1.15 * env._hoft_m + 0.65)
    c_eval_z = float(max(0.0035, 0.003 * env._hoft_m))
    cmd_v_norm = float(getattr(env, "_cmd_v_norm", getattr(env._config, "cmd_v_norm", 1.8)))

    if env._roll_typ == "horn_forsvar":
        vinklar = [0.0, 0.25, -0.25, 0.45, -0.45, 0.15, -0.15, 0.55, -0.55, 0.0]
    elif env._roll_typ == "klubba_forsvar":
        vinklar = [2.6, -2.6, 2.2, -2.2, 1.8, -1.8, 2.8, -2.8, 1.5, -1.5]
    else:
        vinklar = [0.6, -0.6, 1.4, -1.4, 2.2, -2.2, 2.9, -2.9, 1.0, -1.0]

    n_uppratt = 0
    glid_all = []
    svans_all = []
    huvud_delta_all = []
    z_min_tot = 1e9

    for idx_p in range(n_prov):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = np.asarray(env._init_q, dtype=np.float64)
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        p_pel0 = d.xpos[env._backen_id].copy()
        ang = vinklar[idx_p % len(vinklar)]
        rov_pos = np.array([p_pel0[0] + 4.0 * math.cos(ang), p_pel0[1] + 4.0 * math.sin(ang), max(1.0, 0.90 * env._hoft_m)])
        krock_done = False
        last_act = np.zeros(m.nu, dtype=np.float64)
        fas = np.asarray(env._base_phase, dtype=np.float64).copy()
        prev_fxy = 0.5 * (d.site_xpos[sp_ids, :2] + d.site_xpos[ha_ids, :2])
        up_steg = 0

        for s in range(n_steg):
            mat = d.xmat[env._backen_id].reshape(3, 3)
            grav = mat[2, :]
            linvel = mat.T @ d.qvel[:3]
            angvel = d.qvel[3:6]
            yaw_now = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
            yaw_err = math.atan2(math.sin(yaw_now), math.cos(yaw_now))
            obs = np.clip(
                np.concatenate([
                    grav, linvel * 0.5, angvel * 0.25,
                    d.qpos[7:] - default_pose, d.qvel[6:] * 0.2, last_act,
                    np.sin(fas), np.cos(fas),
                    np.array([v_cmd / max(0.3, cmd_v_norm), yaw_err, 0.0], dtype=np.float32),
                ]).astype(np.float32),
                -10.0, 10.0,
            )
            act, _ = infer_fn(jp.array(obs), jax.random.PRNGKey(idx_p))
            last_act = 0.5 * np.clip(np.asarray(act, dtype=np.float64), -1.0, 1.0) + 0.5 * last_act

            fas_01 = ((fas[0] + math.pi) / (2.0 * math.pi)) % 1.0
            q_base = interpolera_q_ref(fas_01, q_ref_tab, q_ref_mean, orig_pose, abs(v_cmd), env._ref_v, np, ramp=1.0)
            ctrl, _, _, _ = berakna_p0a_styrning(
                q_base=q_base, grav_ff=grav_ff, act_filt=last_act, act_scale=act_scale,
                lo=lo, hi=hi, fas_01=fas_01, wz_mal=0.0, yaw_err=yaw_err,
                grav=grav, v_mal=abs(v_cmd), p0a_idx=env._p0a_idx, xp=np, ar_fyrbent=True,
            )
            d.ctrl[:] = np.clip(ctrl, lo, hi)

            p_pel = d.xpos[env._backen_id]
            dxy = p_pel[:2] - rov_pos[:2]
            dist = float(np.linalg.norm(dxy))
            u = dxy / max(1e-6, dist)
            brake = min(1.0, max(0.0, (dist - stop_dist) / 0.45))
            rov_pos[:2] += u * (1.50 * brake) * dt
            if m.nmocap > 0:
                d.mocap_pos[0] = rov_pos
                yr = math.atan2(-u[1], -u[0])
                d.mocap_quat[0] = np.array([math.cos(0.5 * yr), 0.0, 0.0, math.sin(0.5 * yr)])
            if not krock_done and dist <= stop_dist + 0.30:
                krock_done = True
                sign_l = 1.0 if (idx_p % 2 == 0) else -1.0
                d.qvel[0:2] += 1.35 * u + 0.40 * sign_l * np.array([-u[1], u[0]])
            if (s + 1) % 240 == 0:
                krock_done = False
                rov_pos = np.array([p_pel[0] + 4.0 * math.cos(ang), p_pel[1] + 4.0 * math.sin(ang), max(1.0, 0.90 * env._hoft_m)])

            for _ in range(substeps):
                mujoco.mj_step(m, d)

            fz = np.minimum(d.site_xpos[sp_ids, 2], d.site_xpos[ha_ids, 2])
            fxy = 0.5 * (d.site_xpos[sp_ids, :2] + d.site_xpos[ha_ids, :2])
            fv = np.linalg.norm(fxy - prev_fxy, axis=-1) / dt
            z_min_tot = min(z_min_tot, float(np.min(fz)))
            for fi in range(len(sp_ids)):
                if fz[fi] <= c_eval_z:
                    glid_all.append(float(fv[fi]))
            prev_fxy = fxy

            if dist <= stop_dist + 0.95:
                if len(env._svans_yaw_idx_np) > 0:
                    svans_all.append(float(np.mean(np.abs(d.qvel[6 + env._svans_yaw_idx_np]))))
                if len(env._huvud_pitch_idx_np) > 0:
                    huvud_delta_all.append(float(math.degrees(np.mean(d.qpos[7 + env._huvud_pitch_idx_np] - orig_pose[env._huvud_pitch_idx_np]))))

            fsc = float(berakna_fas_frekvensskala(abs(v_cmd), env._ref_v, np))
            fas = ((fas + 2.0 * math.pi * dt * (fsc / env._ref_cykel_s) + math.pi) % (2.0 * math.pi)) - math.pi

            mat_n = d.xmat[env._backen_id].reshape(3, 3)
            if d.xpos[env._backen_id, 2] < 0.60 * env._hoft_z_ref or mat_n[2, 2] < 0.65 or not np.all(np.isfinite(d.qpos)):
                break
            up_steg += 1

        if up_steg == n_steg:
            n_uppratt += 1

    glid_p90 = float(np.percentile(glid_all, 90)) if glid_all else 9.9
    svans_p80 = float(np.percentile(svans_all, 80)) if svans_all else 0.0
    huvud_mean = float(np.mean(huvud_delta_all)) if huvud_delta_all else 0.0
    return {
        "roll": env._roll_typ,
        "n_uppratt": n_uppratt,
        "n_prov": n_prov,
        "glid_p90_m_s": round(glid_p90, 4),
        "z_min_cm": round(100.0 * z_min_tot, 2),
        "svans_yaw_p80_rad_s": round(svans_p80, 3),
        "huvud_pitch_snitt_deg": round(huvud_mean, 2),
        "gron": bool(n_uppratt >= 9 and z_min_tot >= -0.015),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("art", choices=list(ARKEFIENDE_ROLLER.keys()))
    ap.add_argument("--timesteps", type=int, default=12_288_000)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--num-evals", type=int, default=9)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--ent", type=float, default=0.0015)
    ap.add_argument("--seed", type=int, default=6070)
    ap.add_argument("--impl", choices=["jax", "warp"], default="warp")
    ap.add_argument("--naconmax", type=int, default=32768)
    ap.add_argument("--njmax", type=int, default=180)
    ap.add_argument("--ut-mapp", type=str, default="")
    ap.add_argument("--warmstart-pkl", type=str, default="")
    ap.add_argument("--torrprov", action="store_true")
    args = ap.parse_args()

    art = args.art
    roll = ARKEFIENDE_ROLLER[art]
    ut_mapp = args.ut_mapp or os.path.join(DIR, f"work_{art.lower()}_{roll}")
    os.makedirs(ut_mapp, exist_ok=True)

    spec_all = json.load(open(os.path.join(PKG_6060, "spec_alt6060_16arter.json"), encoding="utf-8"))
    sp = spec_all[art]
    art_dir = os.path.join(PKG_6060, "arter", art)
    map_doc = json.load(open(os.path.join(art_dir, f"{art}_mappning.json"), encoding="utf-8"))
    map_doc["xml"] = os.path.join(DIR, "xml", f"{art}_alt6070_rovdjur.xml")
    ref_ga = os.path.join(art_dir, f"{art}_ref_ga.npz")
    ws_p = args.warmstart_pkl or os.path.join(DIR, "varmstart", f"{art.lower()}_alt6060_del1_best_params.pkl")

    def _mk_cfg(knuff: bool):
        c = am.make_alt4759_art_config(
            ar_fyrbent=True,
            v_min=float(sp["v_min"]),
            v_max=float(sp["v_max"]),
            sim_dt=float(sp["sim_dt"]),
            ctrl_dt=0.02,
            wz_max=0.35,
            cmd_v_norm=float(sp["cmd_v_norm"]),
            aktivera_knuff=knuff,
            knuff_min=0.45,
            knuff_max=1.10,
            mjx_impl=args.impl,
            naconmax=args.naconmax,
            njmax=args.njmax,
            tvabent_glid_ledbroms=True,
        )
        c.rovdjur_andel = 0.85
        c.arkefiende_roll = roll
        c.rovdjur_stott_min = 0.85
        c.rovdjur_stott_max = 1.75
        return c

    env = Alt6070ArkefiendeEnv(map_doc, _mk_cfg(True), ref_ga_path=ref_ga)
    eval_env = Alt6070ArkefiendeEnv(map_doc, _mk_cfg(False), ref_ga_path=ref_ga)
    o_perm, o_sign, a_perm, a_sign = sym_p0.bygg_obs_spegel_karta(env)

    print(
        f"[ALT 6070 ARKEFIENDE] {art} ({roll}) | impl={getattr(env._mjx_model, 'impl', None)} "
        f"| nu={env.action_size} | obs={env.observation_size} | nmocap={env.mj_model.nmocap}",
        flush=True,
    )

    make_networks = functools.partial(
        sym_p0.make_symmetric_ppo_networks,
        o_perm=o_perm, o_sign=o_sign, a_perm=a_perm, a_sign=a_sign,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )

    p_ws = pickle.load(open(ws_p, "rb"))
    assert int(p_ws[0].mean.shape[0]) == env.observation_size, f"Warmstart obs mismatch: {p_ws[0].mean.shape[0]} vs {env.observation_size}"

    if args.torrprov:
        st = env.reset(jax.random.PRNGKey(6070))
        for _ in range(3):
            st = env.step(st, jp.zeros((env.action_size,), dtype=jp.float32))
        assert st.obs.shape == (env.observation_size,) and bool(jp.all(jp.isfinite(st.obs)))
        net = make_networks(env.observation_size, env.action_size, preprocess_observations_fn=running_statistics.normalize)
        inf = ppo_networks.make_inference_fn(net)(p_ws, deterministic=True)
        o_t = jp.array(st.obs, dtype=jp.float32)
        o_m = o_t[jp.array(o_perm)] * jp.array(o_sign)
        a1, _ = inf(o_t, jax.random.PRNGKey(0))
        a2, _ = inf(o_m, jax.random.PRNGKey(0))
        sym_err = float(jp.max(jp.abs(a2 - a1[jp.array(a_perm)] * jp.array(a_sign))))
        assert sym_err < 1e-5, f"Symmetrifel {sym_err}"
        print(f"ALT6070_{art.upper()}_TORRPROV_GRON | roll={roll} obs={env.observation_size} act={env.action_size} sym_err={sym_err:.2e}")
        return

    t0 = time.time()
    out_best = os.path.join(ut_mapp, f"{art.lower()}_alt6070_{roll}_best_params.pkl")
    out_last = os.path.join(ut_mapp, f"{art.lower()}_alt6070_{roll}_last_params.pkl")
    out_vald = os.path.join(ut_mapp, f"{art.lower()}_alt6070_{roll}_vald_params.pkl")
    meta_path = os.path.join(ut_mapp, f"{art.lower()}_alt6070_{roll}_meta.json")
    snap_dir = os.path.join(ut_mapp, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    snap_paths = [("ckpt0", ws_p)]
    best_rew, best_step, hist, step_to_pkl, eval_cnt = [-1e9], [0], [], {}, [0]

    def save_ckpt(current_step, make_policy, params):
        eval_cnt[0] += 1
        step_i = int(current_step)
        with open(out_last + ".tmp", "wb") as f:
            pickle.dump(params, f)
        os.replace(out_last + ".tmp", out_last)
        sp_all = os.path.join(snap_dir, f"step_{step_i:09d}.pkl")
        with open(sp_all + ".tmp", "wb") as f:
            pickle.dump(params, f)
        os.replace(sp_all + ".tmp", sp_all)
        step_to_pkl[step_i] = sp_all
        if eval_cnt[0] in {3, 6, 9}:
            snap_paths.append((f"snap_{eval_cnt[0]:02d}", sp_all))

    def progress(num_steps, metrics):
        step_i = int(num_steps)
        rew = float(metrics.get("eval/episode_reward", 0.0))
        elen = float(metrics.get("eval/avg_episode_length", 0.0))
        hist.append({"step": step_i, "tid_s": round(time.time() - t0, 1), "eval_reward": round(rew, 3), "avg_ep_len": round(elen, 1)})
        print(f"  [alt6070-{art.lower()}] step={step_i:>10,d} ({time.time()-t0:5.0f}s) eval_rew={rew:+8.2f} ep_len={elen:6.1f}", flush=True)
        if rew >= best_rew[0] or not os.path.isfile(out_best):
            best_rew[0] = rew
            best_step[0] = step_i
            src = step_to_pkl.get(step_i, out_last)
            if os.path.isfile(src):
                shutil.copy2(src, out_best)
        json.dump(
            {
                "alt": f"Alt 6070 Del 2 ({art} {roll})", "art": art, "roll": roll,
                "lr": args.lr, "ent": args.ent, "seed": args.seed,
                "actual_timesteps": step_i, "target_timesteps": args.timesteps,
                "best_step": best_step[0], "best_eval_reward": best_rew[0],
                "tid_s": round(time.time() - t0, 1), "hist": hist,
            },
            open(meta_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False,
        )

    make_inf, params, _ = brax_ppo.train(
        environment=env,
        eval_env=eval_env,
        wrap_env_fn=functools.partial(pg_wrapper.wrap_for_brax_training, full_reset=True),
        num_timesteps=args.timesteps,
        num_evals=args.num_evals,
        reward_scaling=1.0,
        episode_length=1000,
        normalize_observations=True,
        deterministic_eval=True,
        action_repeat=1,
        unroll_length=20,
        num_minibatches=32,
        num_updates_per_batch=4,
        discounting=0.995,
        learning_rate=args.lr,
        entropy_cost=args.ent,
        num_envs=args.num_envs,
        batch_size=256,
        network_factory=make_networks,
        progress_fn=progress,
        policy_params_fn=save_ckpt,
        restore_params=p_ws,
        restore_value_fn=False,
        seed=args.seed,
    )
    with open(out_last + ".tmp", "wb") as f:
        pickle.dump(params, f)
    os.replace(out_last + ".tmp", out_last)
    if not os.path.isfile(out_best):
        shutil.copy2(out_last, out_best)

    kandidater = list(snap_paths) + [("best", out_best), ("last", out_last)]
    utfall = {}
    basta_et, basta_po, basta_p = None, None, None
    v_prov = float(sp["v_ref"])
    for et, pkl_p in kandidater:
        if not os.path.isfile(pkl_p):
            continue
        inf = jax.jit(make_inf(pickle.load(open(pkl_p, "rb")), deterministic=True))
        res = kor_rovdjur_prov_c_alt6070(eval_env, inf, v_cmd=v_prov, n_prov=10)
        utfall[et] = res
        eff_score = res["svans_yaw_p80_rad_s"] if roll in ("klubba_forsvar", "flykt_svansslag") else max(0.0, res["huvud_pitch_snitt_deg"]) * 0.1
        po = (int(res["gron"]), res["n_uppratt"], round(eff_score - 2.0 * res["glid_p90_m_s"], 4))
        print(
            f"  [ALT6070 {art} {et:7s}] gron={res['gron']} up={res['n_uppratt']}/10 "
            f"glid={res['glid_p90_m_s']:.4f} z_min={res['z_min_cm']:.2f}cm "
            f"svans_p80={res['svans_yaw_p80_rad_s']:.3f}rad/s huv_pitch={res['huvud_pitch_snitt_deg']:+.2f}°",
            flush=True,
        )
        if basta_po is None or po > basta_po:
            basta_po, basta_et, basta_p = po, et, pkl_p

    if basta_p:
        shutil.copy2(basta_p, out_vald)
    utfall["_vald_basta_grind"] = {"etikett": basta_et, "poang": list(basta_po or ())}
    json.dump(utfall, open(os.path.join(ut_mapp, f"{art.lower()}_alt6070_{roll}_eval.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"[ALT 6070 {art} VALD] {basta_et} -> {out_vald}", flush=True)


if __name__ == "__main__":
    main()
