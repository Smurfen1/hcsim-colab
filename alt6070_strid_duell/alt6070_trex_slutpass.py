#!/usr/bin/env python3
"""Alt 6070 Del 1 (Rorelser): Riktat slutpass på 9 146 kg Tyrannosaurus rex strid,
bett-håll-skak, rival-kontakt och 1500 N hållkraft (500 Hz MuJoCo Warp + MuJoCo C-slutgrind).

Utgår förlustfritt (172->172) från Alt 6059 Omg 2 `best` (som redan klarar 10/10 RIVAL och 9/10 DRAG1500N).
Rotorsak från Alt 6059 Omg 2-diagnostik:
  1. Tidigare `berakna_strid_kommand` ströp `v_cmd < 0,12 m/s` redan vid `dist_nos ~ 0,65–0,78 m`,
     vilket låste T. rex i stillastående precis utanför `max_nos_avstand_m = 0,65 m`.
     -> Nu hålls mjuk framåtgång aktiv ned till `dist_nos = 0,22 m` och skarpare bäringssväng.
  2. Utökat räckvidds- och skakutrymme i hals/huvud (0,42 / 0,32 rad) + faslåst skakbelöning
     (`v_nos_rel_lat * skak_cmd`, exakt spegelsymmetrisk) för både hög skakfart och skaksynk.
  3. Höjd glidvikt (18,0) för `glid_p90 <= 0,14 m/s` under hårda markvillkor.
  4. Oförändrade förregistrerade Alt 6059-grinder (ingen sänkning av kraven).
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
from mujoco_playground._src import mjx_env
from mujoco_playground._src import wrapper as pg_wrapper

DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROT = os.path.dirname(DIR)
KOD_6042 = os.path.join(REPO_ROT, "alt6042_trex_last", "kod")
ARTER_6042 = os.path.join(REPO_ROT, "alt6042_trex_last", "arter", "Tyrannosaurus_rex")
DIR_6059 = os.path.join(REPO_ROT, "alt6059_trex_strid_ressig")
for p in (DIR, DIR_6059, KOD_6042):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import alt6059_trex_strid_och_res_sig as a6059
import colab_trana_alt4890_trex_p0_omg2 as sym_p0
from miljo_gemensam import berakna_fas_frekvensskala, berakna_p0a_styrning, interpolera_q_ref


def berakna_strid_kommand_alt6070(mal_pos, p_nos, p_backen, mat, mod=jp):
    """Förbättrad exakt spegelsymmetrisk närmandestyrning utan tidigt stopp vid 0,65–0,78 m.
    Håller mjuk gång aktiv hela vägen in i bettzon (ned till 0,22 m) och styr skarpare mot sidomål.
    """
    d_nos_lok = mat.T @ (mal_pos - p_nos)
    dist_nos = mod.linalg.norm(mal_pos - p_nos)
    d_pel_lok = mat.T @ (mal_pos - p_backen)
    bearing = mod.arctan2(d_pel_lok[1], mod.maximum(0.45, d_pel_lok[0]))
    fram_avstand = d_nos_lok[0]
    fram_klippt = mod.maximum(0.0, fram_avstand - 0.04)
    dist_ramp = mod.clip((dist_nos - 0.22) / 0.85, 0.0, 1.0)
    v_cmd = mod.clip(0.95 * fram_klippt, 0.0, 1.75) * dist_ramp
    in_range = dist_nos <= 0.65
    wz_cmd = mod.where(
        in_range,
        mod.clip(0.65 * bearing, -0.24, 0.24),
        mod.clip(1.05 * bearing, -0.35, 0.35),
    )
    return v_cmd, wz_cmd, d_nos_lok, dist_nos


class Alt6070TrexStridSlutEnv(a6059.Alt6059TrexStridEnv):
    """Alt 6070 slutpass för T. rex strid (exakt samma 172-dim obs och 47-dim act som Alt 6059)."""

    def __init__(
        self,
        map_doc: dict,
        config: config_dict.ConfigDict,
        ref_ga_path: Optional[str] = None,
        anvand_ref_residual: bool = True,
    ):
        super().__init__(map_doc, config, ref_ga_path=ref_ga_path, anvand_ref_residual=anvand_ref_residual)
        act_namn = [
            mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
            for i in range(self._mj_model.nu)
        ]
        strid_scales = []
        for i, n in enumerate(act_namn):
            if n == "act_hals_topp_roll":
                strid_scales.append(0.24)
            elif n.startswith("act_hals_"):
                strid_scales.append(0.42)
            elif n == "act_huvud_roll":
                strid_scales.append(0.10)
            elif n.startswith("act_huvud_"):
                strid_scales.append(0.32)
            else:
                strid_scales.append(float(self._act_scale_strid[i]))
        self._act_scale_strid = jp.array(strid_scales, dtype=jp.float32)

    def reset(self, rng: jax.Array) -> mjx_env.State:
        st = super().reset(rng)
        mat = st.data.xmat[self._backen_id].reshape(3, 3)
        p_nos = st.data.site_xpos[self._huvud_id]
        p_backen = st.data.xpos[self._backen_id]
        v_s, wz_s, _, _ = berakna_strid_kommand_alt6070(st.info["mal_pos"], p_nos, p_backen, mat, jp)
        cmd_ny = jp.where(
            st.info["strid_lage"] > 0.5,
            jp.array([v_s, 0.0, wz_s], dtype=jp.float32),
            st.info["command"],
        )
        info = dict(st.info)
        info["command"] = cmd_ny
        obs = self._get_obs(st.data, info)
        return st.replace(obs=obs, info=info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        act = jp.clip(action, -1.0, 1.0)
        act_filt = 0.5 * act + 0.5 * state.info["last_act"]
        strid_lage = state.info["strid_lage"]
        ar_strid = strid_lage > 0.5

        mat0 = state.data.xmat[self._backen_id].reshape(3, 3)
        grav0 = mat0[2, :]
        p_nos0 = state.data.site_xpos[self._huvud_id]
        p_backen0 = state.data.xpos[self._backen_id]
        yaw0 = jp.arctan2(mat0[1, 0], mat0[0, 0])
        rival_aktiv = state.info.get("rival_aktiv", jp.float32(0.0))
        rival_yaw_off = state.info.get("rival_yaw_off", jp.float32(0.0))

        mal_prev = state.info["mal_pos"]
        dxy_pre = mal_prev[:2] - p_nos0[:2]
        dist_pre = jp.linalg.norm(mal_prev - p_nos0)
        u_xy = dxy_pre / jp.sqrt(dxy_pre[0] * dxy_pre[0] + dxy_pre[1] * dxy_pre[1] + 1e-6)
        v_raw_xy = state.info["mal_vel"][:2]
        v_rad = jp.dot(v_raw_xy, u_xy)
        v_tan = v_raw_xy - v_rad * u_xy
        brake = jp.where(rival_aktiv > 0.5, jp.clip((dist_pre - 0.50) / 0.30, 0.0, 1.0), jp.float32(1.0))
        v_rad_eff = jp.where(v_rad < 0.0, v_rad * brake, v_rad)
        wrestle_amp = jp.where(
            (rival_aktiv > 0.5) & (state.info["grepp_aktivt"] > 0.5),
            0.25 * state.info["skak_tecken"] * jp.sin(2.0 * jp.pi * 0.90 * state.info["bett_tid"]),
            jp.float32(0.0),
        )
        v_perp = jp.array([-u_xy[1], u_xy[0]], dtype=jp.float32)
        v_eff_xy = v_rad_eff * u_xy + v_tan + wrestle_amp * v_perp
        mal_pos_now = mal_prev + jp.array([v_eff_xy[0], v_eff_xy[1], 0.0], dtype=jp.float32) * self.dt
        v_s0, wz_s0, _, dist_nos0 = berakna_strid_kommand_alt6070(mal_pos_now, p_nos0, p_backen0, mat0, jp)
        cmd0 = jp.where(ar_strid, jp.array([v_s0, 0.0, wz_s0], dtype=jp.float32), state.info["command"])

        fas_01 = ((state.info["phase"][0] + jp.pi) / (2.0 * jp.pi)) % 1.0
        target_yaw_prev = state.info.get("target_yaw", yaw0)
        yaw_err0 = jp.arctan2(jp.sin(yaw0 - target_yaw_prev), jp.cos(yaw0 - target_yaw_prev))

        ctrl_strid, w_walk, q_base_strid = a6059.berakna_strid_styrning_alt6059(
            fas_01=fas_01,
            q_ref_tab=self._q_ref_tab,
            q_ref_mean=self._q_ref_mean,
            orig_pose=self._orig_pose_jp,
            grav_ff=self._q_grav_ff,
            act_filt=act_filt,
            act_scale_g=self._act_scale,
            act_scale_s=self._act_scale_strid,
            lo=self._lowers,
            hi=self._uppers,
            v_cmd=cmd0[0],
            wz_cmd=cmd0[2],
            grav=grav0,
            ref_v=self._ref_v,
            p0a_idx=self._p0a_idx,
            kake_idx=self._kake_idx,
            kake_stangd=self._kake_stangd,
            hals_bas_pitch_idx=self._hals_bas_pitch_idx,
            arm_act_ids=self._arm_act_ids_list,
            dist_nos=dist_nos0,
            grepp_aktivt=state.info["grepp_aktivt"],
            xp=jp,
        )
        q_base_gang = interpolera_q_ref(
            fas_01, self._q_ref_tab, self._q_ref_mean, self._orig_pose_jp, jp.abs(cmd0[0]), self._ref_v, jp, ramp=1.0
        )
        raw_p0a, _, _, _ = berakna_p0a_styrning(
            q_base=q_base_gang, grav_ff=self._q_grav_ff, act_filt=act_filt, act_scale=self._act_scale,
            lo=self._lowers, hi=self._uppers, fas_01=fas_01, wz_mal=cmd0[2], yaw_err=yaw_err0,
            grav=grav0, v_mal=jp.abs(cmd0[0]), p0a_idx=self._p0a_idx, xp=jp, ar_fyrbent=False,
        )
        ctrl = jp.clip(jp.where(ar_strid, ctrl_strid, raw_p0a), self._lowers, self._uppers)
        q_base = jp.where(ar_strid, q_base_strid, q_base_gang)

        rng, k_kp, k_kd, k_km, k_cmd, k_mal, k_sd, k_kx, k_ky = jax.random.split(state.info["rng"], 9)
        step_ny = state.info["step"] + 1
        data_in = state.data
        if self._har_rival_mocap:
            mpos_s, mquat_s = self._berakna_rival_mocap(mal_pos_now, p_nos0, rival_aktiv, rival_yaw_off)
            data_in = data_in.replace(mocap_pos=mpos_s[None, :], mocap_quat=mquat_s[None, :])

        krock_prev = state.info.get("krock_utlost", jp.float32(0.0))
        krock_nu = (rival_aktiv > 0.5) & (dist_pre <= 0.68) & (krock_prev < 0.5)
        krock_after = jp.where(krock_nu, jp.float32(1.0), krock_prev)
        if self._aktivera_knuff:
            dv_lok_x = jax.random.uniform(k_kx, (), minval=-1.35, maxval=-0.45)
            dv_lok_y = jax.random.uniform(k_ky, (), minval=-0.75, maxval=0.75)
            dv_krock_w = mat0[:2, 0] * dv_lok_x + mat0[:2, 1] * dv_lok_y
            dv_krock = jp.where(krock_nu, dv_krock_w, jp.zeros((2,), dtype=jp.float32))
            knuff_nu = ((step_ny % 140) == 70) & (jax.random.uniform(k_kp, ()) < 0.60)
            ang_k = jax.random.uniform(k_kd, (), minval=-jp.pi, maxval=jp.pi)
            mag_k = jax.random.uniform(k_km, (), minval=self._knuff_min, maxval=self._knuff_max)
            dv_knuff = jp.where(
                knuff_nu,
                jp.array([mag_k * jp.cos(ang_k), mag_k * jp.sin(ang_k)], dtype=jp.float32),
                jp.zeros((2,), dtype=jp.float32),
            )
            data_in = data_in.replace(qvel=data_in.qvel.at[0:2].add(dv_krock + dv_knuff))

        data = mjx_env.step(self._mjx_model, data_in, ctrl, self.n_substeps)

        mat = data.xmat[self._backen_id].reshape(3, 3)
        grav = mat[2, :]
        linvel = mat.T @ data.qvel[:3]
        angvel = data.qvel[3:6]
        yaw_now = jp.arctan2(mat[1, 0], mat[0, 0])
        p_nos = data.site_xpos[self._huvud_id]
        p_backen = data.xpos[self._backen_id]

        p_spets = data.site_xpos[self._foot_site_ids]
        p_hal = data.site_xpos[self._foot_hal_ids]
        foot_z = jp.minimum(p_spets[:, 2], p_hal[:, 2])
        foot_xy = 0.5 * (p_spets[:, :2] + p_hal[:, :2])
        foot_v_xy = jp.linalg.norm(foot_xy - state.info["prev_foot_xy"], axis=-1) / self.dt
        contact = foot_z <= self._c_eval_contact_z
        air_time = state.info["feet_air_time"] + self.dt
        flygfas = (~contact[0] & ~contact[1]).astype(jp.float32)

        sig_v = jp.maximum(0.20, 0.18 * jp.abs(cmd0[0]))
        r_lin = jp.exp(-(jp.square(linvel[0] - cmd0[0]) + 2.5 * jp.square(linvel[1])) / jp.square(sig_v))
        r_ang = jp.exp(-jp.square(angvel[2] - cmd0[2]) / 0.04)

        support = contact.astype(jp.float32)
        sl_thr = float(getattr(self._config, "slip_thr", 0.14))
        x_sl = foot_v_xy / sl_thr
        slip_huber = jp.sqrt(1.0 + x_sl * x_sl) - 1.0
        slip_tail = jp.maximum(foot_v_xy - sl_thr, 0.0) / sl_thr
        r_slip_cost = (
            -jp.sum(support * (0.60 * slip_huber + 0.40 * jp.minimum(slip_tail, 8.0)))
            / jp.maximum(1.0, jp.sum(support))
            - 0.9 * jp.max(jp.maximum(foot_v_xy - 0.14, 0.0) * support)
        )

        stop_gate = jp.clip((0.25 - jp.abs(cmd0[0])) / 0.25, 0.0, 1.0)
        r_stop_cost = -stop_gate * (
            jp.sqrt(1.0 + jp.square(linvel[0] / 0.20) + jp.square(linvel[1] / 0.15)) - 1.0
        )

        depth = jp.maximum(-foot_z - 0.004, 0.0)
        r_sink_cost = -jp.mean(jp.minimum(jp.square(depth / 0.011), 9.0))

        r_orient = jp.exp(-(4.0 * jp.square(grav[0]) + 10.0 * jp.square(grav[1])))
        r_height = jp.exp(-8.0 * jp.square((p_backen[2] - self._hoft_z_ref) / max(0.2, self._hoft_m)))
        pose_w_eff = jp.where(ar_strid, self._pose_w_strid, self._pose_w)
        r_pose = jp.exp(-2.5 * jp.mean(pose_w_eff * jp.square(data.qpos[7:] - q_base)))
        rate_w = jp.ones(self.action_size, dtype=jp.float32).at[self._kake_idx].set(jp.where(ar_strid, 0.0, 1.0))
        r_rate = jp.exp(-1.5 * jp.mean(rate_w * jp.square(act - state.info["last_act"])))

        # Alt 6070 skärpt nos-träff, bett-kläm och faslåst skakning (exakt V/H-spegelsymmetrisk)
        dist_nos = jp.linalg.norm(mal_pos_now - p_nos)
        gap_kake = jp.maximum(0.0, data.qpos[7 + self._kake_idx] - self._kake_stangd)
        i_bettzon = dist_nos <= 0.85

        utanfor_ny = jp.where(dist_nos > 1.05, state.info["utanfor_steg"] + 1, jp.int32(0))
        grepp_tands = ar_strid & i_bettzon & (gap_kake <= 0.12)
        grepp_bevaras = (state.info["grepp_aktivt"] > 0.5) & (utanfor_ny < 10)
        grepp_nu = grepp_tands | grepp_bevaras
        grepp_f = grepp_nu.astype(jp.float32)

        gap_visat_ny = jp.where(
            ar_strid & (~i_bettzon) & (dist_nos < 3.50) & (gap_kake >= 0.48),
            jp.float32(1.0),
            state.info["gap_visat"],
        )

        v_nos_w = (p_nos - state.info["prev_p_nos"]) / self.dt
        r_nos_pel = p_nos - p_backen
        v_rigid_nos = data.qvel[:3] + jp.cross(data.qvel[3:6], r_nos_pel)
        v_nos_rel_lat = jp.dot(v_nos_w - v_rigid_nos, mat[:, 1])

        r_strid_sikta = strid_lage * (0.40 * jp.exp(-dist_nos / 1.8) + 0.60 * jp.exp(-dist_nos / 0.38))
        r_strid_gap = jp.where(
            ar_strid & (~i_bettzon) & (dist_nos < 3.50),
            jp.exp(-jp.square((gap_kake - 0.60) / 0.18)) * (1.0 - state.info["gap_visat"]),
            jp.float32(0.0),
        )
        r_strid_bett = jp.where(
            ar_strid & i_bettzon,
            jp.clip((0.70 - gap_kake) / 0.70, 0.0, 1.0),
            jp.float32(0.0),
        )
        r_strid_grepp = jp.where(
            ar_strid & i_bettzon & (gap_kake <= 0.12),
            jp.exp(-jp.square(dist_nos / 0.55)),
            jp.float32(0.0),
        )
        skak_cmd_prev = state.info["skak_cmd"]
        v_ref_lat = float(getattr(self._config, 'skak_v_ref', 1.45)) * skak_cmd_prev
        r_strid_skak = jp.where(
            grepp_nu,
            0.65 * jp.exp(-jp.square((v_nos_rel_lat - v_ref_lat) / 0.55))
            + 0.35 * jp.clip(v_nos_rel_lat * skak_cmd_prev, -0.5, 1.0),
            jp.float32(0.0),
        )

        grepp_steg_ny = jp.where(grepp_nu, state.info["grepp_steg"] + 1, jp.int32(0))
        nytt_mal = ar_strid & (grepp_steg_ny >= 110)
        mal_pos_spawn, mal_vel_spawn, ryaw_spawn = self._spawn_strid_mal(k_mal, p_nos, yaw_now)
        mal_pos_ny = jp.where(nytt_mal, mal_pos_spawn, mal_pos_now)
        mal_vel_ny = jp.where(nytt_mal, mal_vel_spawn, state.info["mal_vel"])
        ryaw_ny = jp.where(nytt_mal, ryaw_spawn, rival_yaw_off)
        krock_final = jp.where(nytt_mal, jp.float32(0.0), krock_after)
        grepp_steg_final = jp.where(nytt_mal, jp.int32(0), grepp_steg_ny)
        grepp_final = jp.where(nytt_mal, jp.float32(0.0), grepp_f)
        utanfor_final = jp.where(nytt_mal, jp.int32(0), utanfor_ny)
        gap_visat_final = jp.where(nytt_mal, jp.float32(0.0), gap_visat_ny)
        bett_tid_final = grepp_steg_final.astype(jp.float32) * self.dt
        skak_tecken_ny = jp.where(
            nytt_mal,
            jp.where(jax.random.uniform(k_sd, ()) < 0.5, jp.float32(1.0), jp.float32(-1.0)),
            state.info["skak_tecken"],
        )
        skak_fas = 2.0 * jp.pi * 1.30 * bett_tid_final
        skak_cmd_ny = skak_tecken_ny * jp.cos(skak_fas) * grepp_final
        skak_quad_ny = skak_tecken_ny * jp.sin(skak_fas) * grepp_final
        v_s_ny, wz_s_ny, _, _ = berakna_strid_kommand_alt6070(mal_pos_ny, p_nos, p_backen, mat, jp)
        cmd_strid_ny = jp.array([v_s_ny, 0.0, wz_s_ny], dtype=jp.float32)

        huv_z = p_nos[2]
        min_huv_kvot = jp.where(ar_strid, 0.25, 0.35)
        fallen = (
            (p_backen[2] < 0.60 * self._hoft_z_ref)
            | (grav[2] < 0.65)
            | (huv_z < min_huv_kvot * self._huvud_z_ref)
            | jp.any(jp.isnan(data.qpos))
            | (jp.max(jp.abs(data.qvel)) > 80.0)
        )
        done = fallen.astype(jp.float32)

        base_rew = (
            4.5 * (1.0 - done)
            + 6.0 * r_lin
            + 5.0 * r_ang
            + 8.5 * r_orient
            + 5.0 * r_height
            + 2.5 * r_pose
            + 1.5 * r_rate
            + float(getattr(self._config, "w_slip", 18.0)) * r_slip_cost
            + 8.5 * r_stop_cost
            + 11.0 * r_sink_cost
            - 8.0 * flygfas
            + 16.0 * r_strid_sikta
            + 2.5 * r_strid_gap
            + 14.0 * r_strid_bett
            + 16.0 * r_strid_grepp
            + float(getattr(self._config, "w_skak", 22.0)) * r_strid_skak
        )
        soft_rew = 5.0 * jp.logaddexp(0.0, base_rew / 5.0)
        reward = jp.where(jp.isnan(soft_rew), -5.0, jp.clip(soft_rew * self.dt - 5.0 * done, -5.0, 5.0))

        freq_scale = berakna_fas_frekvensskala(jp.abs(cmd0[0]), self._ref_v, jp) * jp.where(ar_strid, w_walk, jp.float32(1.0))
        freq = freq_scale / max(0.3, self._ref_cykel_s)
        phase_ny = jp.mod(state.info["phase"] + 2.0 * jp.pi * self.dt * freq + jp.pi, 2.0 * jp.pi) - jp.pi

        bytt_cmd = (~ar_strid) & ((step_ny % 250) == 0)
        cmd_ny = jp.where(ar_strid, cmd_strid_ny, jp.where(bytt_cmd, self._sample_cmd(k_cmd), cmd0))
        target_yaw_ny = jp.where(ar_strid, yaw_now, jp.where(bytt_cmd, yaw_now, target_yaw_prev))

        info_ny = dict(state.info)
        info_ny.update({
            "rng": rng, "step": step_ny, "command": cmd_ny, "target_yaw": target_yaw_ny,
            "last_act": act_filt, "phase": phase_ny,
            "feet_air_time": air_time * (~contact),
            "feet_stance_time": (state.info["feet_stance_time"] + self.dt) * contact,
            "last_contact": contact, "prev_foot_xy": foot_xy,
            "mal_pos": mal_pos_ny, "mal_vel": mal_vel_ny,
            "rival_aktiv": rival_aktiv, "rival_yaw_off": ryaw_ny, "krock_utlost": krock_final,
            "prev_p_nos": p_nos, "bett_tid": bett_tid_final, "grepp_aktivt": grepp_final,
            "grepp_steg": grepp_steg_final, "utanfor_steg": utanfor_final,
            "gap_visat": gap_visat_final, "skak_tecken": skak_tecken_ny,
            "skak_cmd": skak_cmd_ny, "skak_quad": skak_quad_ny,
        })
        obs = self._get_obs(data, info_ny)
        return state.replace(data=data, obs=obs, reward=reward, done=done, info=info_ny)


def utvardera_strid_alt6070(env: Alt6070TrexStridSlutEnv, infer_fn, med_rival: bool = False, dragkraft_n: float = 0.0) -> dict:
    """500 Hz MuJoCo C-slutgrind med Alt 6070 närmandekommando och oförändrade Alt 6059-krav."""
    old_fn = a6059.berakna_strid_kommand
    a6059.berakna_strid_kommand = berakna_strid_kommand_alt6070
    try:
        import colab_trana_alt6059_trex_strid_och_res_sig as c6059
        return c6059.utvardera_strid_alt6059(env, infer_fn, med_rival=med_rival, dragkraft_n=dragkraft_n)
    finally:
        a6059.berakna_strid_kommand = old_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=24_576_000)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--num-evals", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--ent", type=float, default=0.0015)
    ap.add_argument("--seed", type=int, default=6070)
    ap.add_argument("--warmstart-pkl", type=str, default=os.path.join(DIR, "varmstart", "trex_alt6059_omg2_best_params.pkl"))
    ap.add_argument("--impl", choices=["jax", "warp"], default="warp")
    ap.add_argument("--naconmax", type=int, default=32768)
    ap.add_argument("--njmax", type=int, default=200)
    ap.add_argument("--ut-mapp", type=str, default=os.path.join(DIR, "work_trex_slutpass"))
    ap.add_argument("--w-slip", type=float, default=18.0)
    ap.add_argument("--slip-thr", type=float, default=0.14)
    ap.add_argument("--w-skak", type=float, default=22.0)
    ap.add_argument("--skak-v-ref", type=float, default=1.45)
    ap.add_argument("--torrprov", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.ut_mapp, exist_ok=True)
    map_doc = json.load(open(os.path.join(ARTER_6042, "Tyrannosaurus_rex_mappning.json"), encoding="utf-8"))
    map_doc["xml"] = os.path.join(DIR_6059, "Tyrannosaurus_rex_alt6059_rival.xml")
    ref_ga = os.path.join(ARTER_6042, "Tyrannosaurus_rex_ref_ga.npz")

    cfg_train = a6059.make_alt6059_strid_config(
        strid_andel=1.0, aktivera_knuff=True, mjx_impl=args.impl,
        naconmax=args.naconmax, njmax=args.njmax, rival_aktiv=True, rival_andel=0.80,
    )
    cfg_eval = a6059.make_alt6059_strid_config(
        strid_andel=1.0, aktivera_knuff=False, mjx_impl=args.impl,
        naconmax=args.naconmax, njmax=args.njmax, rival_aktiv=True, rival_andel=0.80,
    )
    for _c in (cfg_train, cfg_eval):
        _c.w_slip = float(args.w_slip)
        _c.slip_thr = float(args.slip_thr)
        _c.w_skak = float(args.w_skak)
        _c.skak_v_ref = float(args.skak_v_ref)
    env = Alt6070TrexStridSlutEnv(map_doc, cfg_train, ref_ga_path=ref_ga)
    eval_env = Alt6070TrexStridSlutEnv(map_doc, cfg_eval, ref_ga_path=ref_ga)
    o_perm, o_sign, a_perm, a_sign = a6059.bygg_obs_spegel_karta_strid(env)

    print(
        f"[ALT 6070 TREX SLUTPASS] impl={getattr(env._mjx_model, 'impl', None)} "
        f"| nu={env.action_size} | obs={env.observation_size} | kake_stangd={env._kake_stangd:.4f} | nmocap={env.mj_model.nmocap}",
        flush=True,
    )

    make_networks = functools.partial(
        sym_p0.make_symmetric_ppo_networks,
        o_perm=o_perm, o_sign=o_sign, a_perm=a_perm, a_sign=a_sign,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )

    ws_p = args.warmstart_pkl if os.path.isabs(args.warmstart_pkl) else os.path.join(REPO_ROT, args.warmstart_pkl)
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
        print(f"ALT6070_TREX_TORRPROV_GRON | obs={env.observation_size} act={env.action_size} sym_err={sym_err:.2e}")
        return

    t0 = time.time()
    out_best = os.path.join(args.ut_mapp, "trex_alt6070_strid_best_params.pkl")
    out_last = os.path.join(args.ut_mapp, "trex_alt6070_strid_last_params.pkl")
    out_vald = os.path.join(args.ut_mapp, "trex_alt6070_strid_vald_grind_params.pkl")
    meta_path = os.path.join(args.ut_mapp, "trex_alt6070_strid_meta.json")
    snap_dir = os.path.join(args.ut_mapp, "snapshots_strid")
    os.makedirs(snap_dir, exist_ok=True)
    snap_paths = [("ckpt0", ws_p)]
    best_rew, best_step, hist, step_to_pkl, eval_cnt = [-1e9], [0], [], {}, [0]
    snap_evals = {3, 6, 9, 12}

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
        if eval_cnt[0] in snap_evals:
            snap_paths.append((f"snap_{eval_cnt[0]:02d}", sp_all))

    def progress(num_steps, metrics):
        step_i = int(num_steps)
        rew = float(metrics.get("eval/episode_reward", 0.0))
        elen = float(metrics.get("eval/avg_episode_length", 0.0))
        hist.append({"step": step_i, "tid_s": round(time.time() - t0, 1), "eval_reward": round(rew, 3), "avg_ep_len": round(elen, 1)})
        print(f"  [alt6070-trex] step={step_i:>10,d} ({time.time()-t0:5.0f}s) eval_rew={rew:+8.2f} ep_len={elen:6.1f}", flush=True)
        if rew >= best_rew[0] or not os.path.isfile(out_best):
            best_rew[0] = rew
            best_step[0] = step_i
            src = step_to_pkl.get(step_i, out_last)
            if os.path.isfile(src):
                shutil.copy2(src, out_best)
        json.dump(
            {
                "alt": "Alt 6070 Del 1 (T. rex strid slutpass 9146 kg)",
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
    for et, pkl_p in kandidater:
        if not os.path.isfile(pkl_p):
            continue
        inf = jax.jit(make_inf(pickle.load(open(pkl_p, "rb")), deterministic=True))
        res = utvardera_strid_alt6070(eval_env, inf, med_rival=False, dragkraft_n=0.0)
        res_riv = utvardera_strid_alt6070(eval_env, inf, med_rival=True, dragkraft_n=0.0)
        res_hk = utvardera_strid_alt6070(eval_env, inf, med_rival=True, dragkraft_n=1500.0)
        res["rival_prov"] = {k: res_riv[k] for k in ("gron", "n_ok", "n_uppratt", "n_knuff_uppratt", "glid_p90_snitt", "skak_rel_corr")}
        res["hallkraft_1500N_prov"] = {k: res_hk[k] for k in ("gron", "n_ok", "n_uppratt", "n_knuff_uppratt", "glid_p90_snitt")}
        utfall[et] = res
        avg_dist = float(np.mean([r["min_dist_m"] for r in res["prov"]]))
        avg_skak = float(np.mean([r["skak_p80_m_s"] for r in res["prov"]]))
        po = (
            int(res["gron"]),
            int(res_hk["n_uppratt"] >= 9),
            int(res_riv["n_uppratt"] >= 9),
            res["n_ok"],
            res_riv["n_ok"],
            res_hk["n_uppratt"],
            round(-0.5 * res["glid_p90_snitt"] - 0.5 * res_riv["glid_p90_snitt"] + 0.4 * res["skak_rel_corr"] - 0.5 * avg_dist, 4),
        )
        print(
            f"  [ALT6070 TREX {et:8s}] R0(gron={res['gron']} ok={res['n_ok']}/10 up={res['n_uppratt']}/10 "
            f"kn={res['n_knuff_uppratt']}/5 glid={res['glid_p90_snitt']:.3f} dist={avg_dist:.2f}m skak={avg_skak:.2f} corr={res['skak_rel_corr']:+.2f}) "
            f"| RIVAL(ok={res_riv['n_ok']}/10 up={res_riv['n_uppratt']}/10) "
            f"| DRAG1500N(ok={res_hk['n_ok']}/10 up={res_hk['n_uppratt']}/10)",
            flush=True,
        )
        if basta_po is None or po > basta_po:
            basta_po, basta_et, basta_p = po, et, pkl_p

    if basta_p:
        shutil.copy2(basta_p, out_vald)
    utfall["_vald_basta_grind"] = {"etikett": basta_et, "poang": list(basta_po or ())}
    json.dump(utfall, open(os.path.join(args.ut_mapp, "alt6070_trex_strid_eval.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"[ALT 6070 TREX VALD] {basta_et} -> {out_vald}", flush=True)


if __name__ == "__main__":
    main()
