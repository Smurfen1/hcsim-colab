#!/usr/bin/env python3
"""Alt 4964 (Rorelser): 500 Hz symmetrisk P0-förberedelse för Tyrannosaurus rex:
1) Alt4964TrexStridEnv (obs_dim=120, act_dim=33): fysiskt utfall, bett (0..40°),
   spegelsymmetrisk huvudskakning (skak_cmd i obs[119]) och 7-tons knuffparering.
2) Alt4964TrexResSigEnv (obs_dim=115, act_dim=33): resa sig upp från vila eller sidoläge
   (vänster och höger spegelsymmetriskt) till stadig balans redo för överlämning till Alt 4950.

Bygger direkt på Astras kompletta P0-grund (Alt 4855/4890/4902/4950):
- Tyrannosaurus_alt4855_p0.xml (500 Hz, explicit 3D-tröghet, exakt 0,000000 V/H-spegelsymmetri).
- Exakt speglingsekvivariant policy pi_sym(o) = 0.5 * (f(o) + S_a f(S_o o)) utan dödläge.
- Riktad marginalförstärkning (0 % klippning) + P0-A-styrning vid närmande + separerad kursbelöning.
- Förregistrerade maskingrinder (ALT4964_GRINDER) låsta FÖRE all Colab-träning (Regel 7 / Regel 16).
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.training.acme import running_statistics
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

import alt4759_art_miljo as am
import colab_trana_alt4858_trex_p0 as sym_p0
import pilot_playground_alt3716 as pp
from miljo_gemensam import (
    berakna_fas_frekvensskala,
    berakna_p0a_styrning,
    interpolera_q_ref,
)


# Förregistrerade maskingrinder för Alt 4964 (låsta FÖRE träning — ändras ej efteråt!)
ALT4964_GRINDER = {
    "strid": {
        "n_prov": 10,
        "tid_s": 20.0,
        "min_uppratt_av_10": 9,
        "max_nos_avstand_m": 0.65,
        "min_gap_rad": 0.45,          # >= 25,8° vid närmande
        "max_klamd_kake_rad": 0.12,   # <= 6,9° vid bett
        "min_skak_fart_m_s": 0.80,    # sidledes nosfart under bett
        "max_skak_asym_kvot": 0.15,   # V/H skaksymmetri
        "min_knuff_uppratt_av_5": 5,
        "max_stod_glid_p90_m_s": 0.14,
        "min_fot_z_m": -0.015,
        "max_gang_kake_rad": 0.02,    # stängd mun i gångläge (strid_lage=0)
    },
    "res_sig": {
        "tid_s": 10.0,
        "max_tid_upp_s": 6.0,
        "min_hall_uppratt_s": 3.5,
        "min_hoft_kvot": 0.90,
        "max_lutning_deg": 12.0,
        "min_vila_av_5": 5,
        "min_sida_v_av_4": 4,
        "min_sida_h_av_4": 4,
        "max_kake_rad": 0.03,
        "min_overlamning_gang_s": 5.0,
    },
}


def bygg_obs_spegel_karta_120(env: pp.DinoPlaygroundEnv) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exakt involutiv spegelkarta för Alt4964TrexStridEnv (obs_dim = 120):
    [0..114] : standard 115-dim DinoPlaygroundEnv
    [115]    : dx_nos / 5,0  -> tecken +1
    [116]    : dy_nos / 3,0  -> tecken -1 (vänster/höger byter tecken!)
    [117]    : dz_nos / 2,0  -> tecken +1
    [118]    : strid_lage    -> tecken +1
    [119]    : skak_cmd      -> tecken -1 (vänster/höger slit-skakning byter tecken -> 0 dödläge!)
    """
    nu = int(env.action_size)
    a_perm = np.array(env._spegel_act_perm, dtype=np.int32)
    a_sign = np.array(env._spegel_act_sign, dtype=np.float32)
    n_fot = len(env._foot_site_ids)

    o_perm: list[int] = []
    o_sign: list[float] = []
    # [0:3] grav, [3:6] linvel, [6:9] angvel
    o_perm.extend([0, 1, 2]); o_sign.extend([1.0, -1.0, 1.0])
    o_perm.extend([3, 4, 5]); o_sign.extend([1.0, -1.0, 1.0])
    o_perm.extend([6, 7, 8]); o_sign.extend([-1.0, 1.0, -1.0])
    # q_rel, qd, last_act
    base = 9
    for _ in range(3):
        o_perm.extend((base + a_perm).tolist())
        o_sign.extend(a_sign.tolist())
        base += nu
    # phase sin & cos
    p_fot = [1, 0] if n_fot == 2 else [1, 0, 3, 2]
    for _ in range(2):
        o_perm.extend([base + i for i in p_fot])
        o_sign.extend([1.0] * n_fot)
        base += n_fot
    # cmd_obs [v, yaw_err, wz]
    o_perm.extend([base, base + 1, base + 2])
    o_sign.extend([1.0, -1.0, -1.0])
    base += 3
    # strid_obs [dx, dy, dz, strid_lage, skak_cmd]
    o_perm.extend([base, base + 1, base + 2, base + 3, base + 4])
    o_sign.extend([1.0, -1.0, 1.0, 1.0, -1.0])

    o_perm_np = np.array(o_perm, dtype=np.int32)
    o_sign_np = np.array(o_sign, dtype=np.float32)
    assert len(o_perm_np) == 120, f"Förväntade 120 obs, fick {len(o_perm_np)}"

    rng = np.random.default_rng(4964)
    xo = rng.normal(size=(120,)).astype(np.float32)
    assert float(np.max(np.abs((xo[o_perm_np] * o_sign_np)[o_perm_np] * o_sign_np - xo))) < 1e-6
    xa = rng.normal(size=(nu,)).astype(np.float32)
    assert float(np.max(np.abs((xa[a_perm] * a_sign)[a_perm] * a_sign - xa))) < 1e-6
    return o_perm_np, o_sign_np, a_perm, a_sign


def utoka_params_115_till_120(params_115):
    """Förlustfri utökning av gröna 115-dim PPO-vikter (Alt 4890 ckpt0) till 120-dim stridspolicy.

    Vid strid_lage=0 och extra obs=[0,0,0,0,0] ger nätet exakt 0,00e+00 avvikelse mot Alt 4890 ckpt0.
    """
    assert len(params_115) == 3, f"Förväntade 3-tupel, fick len={len(params_115)}"
    norm_old, pol_old, val_old = params_115
    assert int(norm_old.mean.shape[0]) == 115, f"Förväntade obs_dim=115, fick {norm_old.mean.shape}"

    cnt = norm_old.count
    if hasattr(cnt, "hi") and hasattr(cnt, "lo"):
        count_f = float(np.float32(cnt.hi) * np.float32(2.0**32) + np.float32(cnt.lo))
    else:
        count_f = float(cnt)
    count_f = max(1.0, count_f)

    n_extra = 5
    pad0 = jp.zeros((n_extra,), dtype=jp.float32)
    pad1 = jp.ones((n_extra,), dtype=jp.float32)
    pad_var = jp.full((n_extra,), np.float32(count_f), dtype=jp.float32)

    norm_ny = running_statistics.RunningStatisticsState(
        count=norm_old.count,
        mean=jp.concatenate([jp.asarray(norm_old.mean, dtype=jp.float32), pad0], axis=0),
        summed_variance=jp.concatenate([jp.asarray(norm_old.summed_variance, dtype=jp.float32), pad_var], axis=0),
        std=jp.concatenate([jp.asarray(norm_old.std, dtype=jp.float32), pad1], axis=0),
        std_eps=norm_old.std_eps,
        mode=norm_old.mode,
    )

    def _pad_net(net_dict):
        out = copy.deepcopy(net_dict)
        k0 = jp.asarray(out["params"]["hidden_0"]["kernel"], dtype=jp.float32)
        assert k0.shape[0] == 115, f"Förväntade (115, H), fick {k0.shape}"
        zeros_rows = jp.zeros((n_extra, k0.shape[1]), dtype=jp.float32)
        out["params"]["hidden_0"]["kernel"] = jp.concatenate([k0, zeros_rows], axis=0)
        return out

    return (norm_ny, _pad_net(pol_old), _pad_net(val_old))


def nollstall_kake_utgang(params_120, kake_idx: int = 14):
    """Återställer käkens normaliserar-std (0,35 / 0,50) och nollställer käkens slutlager för mjuk stridsstart."""
    norm_p, pol_p, val_p = params_120
    pol_ny = copy.deepcopy(pol_p)
    h3 = pol_ny["params"]["hidden_3"]
    k3 = jp.asarray(h3["kernel"], dtype=jp.float32)
    b3 = jp.asarray(h3["bias"], dtype=jp.float32)
    nu = b3.shape[0] // 2
    k3 = k3.at[:, kake_idx].set(0.0).at[:, nu + kake_idx].set(0.0)
    b3 = b3.at[kake_idx].set(0.0).at[nu + kake_idx].set(0.5)
    h3["kernel"] = k3
    h3["bias"] = b3

    cnt = norm_p.count
    if hasattr(cnt, "hi") and hasattr(cnt, "lo"):
        count_f = float(np.float32(cnt.hi) * np.float32(2.0**32) + np.float32(cnt.lo))
    else:
        count_f = float(cnt)
    count_f = max(1.0, count_f)
    iq = 9 + kake_idx
    iqd = 9 + nu + kake_idx
    std_ny = jp.asarray(norm_p.std, dtype=jp.float32).at[iq].set(0.35).at[iqd].set(0.50)
    var_ny = (
        jp.asarray(norm_p.summed_variance, dtype=jp.float32)
        .at[iq].set(np.float32(count_f * 0.35 * 0.35))
        .at[iqd].set(np.float32(count_f * 0.50 * 0.50))
    )
    norm_ny = running_statistics.RunningStatisticsState(
        count=norm_p.count,
        mean=jp.asarray(norm_p.mean, dtype=jp.float32),
        summed_variance=var_ny,
        std=std_ny,
        std_eps=norm_p.std_eps,
        mode=norm_p.mode,
    )
    return (norm_ny, pol_ny, val_p)


def berakna_strid_kommand(
    mal_pos,
    p_nos,
    p_backen,
    mat,
    mod=jp,
):
    """Deterministisk, exakt spegelsymmetrisk närmandestyrning delad mellan JAX och NumPy/Rust.

    Alt 5202: mjuk kontinuerlig inbromsning ned till dist_nos=0,45 m (inga tvära fartklipp vid 0,85 m
    som fick fötterna att kana eller stannade för långt ifrån höga mål z=2,65 m).
    """
    d_nos_lok = mat.T @ (mal_pos - p_nos)
    dist_nos = mod.linalg.norm(mal_pos - p_nos)
    d_pel_lok = mat.T @ (mal_pos - p_backen)
    bearing = mod.arctan2(d_pel_lok[1], mod.maximum(0.5, d_pel_lok[0]))
    fram_avstand = d_nos_lok[0]
    fram_klippt = mod.maximum(0.0, fram_avstand - 0.15)
    dist_ramp = mod.clip((dist_nos - 0.45) / 1.40, 0.0, 1.0)
    v_cmd = mod.clip(0.85 * fram_klippt, 0.0, 1.75) * dist_ramp
    in_range = dist_nos <= 0.85
    wz_cmd = mod.where(
        in_range,
        mod.clip(0.55 * bearing, -0.22, 0.22),
        mod.clip(0.85 * bearing, -0.32, 0.32),
    )
    return v_cmd, wz_cmd, d_nos_lok, dist_nos


def berakna_bett_lutning_alt5202(q_kake, mod=jp):
    """Alt 5202: mjuk, helt platåfri bettstängningskurva från 0,70 rad (40°) ned till 0,00 rad.

    Ersätter gamla smala exp(-(q/0,10)^2) som gav 4,4e-19 (nollgradient) vid 0,65 rad.
    """
    kake_norm = mod.clip(q_kake / 0.70, 0.0, 1.0)
    return 0.45 * (1.0 - kake_norm) + 0.55 * mod.exp(-mod.square(q_kake / 0.14))


def make_alt4964_strid_config(
    sim_dt: float = 0.002,
    ctrl_dt: float = 0.02,
    strid_andel: float = 0.70,
    aktivera_knuff: bool = True,
) -> config_dict.ConfigDict:
    cfg = am.make_alt4759_art_config(
        ar_fyrbent=False,
        v_min=0.80,
        v_max=2.45,
        sim_dt=sim_dt,
        ctrl_dt=ctrl_dt,
        wz_max=0.35,
        cmd_v_norm=1.60,
        aktivera_knuff=aktivera_knuff,
        knuff_min=0.60,
        knuff_max=1.25,
    )
    cfg.strid_andel = float(strid_andel)
    cfg.episode_length = 1000
    sc = cfg.reward_config.scales
    sc.strid_sikta = 10.0
    sc.strid_gap = 10.0
    sc.strid_bett = 28.0
    sc.strid_skak = 24.0
    return cfg


class Alt4964TrexStridEnv(am.Alt4759ArtEnv):
    """Tyrannosaurus rex 500 Hz P0: utfall, bett, spegelsymmetrisk huvudskakning & 7-tons knuffparering."""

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
        self._kake_idx = act_namn.index("act_kake_pitch")

        # Alt 5202: behåll Alt 5147:s fungerande benskala (så varmstart från Alt 5147 last startar 10/10 upprätt
        # och 5/5 knuffparering vid steg 0!), men stärk posestöd + r_slip (14,0) + r_sink (10,0) mot fotglid.
        strid_scales = []
        strid_pose_w = []
        for n in act_namn:
            if n == "act_kake_pitch":
                strid_scales.append(0.35)
                strid_pose_w.append(0.0)
            elif n == "act_hals_topp_roll":
                strid_scales.append(0.20)
                strid_pose_w.append(0.0)
            elif n.startswith("act_hals_"):
                strid_scales.append(0.32)
                strid_pose_w.append(0.0)
            elif n == "act_huvud_roll":
                strid_scales.append(0.08)
                strid_pose_w.append(0.0)
            elif n.startswith("act_huvud_"):
                strid_scales.append(0.24)
                strid_pose_w.append(0.0)
            elif n.startswith("act_rygg_"):
                strid_scales.append(0.12)
                strid_pose_w.append(0.35)
            elif n.startswith("act_svans_"):
                strid_scales.append(0.16)
                strid_pose_w.append(0.25)
            elif "_fot_" in n and "_roll" in n:
                strid_scales.append(0.08)
                strid_pose_w.append(2.0)
            elif "_lar_" in n and "_roll" in n:
                strid_scales.append(0.16)
                strid_pose_w.append(1.8)
            elif n.startswith("act_bak_"):
                strid_scales.append(0.45)
                strid_pose_w.append(0.60)
            else:
                strid_scales.append(0.08)
                strid_pose_w.append(0.60)

        self._act_scale_strid = jp.array(strid_scales, dtype=jp.float32)
        self._pose_w_strid = jp.array(strid_pose_w, dtype=jp.float32)
        self._strid_andel = float(getattr(config, "strid_andel", 0.70))

    def _spawn_strid_mal(self, rng: jax.Array, p_nos: jax.Array, yaw: jax.Array):
        k1, k2, k3, k4, k5 = jax.random.split(rng, 5)
        dist_fram = jax.random.uniform(k1, (), minval=0.85, maxval=3.80)
        lat = jax.random.uniform(k2, (), minval=-1.60, maxval=1.60)
        # Höjd 1,30–2,85 m: Triceratops flank/hals, Edmontosaurus skuldra, rivaliserande T. rex huvud/nacke
        z_mal = jax.random.uniform(k3, (), minval=1.30, maxval=2.85)
        c, s = jp.cos(yaw), jp.sin(yaw)
        dx = c * dist_fram - s * lat
        dy = s * dist_fram + c * lat
        mal_pos = jp.array([p_nos[0] + dx, p_nos[1] + dy, z_mal], dtype=jp.float32)
        vx_m = jax.random.uniform(k4, (), minval=-0.25, maxval=0.35)
        vy_m = jax.random.uniform(k5, (), minval=-0.35, maxval=0.35)
        mal_vel = jp.array([c * vx_m - s * vy_m, s * vx_m + c * vy_m, 0.0], dtype=jp.float32)
        return mal_pos, mal_vel

    def _get_obs(self, data: mjx.Data, info: Dict[str, Any]) -> jax.Array:
        obs_115 = super()._get_obs(data, info)
        strid_lage = info.get("strid_lage", jp.float32(0.0))
        skak_cmd = info.get("skak_cmd", jp.float32(0.0))
        mat = data.xmat[self._backen_id].reshape(3, 3)
        p_nos = data.site_xpos[self._huvud_id]
        mal_pos = info.get("mal_pos", p_nos)
        d_nos_lok = mat.T @ (mal_pos - p_nos)
        dz_w = mal_pos[2] - p_nos[2]
        strid_obs_raw = jp.array(
            [
                jp.clip(d_nos_lok[0] / 5.0, -2.0, 2.0),
                jp.clip(d_nos_lok[1] / 3.0, -2.0, 2.0),
                jp.clip(dz_w / 2.0, -2.0, 2.0),
                strid_lage,
                skak_cmd,
            ],
            dtype=jp.float32,
        )
        strid_obs = jp.where(strid_lage > 0.5, strid_obs_raw, jp.zeros((5,), dtype=jp.float32))
        obs_120 = jp.concatenate([obs_115, strid_obs], axis=0)
        return jp.clip(jp.nan_to_num(obs_120, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k_mode, k_mal, k_dir = jax.random.split(rng, 4)
        state = super().reset(rng)
        strid_lage = (jax.random.uniform(k_mode, ()) < self._strid_andel).astype(jp.float32)
        mat = state.data.xmat[self._backen_id].reshape(3, 3)
        yaw0 = jp.arctan2(mat[1, 0], mat[0, 0])
        p_nos0 = state.data.site_xpos[self._huvud_id]
        p_backen0 = state.data.xpos[self._backen_id]
        mal_pos0, mal_vel0 = self._spawn_strid_mal(k_mal, p_nos0, yaw0)
        v_s, wz_s, _, _ = berakna_strid_kommand(mal_pos0, p_nos0, p_backen0, mat, jp)
        cmd_strid = jp.array([v_s, 0.0, wz_s], dtype=jp.float32)
        cmd0 = jp.where(strid_lage > 0.5, cmd_strid, state.info["command"])
        skak_tecken = jp.where(jax.random.uniform(k_dir, ()) < 0.5, jp.float32(1.0), jp.float32(-1.0))

        info = dict(state.info)
        info.update({
            "command": cmd0,
            "strid_lage": strid_lage,
            "mal_pos": mal_pos0,
            "mal_vel": mal_vel0,
            "prev_p_nos": p_nos0,
            "bett_tid": jp.float32(0.0),
            "skak_tecken": skak_tecken,
            "skak_cmd": jp.float32(0.0),
        })
        obs = self._get_obs(state.data, info)
        return state.replace(obs=obs, info=info)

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
        mal_pos_now = state.info["mal_pos"] + state.info["mal_vel"] * self.dt
        v_s, wz_s, _, _ = berakna_strid_kommand(mal_pos_now, p_nos0, p_backen0, mat0, jp)
        cmd = jp.where(ar_strid, jp.array([v_s, 0.0, wz_s], dtype=jp.float32), state.info["command"])

        fas_01 = ((state.info["phase"][0] + jp.pi) / (2.0 * jp.pi)) % 1.0
        target_yaw_prev = state.info.get("target_yaw", yaw0)
        yaw_err0 = jp.arctan2(jp.sin(yaw0 - target_yaw_prev), jp.cos(yaw0 - target_yaw_prev))

        # 1) P0-A-styrning som garanterar 0 % klippning och exakt symmetrisk svängning vid gång/närmande
        # Alt 5202: mjuk ramp i stridsläge så q_base inte hoppar diskontinuerligt när farten når 0 m/s!
        ramp_eff = jp.where(ar_strid, jp.clip((jp.abs(cmd[0]) - 0.06) / 0.28, 0.0, 1.0), jp.float32(1.0))
        q_base_raw = interpolera_q_ref(
            fas_01, self._q_ref_tab, self._q_ref_mean, self._orig_pose_jp, jp.abs(cmd[0]), self._ref_v, jp, ramp=ramp_eff
        )
        raw_p0a, q_base, center_p0a, _ = berakna_p0a_styrning(
            q_base=q_base_raw,
            grav_ff=self._q_grav_ff,
            act_filt=act_filt,
            act_scale=self._act_scale,
            lo=self._lowers,
            hi=self._uppers,
            fas_01=fas_01,
            wz_mal=cmd[2],
            yaw_err=jp.where(ar_strid, 0.0, yaw_err0),
            grav=grav0,
            v_mal=jp.abs(cmd[0]),
            p0a_idx=self._p0a_idx,
            xp=jp,
            ar_fyrbent=False,
        )

        # 2) I stridsläge: öppna käken (centrerad 0,35 ± 0,35 -> 0..40°) och ge riktad marginalförstärkning på nacke/huvud/rygg
        center_strid = center_p0a.at[self._kake_idx].set(0.35)
        center_strid = jp.clip(center_strid, self._lowers, self._uppers)
        gain_strid = jp.where(
            act_filt < 0.0,
            jp.minimum(self._act_scale_strid, 0.98 * (center_strid - self._lowers)),
            jp.minimum(self._act_scale_strid, 0.98 * (self._uppers - center_strid)),
        )
        raw_strid = center_strid + act_filt * gain_strid
        ctrl = jp.clip(jp.where(ar_strid, raw_strid, raw_p0a), self._lowers, self._uppers)

        # Realistisk 7-tons sidoknuff var 160:e steg
        rng, k_kp, k_kd, k_km, k_cmd, k_mal, k_sd = jax.random.split(state.info["rng"], 7)
        step_ny = state.info["step"] + 1
        data_in = state.data
        if self._aktivera_knuff:
            knuff_nu = ((step_ny % 160) == 80) & (jax.random.uniform(k_kp, ()) < 0.45)
            ang_k = jax.random.uniform(k_kd, (), minval=-jp.pi, maxval=jp.pi)
            mag_k = jax.random.uniform(k_km, (), minval=self._knuff_min, maxval=self._knuff_max)
            dv = jp.where(
                knuff_nu,
                jp.array([mag_k * jp.cos(ang_k), mag_k * jp.sin(ang_k)], dtype=jp.float32),
                jp.zeros((2,), dtype=jp.float32),
            )
            data_in = data_in.replace(qvel=data_in.qvel.at[0:2].add(dv))

        data = mjx_env.step(self._mjx_model, data_in, ctrl, self.n_substeps)

        mat = data.xmat[self._backen_id].reshape(3, 3)
        grav = mat[2, :]
        linvel = mat.T @ data.qvel[:3]
        angvel = data.qvel[3:6]
        yaw_now = jp.arctan2(mat[1, 0], mat[0, 0])
        target_yaw_step = jp.where(
            ar_strid,
            yaw_now,
            jp.arctan2(jp.sin(target_yaw_prev + cmd[2] * self.dt), jp.cos(target_yaw_prev + cmd[2] * self.dt)),
        )
        yaw_err = jp.arctan2(jp.sin(yaw_now - target_yaw_step), jp.cos(yaw_now - target_yaw_step))
        is_moving = jp.abs(cmd[0]) > 0.15

        # Fötter och kontakt
        p_spets = data.site_xpos[self._foot_site_ids]
        p_hal = data.site_xpos[self._foot_hal_ids]
        foot_z = jp.minimum(p_spets[:, 2], p_hal[:, 2])
        foot_xy = 0.5 * (p_spets[:, :2] + p_hal[:, :2])
        foot_v_xy = jp.linalg.norm(foot_xy - state.info["prev_foot_xy"], axis=-1) / self.dt
        contact = foot_z < self._contact_z
        first_contact = (state.info["feet_air_time"] > 0.0) & contact
        air_time = state.info["feet_air_time"] + self.dt
        flygfas = (~contact[0] & ~contact[1]).astype(jp.float32)

        # Positiva multiplikativa/additiva grundbelöningar (P0-B: separerad wz och heading!)
        sig_v = jp.maximum(0.20, 0.18 * jp.abs(cmd[0]))
        r_lin = jp.exp(-(jp.square(linvel[0] - cmd[0]) + 2.5 * jp.square(linvel[1])) / jp.square(sig_v))
        r_p_wz = jp.exp(-jp.square(angvel[2] - cmd[2]) / 0.04)
        r_p_heading = jp.where(
            (jp.abs(cmd[2]) < 0.05) & (~ar_strid),
            jp.exp(-jp.square(yaw_err) / 0.05),
            jp.float32(1.0),
        )
        r_ang = 0.70 * r_p_wz + 0.30 * r_p_heading

        slip_contact = foot_z < jp.maximum(0.025, 0.015 * self._hoft_m)
        r_slip = jp.exp(-jp.sum((foot_v_xy / 0.14 + jp.square(foot_v_xy / 0.14)) * slip_contact) * 1.2)
        r_sink = jp.exp(-jp.sum(jp.square(jp.maximum(0.0, -foot_z - 0.0015) / 0.0040)) * 2.5)
        r_orient = jp.exp(-(4.0 * jp.square(grav[0]) + 10.0 * jp.square(grav[1])))
        r_height = jp.exp(-8.0 * jp.square((data.xpos[self._backen_id, 2] - self._hoft_z_ref) / max(0.2, self._hoft_m)))

        p_nos = data.site_xpos[self._huvud_id]
        huv_z = p_nos[2]
        r_head = jp.where(
            ar_strid,
            jp.float32(1.0),
            jp.exp(-5.0 * jp.square((huv_z - self._huvud_z_ref) / max(0.2, self._hoft_m))),
        )
        pose_w_eff = jp.where(ar_strid, self._pose_w_strid, self._pose_w)
        r_pose = jp.exp(-2.5 * jp.mean(pose_w_eff * jp.square(data.qpos[7:] - q_base)))
        rate_w = jp.ones(self.action_size, dtype=jp.float32).at[self._kake_idx].set(jp.where(ar_strid, 0.0, 1.0))
        r_rate = jp.exp(-1.5 * jp.mean(rate_w * jp.square(act - state.info["last_act"])))

        # --- Alt 5202: Strids-, platåfri bettstängnings- och spegelsymmetrisk skakbelöning ---
        dist_nos = jp.linalg.norm(mal_pos_now - p_nos)
        q_kake = data.qpos[7 + self._kake_idx]
        i_bettzon = dist_nos <= 0.85
        klamd_kake = q_kake <= 0.16
        bett_nu = ar_strid & i_bettzon & klamd_kake

        r_strid_sikta = strid_lage * (0.55 * jp.exp(-dist_nos / 1.8) + 0.45 * jp.exp(-dist_nos / 0.45))
        r_strid_gap = jp.where(
            ar_strid & (~i_bettzon) & (dist_nos < 3.50),
            jp.exp(-jp.square((q_kake - 0.62) / 0.22)),
            jp.float32(0.0),
        )
        kake_stang = berakna_bett_lutning_alt5202(q_kake, jp)
        r_strid_bett = jp.where(
            ar_strid & i_bettzon,
            kake_stang * (0.40 + 0.60 * jp.exp(-jp.square(dist_nos / 0.60))),
            jp.float32(0.0),
        )
        # Riktad spegelsymmetrisk skakning: tänds mjukt redan under q_kake=0,28 rad och fullt under 0,12 rad
        v_nos_w = (p_nos - state.info["prev_p_nos"]) / self.dt
        v_nos_lat_signed = jp.dot(v_nos_w, mat[:, 1])
        skak_cmd_now = state.info["skak_cmd"]
        skak_match = jp.clip((v_nos_lat_signed * skak_cmd_now) / 1.40, 0.0, 1.0)
        bett_mjuk = jp.clip((0.28 - q_kake) / 0.16, 0.0, 1.0)
        r_strid_skak = jp.where(
            ar_strid & i_bettzon & (jp.abs(skak_cmd_now) > 0.20),
            bett_mjuk * skak_match * jp.exp(-jp.square(dist_nos / 0.60)),
            jp.float32(0.0),
        )

        # Uppdatera bettid och spegelsymmetrisk skak-signal (~1,3 Hz, växlar mjukt mellan +1 vänster och -1 höger)
        bett_tid_ny = jp.where(bett_nu, state.info["bett_tid"] + self.dt, state.info["bett_tid"])
        nytt_mal = ar_strid & (bett_tid_ny >= 2.2)
        mal_pos_spawn, mal_vel_spawn = self._spawn_strid_mal(k_mal, p_nos, yaw_now)
        mal_pos_ny = jp.where(nytt_mal, mal_pos_spawn, mal_pos_now)
        mal_vel_ny = jp.where(nytt_mal, mal_vel_spawn, state.info["mal_vel"])
        bett_tid_final = jp.where(nytt_mal, jp.float32(0.0), bett_tid_ny)
        skak_tecken_ny = jp.where(
            nytt_mal,
            jp.where(jax.random.uniform(k_sd, ()) < 0.5, jp.float32(1.0), jp.float32(-1.0)),
            state.info["skak_tecken"],
        )
        skak_cmd_ny = jp.where(
            ar_strid & i_bettzon,
            skak_tecken_ny * jp.sin(2.0 * jp.pi * 1.30 * bett_tid_final + 0.5 * jp.pi),
            jp.float32(0.0),
        )

        min_huv_kvot = jp.where(ar_strid, 0.25, 0.35)
        fallen = (
            (data.xpos[self._backen_id, 2] < 0.60 * self._hoft_z_ref)
            | (grav[2] < 0.65)
            | (huv_z < min_huv_kvot * self._huvud_z_ref)
            | jp.any(jp.isnan(data.qpos))
            | (jp.max(jp.abs(data.qvel)) > 80.0)
        )
        done = fallen.astype(jp.float32)

        sc = self._config.reward_config.scales
        base_rew = (
            2.0 * (1.0 - done)
            + 8.0 * r_lin
            + 8.0 * r_ang
            + 14.0 * r_slip
            + 10.0 * r_sink
            + 5.0 * r_orient
            + 3.0 * r_height
            + 2.0 * r_head
            + 2.5 * r_pose
            + 1.5 * r_rate
            - 6.0 * flygfas
            + float(sc.strid_sikta) * r_strid_sikta
            + float(sc.strid_gap) * r_strid_gap
            + float(sc.strid_bett) * r_strid_bett
            + float(sc.strid_skak) * r_strid_skak
        )
        reward = jp.where(jp.isnan(base_rew), -5.0, jp.clip(base_rew * self.dt - 5.0 * done, -5.0, 5.0))

        # P0-D: frekvensskala per aktuell fart; Alt 5202: håll fasen stilla vid stopp i strid (teleportera ej!)
        freq_scale = berakna_fas_frekvensskala(jp.abs(cmd[0]), self._ref_v, jp)
        freq = freq_scale / max(0.3, self._ref_cykel_s)
        phase_ny = jp.where(
            is_moving,
            jp.mod(state.info["phase"] + 2.0 * jp.pi * self.dt * freq + jp.pi, 2.0 * jp.pi) - jp.pi,
            jp.where(ar_strid, state.info["phase"], self._base_phase),
        )

        bytt_cmd = (~ar_strid) & ((step_ny % 250) == 0)
        cmd_ny = jp.where(bytt_cmd, self._sample_cmd(k_cmd), cmd)
        target_yaw_ny = jp.where(bytt_cmd, yaw_now, target_yaw_step)

        info_ny = dict(state.info)
        info_ny.update({
            "rng": rng,
            "step": step_ny,
            "command": cmd_ny,
            "target_yaw": target_yaw_ny,
            "last_act": act_filt,
            "phase": phase_ny,
            "feet_air_time": air_time * (~contact),
            "feet_stance_time": (state.info["feet_stance_time"] + self.dt) * contact,
            "last_contact": contact,
            "prev_foot_xy": foot_xy,
            "mal_pos": mal_pos_ny,
            "mal_vel": mal_vel_ny,
            "prev_p_nos": p_nos,
            "bett_tid": bett_tid_final,
            "skak_tecken": skak_tecken_ny,
            "skak_cmd": skak_cmd_ny,
        })
        obs = self._get_obs(data, info_ny)
        return state.replace(data=data, obs=obs, reward=reward, done=done, info=info_ny)


# ==============================================================================
# DEL 2: RESA SIG UPP FRÅN MARKEN (VILA / FALL -> STADIG BALANS, obs_dim = 115)
# ==============================================================================

def _euler_till_quat_jax(roll, pitch, yaw):
    cr, sr = jp.cos(0.5 * roll), jp.sin(0.5 * roll)
    cp, sp = jp.cos(0.5 * pitch), jp.sin(0.5 * pitch)
    cy, sy = jp.cos(0.5 * yaw), jp.sin(0.5 * yaw)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    q = jp.array([w, x, y, z], dtype=jp.float32)
    return q / jp.maximum(1e-8, jp.linalg.norm(q))


def make_alt4964_res_sig_config(
    sim_dt: float = 0.002,
    ctrl_dt: float = 0.02,
    svarighetsgrad: float = 1.0,
) -> config_dict.ConfigDict:
    cfg = am.make_alt4759_art_config(
        ar_fyrbent=False,
        v_min=0.0,
        v_max=0.0,
        sim_dt=sim_dt,
        ctrl_dt=ctrl_dt,
        wz_max=0.0,
        cmd_v_norm=1.60,
        aktivera_knuff=False,
    )
    cfg.svarighetsgrad = float(svarighetsgrad)
    cfg.episode_length = 500  # 10,0 s @ 50 Hz
    return cfg


class Alt4964TrexResSigEnv(am.Alt4759ArtEnv):
    """Tyrannosaurus rex 500 Hz P0: resa sig upp från hukande vila eller sidoläge (exakt 115-dim spegelsymmetri)."""

    def __init__(
        self,
        map_doc: dict,
        config: config_dict.ConfigDict,
        ref_ga_path: Optional[str] = None,
    ):
        super().__init__(map_doc, config, ref_ga_path=ref_ga_path, anvand_ref_residual=False)
        self._svarighetsgrad = float(getattr(config, "svarighetsgrad", 1.0))
        act_namn = [
            mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
            for i in range(self._mj_model.nu)
        ]
        self._kake_idx = act_namn.index("act_kake_pitch")
        # Fullt men säkert ledutslag så T. rex kan trycka ifrån med benen och svinga svansen som motvikt
        scales = []
        for n in act_namn:
            if n == "act_kake_pitch":
                scales.append(0.0)  # stängd mun när djuret reser sig
            elif n.startswith("act_bak_"):
                scales.append(0.75)
            elif n.startswith(("act_svans_", "act_rygg_", "act_hals_")):
                scales.append(0.45)
            else:
                scales.append(0.25)
        self._res_scale = jp.array(scales, dtype=jp.float32)

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k_lvl, k_side, k_r, k_p, k_q = jax.random.split(rng, 6)
        state = super().reset(rng)
        s = self._svarighetsgrad
        u = jax.random.uniform(k_lvl, ()) * s

        # Exakt spegelsymmetrisk sidlott (+1 vänster, -1 höger)
        side = jp.where(jax.random.uniform(k_side, ()) < 0.5, jp.float32(1.0), jp.float32(-1.0))

        # 3-stegs läroplan beroende på u in [0, 1]:
        # [0..0.35]: låg vila/hukande; [0.35..0.70]: kraftigt lutad; [0.70..1.0]: fullt sidoläge
        roll_mag = jp.where(
            u < 0.35,
            jax.random.uniform(k_r, (), minval=0.0, maxval=0.35),
            jp.where(
                u < 0.70,
                jax.random.uniform(k_r, (), minval=0.35, maxval=0.87),
                jax.random.uniform(k_r, (), minval=0.80, maxval=1.35),
            ),
        )
        roll = side * roll_mag
        pitch = jax.random.uniform(k_p, (), minval=-0.45, maxval=0.55) * jp.clip(0.3 + 0.7 * u, 0.0, 1.0)
        z_start = jp.where(
            u < 0.35,
            0.72 * self._hoft_z_ref,
            jp.where(u < 0.70, 0.56 * self._hoft_z_ref, 0.44 * self._hoft_z_ref),
        )

        qpos = state.data.qpos.copy()
        qpos = qpos.at[2].set(z_start)
        qpos = qpos.at[3:7].set(_euler_till_quat_jax(roll, pitch, jp.float32(0.0)))
        # Lätt böjda ben vid start, helt inom ledgränser
        q_noise = jax.random.uniform(k_q, (self.action_size,), minval=-0.25, maxval=0.25)
        q_j = jp.clip(self._orig_pose_jp + q_noise, self._lowers, self._uppers).at[self._kake_idx].set(0.0)
        qpos = qpos.at[7:].set(q_j)

        data = state.data.replace(qpos=qpos, qvel=jp.zeros_like(state.data.qvel))
        data = mjx.forward(self._mjx_model, data)

        # Lyft bäckenet om någon kroppsdel råkat hamna under z=0,02 m -> 0 markgenomstick vid start!
        min_z = jp.min(data.geom_xpos[1:, 2])
        dz_lift = jp.maximum(0.0, 0.05 - min_z)
        data = data.replace(qpos=data.qpos.at[2].add(dz_lift))
        data = mjx.forward(self._mjx_model, data)

        info = dict(state.info)
        info["command"] = jp.zeros((3,), dtype=jp.float32)
        info["last_act"] = jp.zeros((self.action_size,), dtype=jp.float32)
        obs = self._get_obs(data, info)
        return state.replace(data=data, obs=obs, info=info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        act = jp.clip(action, -1.0, 1.0)
        act_filt = 0.5 * act + 0.5 * state.info["last_act"]
        center = jp.clip(self._orig_pose_jp + self._q_grav_ff, self._lowers, self._uppers).at[self._kake_idx].set(0.0)
        gain = jp.where(
            act_filt < 0.0,
            jp.minimum(self._res_scale, 0.98 * (center - self._lowers)),
            jp.minimum(self._res_scale, 0.98 * (self._uppers - center)),
        ).at[self._kake_idx].set(0.0)
        ctrl = jp.clip(center + act_filt * gain, self._lowers, self._uppers)

        data = mjx_env.step(self._mjx_model, state.data, ctrl, self.n_substeps)

        mat = data.xmat[self._backen_id].reshape(3, 3)
        grav = mat[2, :]
        linvel = mat.T @ data.qvel[:3]
        angvel = data.qvel[3:6]
        z_pel = data.xpos[self._backen_id, 2]

        p_spets = data.site_xpos[self._foot_site_ids]
        p_hal = data.site_xpos[self._foot_hal_ids]
        foot_z = jp.minimum(p_spets[:, 2], p_hal[:, 2])
        contact = foot_z < self._contact_z
        bada_fotter = (contact[0] & contact[1]).astype(jp.float32)

        # Stadig uppstigningsbelöning (inga negativa trösklar, ren gradient från mark till upprätt!)
        r_z = jp.exp(-3.5 * jp.square((z_pel - self._hoft_z_ref) / max(0.2, self._hoft_m)))
        r_up = jp.clip(grav[2], 0.0, 1.0) ** 2 * jp.exp(-(3.0 * jp.square(grav[0]) + 6.0 * jp.square(grav[1])))
        uppe = ((z_pel >= 0.85 * self._hoft_z_ref) & (grav[2] >= 0.92)).astype(jp.float32)
        r_lugn = uppe * jp.exp(-2.0 * jp.sum(jp.square(linvel)) - 1.5 * jp.sum(jp.square(angvel)))
        r_pose = uppe * jp.exp(-2.0 * jp.mean(jp.square(data.qpos[7:] - self._orig_pose_jp)))
        r_rate = jp.exp(-1.2 * jp.mean(jp.square(act - state.info["last_act"])))

        raw = 10.0 * r_z + 10.0 * r_up + 3.0 * bada_fotter + 6.0 * r_lugn + 3.0 * r_pose + 1.5 * r_rate
        exploderad = jp.any(jp.isnan(data.qpos)) | (jp.max(jp.abs(data.qvel)) > 80.0)
        done = exploderad.astype(jp.float32)
        reward = jp.where(jp.isnan(raw), -5.0, jp.clip(raw * self.dt - 5.0 * done, -5.0, 5.0))

        info_ny = dict(state.info)
        info_ny.update({
            "step": state.info["step"] + 1,
            "last_act": act_filt,
            "last_contact": contact,
        })
        obs = self._get_obs(data, info_ny)
        return state.replace(data=data, obs=obs, reward=reward, done=done, info=info_ny)
