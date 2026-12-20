#!/usr/bin/env python3
"""Alt 6059 (Rorelser): 500 Hz symmetrisk P0-strid, bett-håll-skak, rival-kontakt & resa sig
på den nya låsta 9 146 kg Tyrannosaurus rex-kroppen (fysik.json sha256 84fdc925..., nu=47).

Åtgärdar samtliga tre fällor från Astra 6.3:s granskning (2026-12-20 22:04):
  1. Käken: stängt läge är lo[kake_idx] = -0,279253 rad (-16,0°), ej 0 rad.
     All styrning, belöning, observation och grind använder gap = q_kake - kake_stangd (>= 0).
     Klämtröskel gap <= 0,12 rad motsvarar q_kake <= -0,159253 rad.
  2. Resa sig: samtliga startlägen (både i träning och i MuJoCo C-utvärdering) lyfts med
     kapselns verkliga underkant (z_c - |r_zz|*hl - rad) över alla kroppskapslar inkl.
     full huvudradie 0,4047 m -> 0 markgenomstick vid start.
  3. Stridsöverföring: ren 157->172 förlustfri varmstart på 47-lederskroppen (kake_idx=40),
     ytmätt rival-kontakt med låst huvudradie 0,4047 m och separat hållkraftsprov (1500 N drag).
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
import pilot_playground_alt3716 as pp
from miljo_gemensam import (
    berakna_fas_frekvensskala,
    berakna_p0a_styrning,
    interpolera_q_ref,
)

# Förregistrerade maskingrinder för Alt 6059 (låsta FÖRE träning — Regel 7 / Regel 16)
ALT6059_GRINDER = {
    "strid": {
        "n_prov": 10,
        "tid_s": 20.0,
        "min_uppratt_av_10": 9,
        "max_nos_avstand_m": 0.65,
        "min_gap_rad": 0.45,          # >= 25,8° öppning från stängt läge (-16°)
        "max_klamd_gap_rad": 0.12,    # <= 6,9° från stängt läge (q_kake <= -0,159 rad)
        "min_skak_fart_m_s": 0.80,    # sidledes nosfart under bett
        "max_skak_asym_kvot": 0.15,   # V/H skaksymmetri
        "min_knuff_uppratt_av_5": 5,
        "max_stod_glid_p90_m_s": 0.14,
        "min_fot_z_m": -0.015,
        "min_hallkraft_uppratt_av_10": 9,
    },
    "res_sig": {
        "tid_s": 10.0,
        "max_tid_upp_s": 6.5,
        "min_hall_uppratt_s": 3.0,
        "min_hoft_kvot": 0.88,
        "max_lutning_deg": 14.0,
        "min_vila_av_5": 5,
        "min_sida_v_av_4": 4,
        "min_sida_h_av_4": 4,
        "max_kake_gap_rad": 0.06,
    },
}

STRID_EXTRA_OBS = 15
RIVAL_HUVUD_RADIE_M = 0.4047  # Exakt låst huvudradie från 84fdc925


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


def _seg_seg_dist_sq(p1, q1, p2, q2, xp):
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = xp.dot(d1, d1)
    e = xp.dot(d2, d2)
    f = xp.dot(d2, r)
    c = xp.dot(d1, r)
    b = xp.dot(d1, d2)
    denom = xp.maximum(a * e - b * b, 1e-10)
    s = xp.clip((b * f - c * e) / denom, 0.0, 1.0)
    t_raw = (b * s + f) / xp.maximum(e, 1e-10)
    t = xp.clip(t_raw, 0.0, 1.0)
    s = xp.where(
        t_raw < 0.0,
        xp.clip(-c / xp.maximum(a, 1e-10), 0.0, 1.0),
        xp.where(t_raw > 1.0, xp.clip((b - c) / xp.maximum(a, 1e-10), 0.0, 1.0), s),
    )
    diff = (p1 + s * d1) - (p2 + t * d2)
    return xp.dot(diff, diff)


def berakna_ben_kapsel_gap(geom_xpos, geom_xmat, geom_size, v_ids, h_ids, xp=jp):
    """Minsta yta-till-yta kapselavstånd mellan vänster och höger skank/fot (< 0 = överlapp)."""
    gaps = []
    for vi in v_ids:
        c1 = geom_xpos[vi]
        ax1 = geom_xmat[vi].reshape(3, 3)[:, 2]
        hl1 = geom_size[vi, 1]
        r1 = geom_size[vi, 0]
        p1, q1 = c1 - hl1 * ax1, c1 + hl1 * ax1
        for hi in h_ids:
            c2 = geom_xpos[hi]
            ax2 = geom_xmat[hi].reshape(3, 3)[:, 2]
            hl2 = geom_size[hi, 1]
            r2 = geom_size[hi, 0]
            p2, q2 = c2 - hl2 * ax2, c2 + hl2 * ax2
            d2 = _seg_seg_dist_sq(p1, q1, p2, q2, xp)
            gaps.append(xp.sqrt(xp.maximum(d2, 0.0)) - (r1 + r2))
    return xp.min(xp.stack(gaps))


def bygg_obs_spegel_karta_strid(env: pp.DinoPlaygroundEnv) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exakt involutiv spegelkarta för Alt6059TrexStridEnv (obs_dim = obs_gang + 15 = 172 för nu=47)."""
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

    # 15 stridskanaler:
    # [0] dx_nos/5 (+1), [1] dy_nos/3 (-1), [2] dz_w/2 (+1), [3] strid_lage (+1), [4] skak_cmd (-1),
    # [5] dist/3.5 (+1), [6] i_bettzon (+1), [7] (0.85-dist)/0.35 (+1), [8] gap/0.70 (+1),
    # [9] bett_tid/2.2 (+1), [10] grepp (+1), [11] v_rel_x (+1), [12] v_rel_y (-1), [13] v_rel_z (+1), [14] skak_quad (-1)
    extra_signs = [
        1.0, -1.0, 1.0, 1.0, -1.0,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0,
    ]
    for k, sg in enumerate(extra_signs):
        o_perm.append(base + k)
        o_sign.append(sg)
    base += len(extra_signs)

    o_perm_np = np.array(o_perm, dtype=np.int32)
    o_sign_np = np.array(o_sign, dtype=np.float32)
    expected = 9 + 3 * nu + 2 * n_fot + 3 + STRID_EXTRA_OBS
    assert len(o_perm_np) == expected, f"Förväntade {expected} obs, fick {len(o_perm_np)}"

    rng = np.random.default_rng(6059)
    xo = rng.normal(size=(expected,)).astype(np.float32)
    assert float(np.max(np.abs((xo[o_perm_np] * o_sign_np)[o_perm_np] * o_sign_np - xo))) < 1e-6
    xa = rng.normal(size=(nu,)).astype(np.float32)
    assert float(np.max(np.abs((xa[a_perm] * a_sign)[a_perm] * a_sign - xa))) < 1e-6
    return o_perm_np, o_sign_np, a_perm, a_sign


def utoka_params_gang_till_strid(params_in, target_obs_dim: int, kake_idx: int):
    """Förlustfri utökning (t.ex. 157->172) från Alt 6058/6042 gångpolicy till Alt 6059 stridspolicy.

    Bevarar exakt statistik på befintliga kanaler (0,00e+00 avvikelse för kroppsleder vid steg 0),
    ger nya stridskanaler (mean=0, std=1) och nollställer käkens utgångshuvud (kake_idx=40).
    """
    assert len(params_in) == 3, f"Förväntade 3-tupel, fick len={len(params_in)}"
    norm_old, pol_old, val_old = params_in
    obs_in = int(norm_old.mean.shape[0])
    n_extra = target_obs_dim - obs_in
    assert n_extra in (0, STRID_EXTRA_OBS), f"Oväntad obs-skillnad: in={obs_in} target={target_obs_dim}"

    if n_extra == 0:
        return copy.deepcopy(params_in)

    cnt = norm_old.count
    if hasattr(cnt, "hi") and hasattr(cnt, "lo"):
        count_f = float(np.float32(cnt.hi) * np.float32(2.0**32) + np.float32(cnt.lo))
    else:
        count_f = float(cnt)
    count_f = max(1.0, count_f)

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
        assert k0.shape[0] == obs_in
        zeros_rows = jp.zeros((n_extra, k0.shape[1]), dtype=jp.float32)
        out["params"]["hidden_0"]["kernel"] = jp.concatenate([k0, zeros_rows], axis=0)
        return out

    pol_ny = _pad_net(pol_old)
    val_ny = _pad_net(val_old)

    # Nollställ käkens slutlager (kake_idx=40) så käkens ±0,035 rad residual startar neutralt
    last_key = sorted(pol_ny["params"].keys())[-1]
    hl = pol_ny["params"][last_key]
    kl = jp.asarray(hl["kernel"], dtype=jp.float32)
    bl = jp.asarray(hl["bias"], dtype=jp.float32)
    nu = bl.shape[0] // 2
    kl = kl.at[:, kake_idx].set(0.0).at[:, nu + kake_idx].set(0.0)
    bl = bl.at[kake_idx].set(0.0).at[nu + kake_idx].set(-0.3)
    hl["kernel"] = kl
    hl["bias"] = bl

    # Återställ käkens q/qd-normaliserar-std så öppen käke (gap=0,60) inte ger z-chock
    iq = 9 + kake_idx
    iqd = 9 + nu + kake_idx
    std_ny = jp.asarray(norm_ny.std, dtype=jp.float32).at[iq].set(0.35).at[iqd].set(0.50)
    var_ny = (
        jp.asarray(norm_ny.summed_variance, dtype=jp.float32)
        .at[iq].set(np.float32(count_f * 0.35 * 0.35))
        .at[iqd].set(np.float32(count_f * 0.50 * 0.50))
    )
    norm_ny = running_statistics.RunningStatisticsState(
        count=norm_ny.count,
        mean=norm_ny.mean,
        summed_variance=var_ny,
        std=std_ny,
        std_eps=norm_ny.std_eps,
        mode=norm_ny.mode,
    )
    return (norm_ny, pol_ny, val_ny)


def berakna_strid_kommand(mal_pos, p_nos, p_backen, mat, mod=jp):
    """Deterministisk, exakt spegelsymmetrisk närmandestyrning delad mellan JAX och NumPy/Rust."""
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


def berakna_strid_obs_alt6059(
    grav,
    linvel,
    angvel,
    qpos_j,
    default_pose,
    qvel_j,
    last_act,
    phase,
    cmd,
    cmd_v_norm: float,
    d_nos_lok,
    dz_w,
    strid_lage,
    skak_cmd,
    dist_nos,
    gap_kake,
    bett_tid,
    grepp_aktivt,
    v_rel_lok,
    skak_quad,
    xp=jp,
):
    """Delad exakt 172-dim observationsbyggare för MJX (JAX) och MuJoCo C (NumPy).
    Använder gap_kake = q_kake - kake_stangd (>= 0) i stället för rå q_kake (Astra Fälla 1).
    """
    q_rel = qpos_j - default_pose
    qd = qvel_j * 0.2
    phase_obs = xp.concatenate([xp.sin(phase), xp.cos(phase)])
    v_norm = xp.clip(cmd[0] / max(0.3, float(cmd_v_norm)), -1.5, 1.5)
    cmd_obs = xp.array([v_norm, 0.0, xp.clip(cmd[2] / 0.5, -1.5, 1.5)], dtype=xp.float32)
    strid_obs = xp.array([
        xp.clip(d_nos_lok[0] / 5.0, -2.0, 2.0),
        xp.clip(d_nos_lok[1] / 3.0, -2.0, 2.0),
        xp.clip(dz_w / 2.0, -2.0, 2.0),
        strid_lage,
        skak_cmd,
        xp.clip(dist_nos / 3.5, 0.0, 2.0),
        xp.where(dist_nos <= 0.85, 1.0, 0.0),
        xp.clip((0.85 - dist_nos) / 0.35, -1.0, 1.0),
        xp.clip(gap_kake / 0.70, 0.0, 1.0),
        xp.clip(bett_tid / 2.2, 0.0, 1.0),
        grepp_aktivt,
        xp.clip(v_rel_lok[0] / 2.0, -2.0, 2.0),
        xp.clip(v_rel_lok[1] / 2.0, -2.0, 2.0),
        xp.clip(v_rel_lok[2] / 2.0, -2.0, 2.0),
        skak_quad,
    ], dtype=xp.float32)
    return xp.clip(
        xp.concatenate([
            grav, linvel * 0.5, angvel * 0.25, q_rel, qd, last_act, phase_obs, cmd_obs, strid_obs
        ]).astype(xp.float32),
        -10.0,
        10.0,
    )


def berakna_strid_styrning_alt6059(
    fas_01,
    q_ref_tab,
    q_ref_mean,
    orig_pose,
    grav_ff,
    act_filt,
    act_scale_g,
    act_scale_s,
    lo,
    hi,
    v_cmd,
    wz_cmd,
    grav,
    ref_v: float,
    p0a_idx: dict,
    kake_idx: int,
    kake_stangd: float,
    hals_bas_pitch_idx: int,
    arm_act_ids,
    dist_nos,
    grepp_aktivt,
    xp=jp,
):
    """Alt 6059 stridsstyrning på låst 9 146 kg T. rex:
    - Kontinuerlig övergång stå <-> gå utan fart-hopp.
    - Astra Fälla 1: fysisk hybridkäke räknad från kake_stangd (-0,279253 rad):
      öppnar till gap=0,60 rad (+18,4°) vid närmande och klämmer till gap=0,025 rad (-14,6°) vid bett.
    - Lugna armar (0,050 rad) på avstånd > 1,30 m, mjuk övergång till fria armar (act_scale_s) i närkamp/grepp.
    - Astra Alt 6058 halsbas-lyft -0,040 rad i gångbasen.
    """
    v_abs = xp.abs(v_cmd)
    u_w = xp.clip((v_abs - 0.12) / 0.30, 0.0, 1.0)
    w_w = u_w * u_w * (3.0 - 2.0 * u_w)

    # Lugna armar på avstånd (>1,30 m), fria armar i närkamp (<=0,90 m) eller under grepp
    u_arm = xp.clip((dist_nos - 0.90) / 0.40, 0.0, 1.0)
    lugn_arm = (u_arm * u_arm * (3.0 - 2.0 * u_arm)) * (1.0 - grepp_aktivt)
    scale_eff = act_scale_s
    if len(arm_act_ids) > 0:
        if hasattr(scale_eff, "at"):
            idx_a = jp.asarray(arm_act_ids, dtype=jp.int32)
            scale_eff = scale_eff.at[idx_a].set(
                scale_eff[idx_a] + lugn_arm * (jp.minimum(scale_eff[idx_a], 0.050) - scale_eff[idx_a])
            )
        else:
            scale_eff = np.asarray(scale_eff, dtype=np.float64).copy()
            idx_a = np.asarray(arm_act_ids, dtype=np.int32)
            scale_eff[idx_a] = scale_eff[idx_a] + float(lugn_arm) * (
                np.minimum(scale_eff[idx_a], 0.050) - scale_eff[idx_a]
            )

    # Stående centrum (v=0) med kake stängd
    center_stand = xp.clip(orig_pose + grav_ff, lo, hi)
    if hasattr(center_stand, "at"):
        center_stand = center_stand.at[kake_idx].set(kake_stangd)
    else:
        center_stand = center_stand.copy()
        center_stand[kake_idx] = kake_stangd

    # Gångcentrum med Astras -0,040 rad halsbas-lyft
    v_walk = xp.maximum(0.35, v_abs)
    q_walk = interpolera_q_ref(fas_01, q_ref_tab, q_ref_mean, orig_pose, v_walk, ref_v, xp, ramp=1.0)
    if hals_bas_pitch_idx >= 0:
        if hasattr(q_walk, "at"):
            q_walk = q_walk.at[hals_bas_pitch_idx].add(-0.040)
        else:
            q_walk = q_walk.copy()
            q_walk[hals_bas_pitch_idx] -= 0.040

    _, _, center_walk, _ = berakna_p0a_styrning(
        q_base=q_walk,
        grav_ff=grav_ff,
        act_filt=act_filt,
        act_scale=act_scale_g,
        lo=lo,
        hi=hi,
        fas_01=fas_01,
        wz_mal=wz_cmd,
        yaw_err=0.0,
        grav=grav,
        v_mal=v_walk,
        p0a_idx=p0a_idx,
        xp=xp,
        ar_fyrbent=False,
    )
    center_s = xp.clip((1.0 - w_w) * center_stand + w_w * center_walk, lo, hi)
    gain_s = xp.where(
        act_filt < 0.0,
        xp.minimum(scale_eff, 0.98 * (center_s - lo)),
        xp.minimum(scale_eff, 0.98 * (hi - center_s)),
    )
    ctrl = xp.clip(center_s + act_filt * gain_s, lo, hi)

    # Astra Fälla 1: hybridkäke räknad från kake_stangd (-0,279253 rad)
    u_k = xp.clip((1.05 - dist_nos) / 0.30, 0.0, 1.0)
    u_k = u_k * u_k * (3.0 - 2.0 * u_k)
    gap_target = (1.0 - u_k) * 0.60 + u_k * 0.025
    gap_target = xp.where(grepp_aktivt > 0.5, 0.025, gap_target)
    q_kake_target = kake_stangd + gap_target
    ctrl_kake = xp.clip(q_kake_target + 0.035 * act_filt[kake_idx], lo[kake_idx], hi[kake_idx])
    if hasattr(ctrl, "at"):
        ctrl = ctrl.at[kake_idx].set(ctrl_kake)
    else:
        ctrl = ctrl.copy()
        ctrl[kake_idx] = float(ctrl_kake)
    return ctrl, w_w, (1.0 - w_w) * orig_pose + w_w * q_walk


def make_alt6059_strid_config(
    sim_dt: float = 0.002,
    ctrl_dt: float = 0.02,
    strid_andel: float = 1.0,
    aktivera_knuff: bool = True,
    mjx_impl: str = "warp",
    naconmax: int = 32768,
    njmax: int = 200,
    rival_aktiv: bool = True,
    rival_andel: float = 0.80,
) -> config_dict.ConfigDict:
    cfg = am.make_alt4759_art_config(
        ar_fyrbent=False,
        v_min=0.80,
        v_max=2.45,
        sim_dt=sim_dt,
        ctrl_dt=ctrl_dt,
        wz_max=0.35,
        cmd_v_norm=2.25,
        aktivera_knuff=aktivera_knuff,
        knuff_min=0.60,
        knuff_max=1.25,
        mjx_impl=mjx_impl,
        naconmax=naconmax,
        njmax=njmax,
    )
    cfg.strid_andel = float(strid_andel)
    cfg.rival_aktiv = bool(rival_aktiv)
    cfg.rival_andel = float(rival_andel)
    cfg.episode_length = 1000
    sc = cfg.reward_config.scales
    sc.strid_sikta = 10.0
    sc.strid_gap = 2.5
    sc.strid_bett = 14.0
    sc.strid_grepp = 10.0
    sc.strid_skak = 16.0
    return cfg


class Alt6059TrexStridEnv(am.Alt4759ArtEnv):
    """Tyrannosaurus rex (låst 9 146 kg, nu=47) 500 Hz strid, bett-håll-skak & rival-kontakt."""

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
        self._kake_stangd = float(self._lowers[self._kake_idx])
        self._hals_bas_pitch_idx = act_namn.index("act_hals_bas_pitch") if "act_hals_bas_pitch" in act_namn else -1
        self._arm_act_ids_list = [i for i, n in enumerate(act_namn) if n.startswith("act_arm_")]
        self._har_rival_mocap = bool(self._mj_model.nmocap > 0)
        self._rival_aktiv_cfg = bool(getattr(config, "rival_aktiv", True)) and self._har_rival_mocap
        self._rival_andel = float(getattr(config, "rival_andel", 0.80))
        self._c_eval_contact_z = float(max(0.0035, 0.003 * self._hoft_m))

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
            elif n.startswith("act_arm_"):
                strid_scales.append(0.32)
                strid_pose_w.append(0.20)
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
        self._strid_andel = float(getattr(config, "strid_andel", 1.0))

    @property
    def observation_size(self) -> int:
        return 9 + 3 * int(self.action_size) + 2 * len(self._foot_site_ids) + 3 + STRID_EXTRA_OBS

    def _berakna_rival_mocap(self, mal_pos: jax.Array, p_nos: jax.Array, rival_aktiv: jax.Array, rival_yaw_off: jax.Array):
        dxy = mal_pos[:2] - p_nos[:2]
        u = dxy / jp.sqrt(dxy[0] * dxy[0] + dxy[1] * dxy[1] + 1e-6)
        pos_on = jp.array([
            mal_pos[0] + RIVAL_HUVUD_RADIE_M * u[0],
            mal_pos[1] + RIVAL_HUVUD_RADIE_M * u[1],
            mal_pos[2],
        ], dtype=jp.float32)
        yaw_r = jp.arctan2(u[1], u[0]) + rival_yaw_off
        quat_on = jp.array([jp.cos(0.5 * yaw_r), 0.0, 0.0, jp.sin(0.5 * yaw_r)], dtype=jp.float32)
        pos_off = jp.array([500.0, 0.0, 5.0], dtype=jp.float32)
        quat_off = jp.array([1.0, 0.0, 0.0, 0.0], dtype=jp.float32)
        ar_pa = rival_aktiv > 0.5
        return jp.where(ar_pa, pos_on, pos_off), jp.where(ar_pa, quat_on, quat_off)

    def _spawn_strid_mal(self, rng: jax.Array, p_nos: jax.Array, yaw: jax.Array):
        k0, k1, k2, k3, k4, k5, k6 = jax.random.split(rng, 7)
        u_typ = jax.random.uniform(k0, ())
        ar_nara = u_typ < 0.35
        ar_rorlig = u_typ >= 0.70
        dist_fram = jp.where(
            ar_nara,
            jax.random.uniform(k1, (), minval=0.45, maxval=1.15),
            jax.random.uniform(k1, (), minval=1.40, maxval=3.50),
        )
        lat = jp.where(
            ar_nara,
            jax.random.uniform(k2, (), minval=-0.45, maxval=0.45),
            jax.random.uniform(k2, (), minval=-1.35, maxval=1.35),
        )
        z_mal = jax.random.uniform(k3, (), minval=1.45, maxval=2.75)
        c, s = jp.cos(yaw), jp.sin(yaw)
        dx = c * dist_fram - s * lat
        dy = s * dist_fram + c * lat
        mal_pos = jp.array([p_nos[0] + dx, p_nos[1] + dy, z_mal], dtype=jp.float32)
        vx_m = jp.where(ar_rorlig, jax.random.uniform(k4, (), minval=-0.20, maxval=0.25), jp.float32(0.0))
        vy_m = jp.where(ar_rorlig, jax.random.uniform(k5, (), minval=-0.25, maxval=0.25), jp.float32(0.0))
        mal_vel = jp.array([c * vx_m - s * vy_m, s * vx_m + c * vy_m, 0.0], dtype=jp.float32)
        rival_yaw_off = jax.random.uniform(k6, (), minval=-0.45, maxval=0.45)
        return mal_pos, mal_vel, rival_yaw_off

    def _get_obs(self, data: mjx.Data, info: Dict[str, Any]) -> jax.Array:
        mat = data.xmat[self._backen_id].reshape(3, 3)
        grav = mat[2, :]
        linvel = mat.T @ data.qvel[:3]
        angvel = data.qvel[3:6]
        p_nos = data.site_xpos[self._huvud_id]
        mal_pos = info.get("mal_pos", p_nos)
        mal_vel = info.get("mal_vel", jp.zeros((3,), dtype=jp.float32))
        prev_p_nos = info.get("prev_p_nos", p_nos)
        v_nos_w = (p_nos - prev_p_nos) / self.dt
        v_rel_lok = mat.T @ (mal_vel - v_nos_w)
        d_nos_lok = mat.T @ (mal_pos - p_nos)
        dz_w = mal_pos[2] - p_nos[2]
        dist_nos = jp.linalg.norm(mal_pos - p_nos)
        gap_kake = jp.maximum(0.0, data.qpos[7 + self._kake_idx] - self._kake_stangd)
        return berakna_strid_obs_alt6059(
            grav=grav,
            linvel=linvel,
            angvel=angvel,
            qpos_j=data.qpos[7:],
            default_pose=self._default_pose,
            qvel_j=data.qvel[6:],
            last_act=info["last_act"],
            phase=info["phase"],
            cmd=info["command"],
            cmd_v_norm=float(getattr(self, "_cmd_v_norm", getattr(self._config, "cmd_v_norm", 2.25))),
            d_nos_lok=d_nos_lok,
            dz_w=dz_w,
            strid_lage=info.get("strid_lage", jp.float32(1.0)),
            skak_cmd=info.get("skak_cmd", jp.float32(0.0)),
            dist_nos=dist_nos,
            gap_kake=gap_kake,
            bett_tid=info.get("bett_tid", jp.float32(0.0)),
            grepp_aktivt=info.get("grepp_aktivt", jp.float32(0.0)),
            v_rel_lok=v_rel_lok,
            skak_quad=info.get("skak_quad", jp.float32(0.0)),
            xp=jp,
        )

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k_mode, k_mal, k_dir, k_still, k_riv = jax.random.split(rng, 6)
        state = super().reset(rng)
        ar_still = jax.random.uniform(k_still, ()) < 0.50
        qpos0 = jp.where(ar_still, self._init_q, state.data.qpos)
        qvel0 = jp.where(ar_still, jp.zeros_like(state.data.qvel), state.data.qvel)
        data0 = state.data.replace(qpos=qpos0, qvel=qvel0)
        data0 = mjx.forward(self._mjx_model, data0)

        strid_lage = (jax.random.uniform(k_mode, ()) < self._strid_andel).astype(jp.float32)
        mat = data0.xmat[self._backen_id].reshape(3, 3)
        yaw0 = jp.arctan2(mat[1, 0], mat[0, 0])
        p_nos0 = data0.site_xpos[self._huvud_id]
        p_backen0 = data0.xpos[self._backen_id]
        mal_pos0, mal_vel0, ryaw0 = self._spawn_strid_mal(k_mal, p_nos0, yaw0)
        rival_aktiv0 = (
            (jax.random.uniform(k_riv, ()) < self._rival_andel).astype(jp.float32) * strid_lage
            if self._rival_aktiv_cfg
            else jp.float32(0.0)
        )
        if self._har_rival_mocap:
            mpos0, mquat0 = self._berakna_rival_mocap(mal_pos0, p_nos0, rival_aktiv0, ryaw0)
            data0 = data0.replace(mocap_pos=mpos0[None, :], mocap_quat=mquat0[None, :])
            data0 = mjx.forward(self._mjx_model, data0)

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
            "rival_aktiv": rival_aktiv0,
            "rival_yaw_off": ryaw0,
            "krock_utlost": jp.float32(0.0),
            "prev_p_nos": p_nos0,
            "bett_tid": jp.float32(0.0),
            "grepp_aktivt": jp.float32(0.0),
            "grepp_steg": jp.int32(0),
            "utanfor_steg": jp.int32(0),
            "gap_visat": jp.float32(0.0),
            "skak_tecken": skak_tecken,
            "skak_cmd": jp.float32(0.0),
            "skak_quad": jp.float32(0.0),
            "phase": jp.where(ar_still, self._base_phase, state.info["phase"]),
            "prev_foot_xy": 0.5 * (data0.site_xpos[self._foot_site_ids, :2] + data0.site_xpos[self._foot_hal_ids, :2]),
        })
        obs = self._get_obs(data0, info)
        return state.replace(data=data0, obs=obs, info=info)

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
        v_s0, wz_s0, _, dist_nos0 = berakna_strid_kommand(mal_pos_now, p_nos0, p_backen0, mat0, jp)
        cmd0 = jp.where(ar_strid, jp.array([v_s0, 0.0, wz_s0], dtype=jp.float32), state.info["command"])

        fas_01 = ((state.info["phase"][0] + jp.pi) / (2.0 * jp.pi)) % 1.0
        target_yaw_prev = state.info.get("target_yaw", yaw0)
        yaw_err0 = jp.arctan2(jp.sin(yaw0 - target_yaw_prev), jp.cos(yaw0 - target_yaw_prev))

        ctrl_strid, w_walk, q_base_strid = berakna_strid_styrning_alt6059(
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

        # Fötter och kontakt (Astras Alt 6058 exakta C-utvärderingsmask <= 8,36 mm!)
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
        x_sl = foot_v_xy / 0.14
        slip_huber = jp.sqrt(1.0 + x_sl * x_sl) - 1.0
        slip_tail = jp.maximum(foot_v_xy - 0.14, 0.0) / 0.14
        r_slip_cost = (
            -jp.sum(support * (0.60 * slip_huber + 0.40 * jp.minimum(slip_tail, 8.0)))
            / jp.maximum(1.0, jp.sum(support))
            - 0.8 * jp.max(jp.maximum(foot_v_xy - 0.14, 0.0) * support)
        )

        stop_gate = jp.clip((0.35 - jp.abs(cmd0[0])) / 0.35, 0.0, 1.0)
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

        # --- Astra Fälla 1: Strid, bett, grepp med gap = q_kake - kake_stangd (>= 0) ---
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

        r_strid_sikta = strid_lage * (0.55 * jp.exp(-dist_nos / 1.8) + 0.45 * jp.exp(-dist_nos / 0.45))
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
            jp.exp(-jp.square(dist_nos / 0.65)),
            jp.float32(0.0),
        )
        skak_cmd_prev = state.info["skak_cmd"]
        v_ref_lat = 1.20 * skak_cmd_prev
        r_strid_skak = jp.where(
            grepp_nu,
            jp.exp(-jp.square((v_nos_rel_lat - v_ref_lat) / 0.60)),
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
        v_s_ny, wz_s_ny, _, _ = berakna_strid_kommand(mal_pos_ny, p_nos, p_backen, mat, jp)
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

        sc = self._config.reward_config.scales
        base_rew = (
            4.5 * (1.0 - done)
            + 6.0 * r_lin
            + 5.0 * r_ang
            + 8.5 * r_orient
            + 5.0 * r_height
            + 3.0 * r_pose
            + 1.5 * r_rate
            + 13.0 * r_slip_cost
            + 8.5 * r_stop_cost
            + 11.0 * r_sink_cost
            - 8.0 * flygfas
            + float(sc.strid_sikta) * r_strid_sikta
            + float(sc.strid_gap) * r_strid_gap
            + float(sc.strid_bett) * r_strid_bett
            + float(sc.strid_grepp) * r_strid_grepp
            + float(sc.strid_skak) * r_strid_skak
        )
        # Astras mjuka golv (logaddexp) så gradienten aldrig släcks till 0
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
            "rival_aktiv": rival_aktiv,
            "rival_yaw_off": ryaw_ny,
            "krock_utlost": krock_final,
            "prev_p_nos": p_nos,
            "bett_tid": bett_tid_final,
            "grepp_aktivt": grepp_final,
            "grepp_steg": grepp_steg_final,
            "utanfor_steg": utanfor_final,
            "gap_visat": gap_visat_final,
            "skak_tecken": skak_tecken_ny,
            "skak_cmd": skak_cmd_ny,
            "skak_quad": skak_quad_ny,
        })
        obs = self._get_obs(data, info_ny)
        return state.replace(data=data, obs=obs, reward=reward, done=done, info=info_ny)


# ==============================================================================
# DEL 2: RESA SIG UPP FRÅN MARKEN (VILA / SIDOLÄGE -> STADIG BALANS, nu=47, obs=157)
# ==============================================================================

def make_alt6059_res_sig_config(
    sim_dt: float = 0.002,
    ctrl_dt: float = 0.02,
    svarighetsgrad: float = 1.0,
    mjx_impl: str = "warp",
    naconmax: int = 32768,
    njmax: int = 200,
) -> config_dict.ConfigDict:
    cfg = am.make_alt4759_art_config(
        ar_fyrbent=False,
        v_min=0.0,
        v_max=0.0,
        sim_dt=sim_dt,
        ctrl_dt=ctrl_dt,
        wz_max=0.0,
        cmd_v_norm=2.25,
        aktivera_knuff=False,
        mjx_impl=mjx_impl,
        naconmax=naconmax,
        njmax=njmax,
    )
    cfg.svarighetsgrad = float(svarighetsgrad)
    cfg.episode_length = 500  # 10,0 s @ 50 Hz
    return cfg


class Alt6059TrexResSigEnv(am.Alt4759ArtEnv):
    """Tyrannosaurus rex (låst 9 146 kg, nu=47) 500 Hz resa sig upp (exakt V/H-spegelsymmetri, obs=157).

    Åtgärdar Astra Fälla 1 (stängd käke = -0,279253 rad) och Astra Fälla 2 (verklig kapselbotten
    inkl. huvudradie 0,4047 m före startlyft för samtliga startlägen).
    """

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
        self._kake_stangd = float(self._lowers[self._kake_idx])
        self._c_eval_contact_z = float(max(0.0035, 0.003 * self._hoft_m))

        scales = []
        for n in act_namn:
            if n == "act_kake_pitch":
                scales.append(0.0)
            elif n.startswith("act_bak_"):
                scales.append(1.15)
            elif n.startswith(("act_svans_", "act_rygg_", "act_hals_")):
                scales.append(0.55)
            elif n.startswith("act_arm_"):
                scales.append(0.35)
            else:
                scales.append(0.25)
        self._res_scale = jp.array(scales, dtype=jp.float32)

        # Samla alla kroppskapslar (exkl. mark_plan och ev. rival_kropp) för exakt underkantslyft (Astra Fälla 2)
        kropp_geom_ids = []
        huvud_geom_ids = []
        ben_v_ids = []
        ben_h_ids = []
        for gi in range(self._mj_model.ngeom):
            gn = mujoco.mj_id2name(self._mj_model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
            if gi == 0 or "mark" in gn or "rival" in gn:
                continue
            kropp_geom_ids.append(gi)
            if gn in ("geom_huvud", "geom_kake"):
                huvud_geom_ids.append(gi)
            if gn in ("geom_bak_skank_V", "geom_bak_fot_V_sula", "geom_bak_fot_V_bredd"):
                ben_v_ids.append(gi)
            if gn in ("geom_bak_skank_H", "geom_bak_fot_H_sula", "geom_bak_fot_H_bredd"):
                ben_h_ids.append(gi)
        self._kropp_geom_ids = tuple(kropp_geom_ids)
        self._kropp_geom_ids_jp = jp.array(kropp_geom_ids, dtype=jp.int32)
        self._huvud_geom_ids = tuple(huvud_geom_ids)
        self._ben_v_geom_ids = tuple(ben_v_ids)
        self._ben_h_geom_ids = tuple(ben_h_ids)
        self._geom_size_jp = jp.array(self._mj_model.geom_size, dtype=jp.float32)
        self._gang_lo = self._lowers
        self._gang_hi = self._uppers

    def _min_kapsel_botten_jax(self, data) -> jax.Array:
        """Astra Fälla 2: exakt underkant för alla kroppskapslar (z_c - |r_zz|*hl - rad)."""
        idx = self._kropp_geom_ids_jp
        z_c = data.geom_xpos[idx, 2]
        rzz = jp.abs(data.geom_xmat[idx, 2, 2])
        hl = self._geom_size_jp[idx, 1]
        rad = self._geom_size_jp[idx, 0]
        return z_c - rzz * hl - rad

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k_lvl, k_side, k_r, k_p, k_q = jax.random.split(rng, 6)
        state = super().reset(rng)
        s = self._svarighetsgrad
        u = jax.random.uniform(k_lvl, ()) * s

        # Exakt V/H-spegelsymmetrisk sidlott (+1 vänster, -1 höger)
        side = jp.where(jax.random.uniform(k_side, ()) < 0.5, jp.float32(1.0), jp.float32(-1.0))

        # 3-stegs läroplan: 30 % huk/vila (0..22°), 30 % lutad (22..55°), 40 % fullt sidoläge (55..88°)
        roll_mag = jp.where(
            u < 0.30,
            jax.random.uniform(k_r, (), minval=0.0, maxval=0.38),
            jp.where(
                u < 0.60,
                jax.random.uniform(k_r, (), minval=0.38, maxval=0.96),
                jax.random.uniform(k_r, (), minval=0.96, maxval=math.radians(88.0)),
            ),
        )
        roll = side * roll_mag
        pitch = jax.random.uniform(k_p, (), minval=-0.25, maxval=0.30) * jp.clip(0.4 + 0.6 * u, 0.0, 1.0)
        z_start = jp.where(
            u < 0.30,
            0.70 * self._hoft_z_ref,
            jp.where(u < 0.60, 0.55 * self._hoft_z_ref, 0.45 * self._hoft_z_ref),
        )

        qpos = state.data.qpos.copy()
        qpos = qpos.at[2].set(z_start)
        qpos = qpos.at[3:7].set(_euler_till_quat_jax(roll, pitch, jp.float32(0.0)))
        q_noise = jax.random.uniform(k_q, (self.action_size,), minval=-0.12, maxval=0.12)
        q_j = jp.clip(self._orig_pose_jp + q_noise, self._lowers, self._uppers).at[self._kake_idx].set(self._kake_stangd)
        qpos = qpos.at[7:].set(q_j)

        data = state.data.replace(qpos=qpos, qvel=jp.zeros_like(state.data.qvel))
        data = mjx.forward(self._mjx_model, data)

        # Astra Fälla 2: lyft efter verklig kapselunderkant (inkl. huvudradie 0,4047 m) -> 0 markinträngning!
        min_botten = jp.min(self._min_kapsel_botten_jax(data))
        dz_lift = jp.maximum(0.0, 0.005 - min_botten)
        data = data.replace(qpos=data.qpos.at[2].add(dz_lift))
        data = mjx.forward(self._mjx_model, data)

        p_spets0 = data.site_xpos[self._foot_site_ids]
        p_hal0 = data.site_xpos[self._foot_hal_ids]
        prev_foot_xy0 = 0.5 * (p_spets0[:, :2] + p_hal0[:, :2])

        info = dict(state.info)
        info.update({
            "command": jp.zeros((3,), dtype=jp.float32),
            "last_act": jp.zeros((self.action_size,), dtype=jp.float32),
            "res_hall": jp.int32(0),
            "prev_foot_xy": prev_foot_xy0,
        })
        obs = self._get_obs(data, info)
        return state.replace(data=data, obs=obs, info=info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        act = jp.clip(action, -1.0, 1.0).at[self._kake_idx].set(0.0)
        act_filt = 0.5 * act + 0.5 * state.info["last_act"]
        center = jp.clip(self._orig_pose_jp + self._q_grav_ff, self._lowers, self._uppers).at[self._kake_idx].set(self._kake_stangd)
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
        z_kvot = data.xpos[self._backen_id, 2] / max(0.2, self._hoft_z_ref)

        p_spets = data.site_xpos[self._foot_site_ids]
        p_hal = data.site_xpos[self._foot_hal_ids]
        foot_z = jp.minimum(p_spets[:, 2], p_hal[:, 2])
        foot_xy = 0.5 * (p_spets[:, :2] + p_hal[:, :2])
        foot_v_xy = jp.linalg.norm(foot_xy - state.info["prev_foot_xy"], axis=-1) / self.dt
        contact = foot_z <= self._c_eval_contact_z
        fot_andel = 0.5 * (contact[0].astype(jp.float32) + contact[1].astype(jp.float32))
        bada_fotter = (contact[0] & contact[1]).astype(jp.float32)
        stod_mask = contact.astype(jp.float32)
        slip_sq = jp.sum(stod_mask * jp.square(foot_v_xy)) / jp.maximum(1.0, jp.sum(stod_mask))

        # Huvud- och käkfrigång från verklig kapselbotten
        bottnar = self._min_kapsel_botten_jax(data)
        huv_pos_idx = [self._kropp_geom_ids.index(g_id) for g_id in self._huvud_geom_ids]
        nose_clear = jp.min(jp.stack([bottnar[k] for k in huv_pos_idx]))

        ben_gap = berakna_ben_kapsel_gap(
            data.geom_xpos, data.geom_xmat, self._geom_size_jp,
            self._ben_v_geom_ids, self._ben_h_geom_ids, xp=jp,
        )
        pen_ben_overlapp = jp.minimum(jp.square(jp.maximum(0.0, 0.02 - ben_gap) / 0.02), 6.0)

        u_up = 0.5 * (1.0 + jp.clip(grav[2], -1.0, 1.0))
        up = (z_kvot >= 0.88) & (grav[2] >= math.cos(math.radians(14.0)))
        hall_ny = jp.where(up, state.info["res_hall"] + 1, jp.int32(0))
        pen_nose = jp.clip(jp.square(jp.maximum(0.0, 0.05 - nose_clear) / 0.05), 0.0, 2.0)

        # Ren rulla-upp -> sätt fötter -> lyft höft -> håll stadigt-belöning med mjukt golv
        raw = (
            8.0 * u_up
            + 10.0 * jp.square(u_up) * jp.exp(-4.5 * jp.square(z_kvot - 1.0))
            + 2.5 * u_up * fot_andel
            + 3.0 * jp.square(u_up) * bada_fotter
            + up.astype(jp.float32) * (
                12.0
                + 5.0 * jp.minimum(hall_ny / 150.0, 1.0)
                + 4.0 * jp.exp(-1.5 * jp.sum(jp.square(linvel)) - 1.5 * jp.sum(jp.square(angvel)))
                + 2.5 * jp.exp(-2.0 * jp.mean(jp.square(data.qpos[7:] - self._orig_pose_jp)))
            )
            - 3.0 * pen_nose
            - 2.0 * jp.minimum(slip_sq, 1.0)
            - 3.5 * pen_ben_overlapp
            - 0.20 * jp.mean(jp.square(act - state.info["last_act"]))
        )
        soft_raw = 5.0 * jp.logaddexp(0.0, raw / 5.0)
        exploderad = (
            jp.any(~jp.isfinite(data.qpos))
            | jp.any(~jp.isfinite(data.qvel))
            | (jp.max(jp.abs(data.qvel)) > 80.0)
            | (jp.abs(data.qpos[7 + self._kake_idx] - self._kake_stangd) > 0.08)
        )
        done = exploderad.astype(jp.float32)
        reward = jp.where(exploderad | (~jp.isfinite(soft_raw)), -5.0, jp.clip(soft_raw * self.dt, -5.0, 5.0))

        info_ny = dict(state.info)
        info_ny.update({
            "step": state.info["step"] + 1,
            "last_act": act_filt,
            "last_contact": contact,
            "res_hall": hall_ny,
            "prev_foot_xy": foot_xy,
        })
        obs = self._get_obs(data, info_ny)
        obs = jp.where(jp.isfinite(obs), obs, 0.0)
        return state.replace(data=data, obs=obs, reward=reward, done=done, info=info_ny)
