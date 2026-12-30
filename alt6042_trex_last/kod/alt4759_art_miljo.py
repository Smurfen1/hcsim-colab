#!/usr/bin/env python3
"""Alt 4759 (Rorelser): Generell 500 Hz styv MuJoCo C-träningsmiljö för samtliga Hell Creek-dinosaurier
(både fyrbenta och tvåbenta) med gång, sväng (±0,35 rad/s), snabb flykt/jakt och fysisk knuffparering.

Använder samma 500 Hz styva markfysik som godkänd T. rex Alt 4532/4730 och Triceratops Alt 4757:
sim_dt=0,002, pyramidal, impratio=50, noslip=2, solref="0.004 1.0", solimp="0.95 0.99 0.001".
"""
from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco_playground._src import mjx_env

import pilot_playground_alt3716 as pp


def make_alt4759_art_config(
    ar_fyrbent: bool,
    v_min: float,
    v_max: float,
    sim_dt: float = 0.002,
    ctrl_dt: float = 0.02,
    wz_max: float = 0.35,
    cmd_v_norm: Optional[float] = None,
    aktivera_knuff: bool = True,
    knuff_min: float = 0.50,
    knuff_max: float = 1.00,
    knuff_prob: float = 0.45,
    v_rask_cmd: Optional[float] = None,
    mjx_impl: str = "jax",
    naconmax: int = 32768,
    njmax: int = 160,
    tvabent_glid_ledbroms: bool = False,
    alt6058_rak_andel: float = 0.0,
    rak_v_mal: Optional[float] = None,
    fram_skank_fas: float = 0.0,
    fram_fot_fas: float = 0.0,
    fyrbent_flyg_kostnad: float = 0.0,
    kake_marginal_rad: float = 0.0,
    yaw_lar_kp: float = 0.0,
    yaw_lar_kd: float = 0.0,
    yaw_lar_cos: float = 0.0,
    hals_lyft_rad: float = -0.040,
    ankylo_alt6296_motor: bool = False,
    bevara_xml_forcerange: bool = False,
    p01_alla_arter: bool = False,
    solref_kontakt_t: float = 0.0,
    solref_kontakt_zeta: float = 1.0,
    zfix_v2: bool = False,
    feet_slip_mult: float = 1.0,
    jnt_lim_mult: float = 1.0,
    glid_frekv_w: float = 0.0,
    glid_kant_w: float = 0.0,
    arm_skarp: bool = False,
    fyrbent_rak_w: float = 0.0,
    fot_svans_marg_10: bool = False,
    fyrbent_rygg_stod: bool = False,
    alt6712_hals_stab: bool = False,
    alt6712_blick_prob: float = 0.0,
    fyrbent_hoft_hojd_w: float = 0.0,
    huvud_blick_stab_w: float = 0.0,
    lugn_rygg_ref_max_rad: float = 0.0,
    alt6838_tramp_w: float = 14.0,
    alt6838_stilla_w: float = 6.0,
    alt6842_sving_w: float = 4.0,
    alt6842_hoft_ryck_w: float = 8.0,
    alt6867_enfot_w: float = 0.0,
    alt6867_trefot_w: float = 0.0,
    alt6867_roll_w: float = 0.0,
    alt6867_duns_w: float = 0.0,
    alt6867_frigang_w: float = 0.0,
    alt6867_elefant_fas: bool = False,
    alt6956_fart_stod: bool = False,
    alt6965_universell: bool = False,
    alt6965_v_kryp: float = 0.50,
    alt6965_v_skritt: float = 1.00,
    alt6965_v_rask: float = 1.80,
    alt6965_z_lyft_fram: float = 0.14,
    alt6965_z_lyft_bak: float = 0.18,
    alt7141_dynamisk_broms: bool = False,
    alt7155_helkroppsbalans: bool = False,
    alt7216_maxformaga: bool = False,
) -> config_dict.ConfigDict:
    v_norm_val = float(cmd_v_norm) if cmd_v_norm is not None else max(1.0, round(0.75 * v_max, 2))
    cfg = pp._make_config(
        sim_dt=sim_dt,
        ctrl_dt=ctrl_dt,
        v_min=v_min,
        v_max=v_max,
        ar_fyrbent=ar_fyrbent,
        strict_b2=True,
        wz_max=wz_max,
        cmd_v_norm=v_norm_val,
    )
    cfg.mjx_impl = str(mjx_impl).lower()
    cfg.naconmax = int(naconmax)
    cfg.njmax = int(njmax)
    cfg.tvabent_glid_ledbroms = bool(tvabent_glid_ledbroms)
    cfg.alt6058_rak_andel = float(alt6058_rak_andel)
    cfg.rak_v_mal = float(rak_v_mal) if rak_v_mal is not None else 0.0
    cfg.fram_skank_fas = float(fram_skank_fas)
    cfg.fram_fot_fas = float(fram_fot_fas)
    cfg.fyrbent_flyg_kostnad = float(fyrbent_flyg_kostnad)
    cfg.kake_marginal_rad = float(kake_marginal_rad)
    cfg.yaw_lar_kp = float(yaw_lar_kp)
    cfg.yaw_lar_kd = float(yaw_lar_kd)
    cfg.yaw_lar_cos = float(yaw_lar_cos)
    cfg.hals_lyft_rad = float(hals_lyft_rad)
    cfg.ankylo_alt6296_motor = bool(ankylo_alt6296_motor)
    cfg.bevara_xml_forcerange = bool(bevara_xml_forcerange)
    cfg.p01_alla_arter = bool(p01_alla_arter)
    cfg.solref_kontakt_t = float(solref_kontakt_t)
    cfg.solref_kontakt_zeta = float(solref_kontakt_zeta)
    cfg.zfix_v2 = bool(zfix_v2)
    cfg.feet_slip_mult = float(feet_slip_mult)
    cfg.jnt_lim_mult = float(jnt_lim_mult)
    cfg.glid_frekv_w = float(glid_frekv_w)
    cfg.glid_kant_w = float(glid_kant_w)
    cfg.arm_skarp = bool(arm_skarp)
    cfg.fyrbent_rak_w = float(fyrbent_rak_w)
    cfg.fot_svans_marg_10 = bool(fot_svans_marg_10)
    cfg.fyrbent_rygg_stod = bool(fyrbent_rygg_stod)
    cfg.alt6712_hals_stab = bool(alt6712_hals_stab)
    cfg.alt6712_blick_prob = float(alt6712_blick_prob)
    cfg.fyrbent_hoft_hojd_w = float(fyrbent_hoft_hojd_w)
    cfg.huvud_blick_stab_w = float(huvud_blick_stab_w)
    cfg.lugn_rygg_ref_max_rad = float(lugn_rygg_ref_max_rad)
    cfg.alt6838_tramp_w = float(alt6838_tramp_w)
    cfg.alt6838_stilla_w = float(alt6838_stilla_w)
    cfg.alt6842_sving_w = float(alt6842_sving_w)
    cfg.alt6842_hoft_ryck_w = float(alt6842_hoft_ryck_w)
    cfg.alt6867_enfot_w = float(alt6867_enfot_w)
    cfg.alt6867_trefot_w = float(alt6867_trefot_w)
    cfg.alt6867_roll_w = float(alt6867_roll_w)
    cfg.alt6867_duns_w = float(alt6867_duns_w)
    cfg.alt6867_frigang_w = float(alt6867_frigang_w)
    cfg.alt6867_elefant_fas = bool(alt6867_elefant_fas)
    cfg.alt6956_fart_stod = bool(alt6956_fart_stod)
    cfg.alt6965_universell = bool(alt6965_universell)
    cfg.alt6965_v_kryp = float(alt6965_v_kryp)
    cfg.alt6965_v_skritt = float(alt6965_v_skritt)
    cfg.alt6965_v_rask = float(alt6965_v_rask)
    cfg.alt6965_z_lyft_fram = float(alt6965_z_lyft_fram)
    cfg.alt6965_z_lyft_bak = float(alt6965_z_lyft_bak)
    cfg.alt7141_dynamisk_broms = bool(alt7141_dynamisk_broms)
    cfg.alt7155_helkroppsbalans = bool(alt7155_helkroppsbalans)
    cfg.alt7216_maxformaga = bool(alt7216_maxformaga)
    cfg.aktivera_knuff = bool(aktivera_knuff)
    cfg.positiv_exp_beloning = True
    cfg.ledvis_act_scale = True
    cfg.anvand_p0a_styrning = True
    cfg.fyrbent_beloning_alt5095 = bool(ar_fyrbent)
    cfg.v_rask_cmd = float(v_rask_cmd) if v_rask_cmd is not None else float(v_max)
    cfg.episode_length = 1000
    cfg.knuff_min = float(knuff_min)
    cfg.knuff_max = float(knuff_max)
    cfg.knuff_prob = float(knuff_prob)
    sc = cfg.reward_config.scales
    # Skärpta 500 Hz skalor från gröna T. rex Alt 4532/4730 och Triceratops Alt 4757
    sc.tracking_lin_vel = 14.0
    sc.tracking_ang_vel = 10.0
    sc.feet_phase = 2.5
    sc.feet_air_time = 7.0
    sc.feet_min_stod = -25.0
    sc.feet_flight = -8.0 if ar_fyrbent else -6.0
    sc.feet_slip = -20.0 * float(feet_slip_mult)
    sc.feet_sink = -45.0
    sc.orientation = -24.0
    sc.base_height = -12.0
    sc.head_height = -10.0
    sc.action_rate = -0.04
    return cfg


class Alt4759ArtEnv(pp.DinoPlaygroundEnv):
    """Generell 500 Hz styv Hell Creek-dinosaurie med gång, sväng, flykt/jakt och knuffparering."""

    def __init__(
        self,
        map_doc: dict,
        config: config_dict.ConfigDict,
        ref_ga_path: Optional[str] = None,
        anvand_ref_residual: bool = True,
    ):
        super().__init__(map_doc, config, ref_ga_path=ref_ga_path, anvand_ref_residual=anvand_ref_residual)
        self._aktivera_knuff = bool(getattr(config, "aktivera_knuff", True))
        self._knuff_min = float(getattr(config, "knuff_min", 0.50))
        self._knuff_max = float(getattr(config, "knuff_max", 1.00))
        self._knuff_prob = float(getattr(config, "knuff_prob", 0.45))
        self._alt7141_dynamisk_broms = bool(getattr(config, "alt7141_dynamisk_broms", False))
        self._alt7155_helkroppsbalans = bool(getattr(config, "alt7155_helkroppsbalans", False))
        self._alt7216_maxformaga = bool(getattr(config, "alt7216_maxformaga", False))

        # Kalibrera neutral stående startpose (act=0) så alla fötter startar på z=0 och (för tvåbenta) under CoM!
        import math
        import mujoco
        import numpy as np

        m = self._mj_model
        d = mujoco.MjData(m)
        fot_sites = map_doc["fot_sites"]
        all_fids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]
        sp_ids = [fid for s, fid in zip(fot_sites, all_fids) if s.endswith("_spets")]
        ha_ids = [fid for s, fid in zip(fot_sites, all_fids) if s.endswith("_hal")]

        d.qpos[:] = np.array(self._init_q, dtype=np.float64)
        mujoco.mj_forward(m, d)
        z_max_fot = max(float(d.site_xpos[i, 2]) for i in all_fids)
        behov_fix = False
        if self._ar_fyrbent and z_max_fot > 0.05:
            # T.ex. Edmontosaurus där q=0 har alla 4 fötter plant på z=0 medan key0+pitch0 lyfte bakfötterna 11 cm
            d.qpos[:] = m.qpos0
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            d.qpos[7:] = 0.0
            mujoco.mj_forward(m, d)
            z0 = min(float(d.site_xpos[i, 2]) for i in all_fids)
            d.qpos[2] -= z0
            mujoco.mj_forward(m, d)
            if max(float(d.site_xpos[i, 2]) for i in all_fids) < z_max_fot - 0.03:
                behov_fix = True
        elif not self._ar_fyrbent and str(map_doc.get("art", "")) != "Thescelosaurus_neglectus" and sp_ids and ha_ids:
            cx = float(d.subtree_com[1, 0])
            x_hal = float(np.mean([d.site_xpos[i, 0] for i in ha_ids]))
            x_sp = float(np.mean([d.site_xpos[i, 0] for i in sp_ids]))
            fmid0 = 0.5 * (x_hal + x_sp)
            if ("com_off_hoft_kvot" in map_doc) or abs(cx - fmid0) > 0.025 * self._hoft_m or cx > x_sp - 0.02:
                act_namn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(m.nu)]
                idx = {nm: i for i, nm in enumerate(act_namn)}
                if all(k in idx for k in ("act_bak_lar_V_pitch", "act_bak_lar_H_pitch", "act_bak_fot_V_pitch", "act_bak_fot_H_pitch")):
                    best = (1e9, 0.0)
                    com_off_kvot = float(map_doc["com_off_hoft_kvot"]) if "com_off_hoft_kvot" in map_doc else (
                        0.10 if float(map_doc.get("massa_kg", 500.0)) >= 1000.0 else 0.02
                    )
                    for th in np.linspace(-0.70, 0.70, 141):
                        d.qpos[:] = m.qpos0
                        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
                        d.qpos[7:] = 0.0
                        d.qpos[7 + idx["act_bak_lar_V_pitch"]] = th
                        d.qpos[7 + idx["act_bak_lar_H_pitch"]] = th
                        d.qpos[7 + idx["act_bak_fot_V_pitch"]] = -th
                        d.qpos[7 + idx["act_bak_fot_H_pitch"]] = -th
                        mujoco.mj_forward(m, d)
                        fmid = 0.5 * (float(np.mean([d.site_xpos[i, 0] for i in sp_ids])) + float(np.mean([d.site_xpos[i, 0] for i in ha_ids])))
                        com_off = com_off_kvot * self._hoft_m
                        err = abs(fmid - (float(d.subtree_com[1, 0]) + com_off))
                        if err < best[0]:
                            best = (err, float(th))
                    th = best[1]
                    d.qpos[:] = m.qpos0
                    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
                    d.qpos[7:] = 0.0
                    d.qpos[7 + idx["act_bak_lar_V_pitch"]] = th
                    d.qpos[7 + idx["act_bak_lar_H_pitch"]] = th
                    d.qpos[7 + idx["act_bak_fot_V_pitch"]] = -th
                    d.qpos[7 + idx["act_bak_fot_H_pitch"]] = -th
                    # Alt 6042: bevara stängd käke (-16° för T. rex) efter nollställningen av qpos[7:]!
                    k_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "kake_pitch")
                    if k_jid >= 0 and float(m.jnt_range[k_jid, 0]) < -1e-4:
                        d.qpos[int(m.jnt_qposadr[k_jid])] = float(m.jnt_range[k_jid, 0])
                    mujoco.mj_forward(m, d)
                    d.qpos[2] -= min(float(d.site_xpos[i, 2]) for i in all_fids)
                    mujoco.mj_forward(m, d)
                    behov_fix = True

        if behov_fix:
            self._init_q = jp.array(d.qpos, dtype=jp.float32)
            self._hoft_z_ref = float(d.xpos[self._backen_id, 2])
            self._huvud_z_ref = float(d.site_xpos[self._huvud_id, 2]) if self._huvud_id >= 0 else self._hoft_z_ref
            self._orig_pose = d.qpos[7:].copy()
            self._orig_pose_jp = jp.array(self._orig_pose, dtype=jp.float32)
            k_jid2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "kake_pitch")
            if k_jid2 >= 0 and float(m.jnt_range[k_jid2, 0]) < -1e-4:
                self._kake_stangd_rad = float(m.jnt_range[k_jid2, 0])
            q_ff_np = pp.berakna_q_grav_ff(m, d.qpos, fyrbent_rygg_stod=bool(self._ar_fyrbent and getattr(config, "fyrbent_rygg_stod", False)))
            self._q_grav_ff_np = q_ff_np
            self._q_grav_ff = jp.array(q_ff_np, dtype=jp.float32)
            default_ctrl = np.clip(self._orig_pose + q_ff_np, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
            self._default_pose = jp.array(default_ctrl, dtype=jp.float32)

        # Alt 5119 (Astra P0.2): räkna alltid om _z_start_ref_tab mot slutlig _init_q så ingen art startar i luften!
        if self._har_ref:
            d_ref = mujoco.MjData(m)
            ids_ref = np.concatenate([np.asarray(self._foot_site_ids), np.asarray(self._foot_hal_ids)])
            z_tab = []
            for q_r in np.asarray(self._q_ref_tab):
                d_ref.qpos[:] = np.asarray(self._init_q)
                d_ref.qpos[7:] = q_r
                d_ref.qvel[:] = 0.0
                mujoco.mj_forward(m, d_ref)
                z_min_r = float(d_ref.site_xpos[ids_ref, 2].min())
                z_tab.append(float(d_ref.qpos[2]) - z_min_r + 0.002)
            self._z_start_ref_tab = jp.asarray(z_tab, dtype=jp.float32)

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k_b1, k_b2, k_h1, k_h2, k_v, k_u1, k_u2 = jax.random.split(rng, 8)
        state = super().reset(rng)
        info_r = dict(state.info)
        info_r["broms_val"] = (jax.random.uniform(k_b1, ()) < (0.35 if self._alt7155_helkroppsbalans else 0.40)) if self._alt7141_dynamisk_broms else jp.bool_(False)
        info_r["broms_start"] = jax.random.randint(k_b2, (), 220, 440)
        if self._alt7155_helkroppsbalans:
            # Alt 7187/7216: 15 % stående start + 35 % broms/nystart (eller jaktutfall+tvärbroms+svängomstart) + 50 % fullfarts-gång & rusning
            info_r["hold_start"] = jax.random.uniform(k_h1, ()) < 0.15
            info_r["hold_slut"] = jax.random.randint(k_h2, (), 110, 190)
            info_r["v_orig_bal"] = jp.maximum(jp.float32(0.85), state.info["command"][0])
            info_r["utfall_val"] = (jax.random.uniform(k_u1, ()) < 0.30) if self._alt7216_maxformaga else jp.bool_(False)
            info_r["utfall_v"] = jax.random.uniform(k_u2, (), minval=jp.float32(3.6), maxval=jp.float32(float(self._config.v_max)))
            cmd0 = state.info["command"]
            cmd_h = jp.where(info_r["hold_start"], jp.array([0.0, 0.0, 0.0], dtype=jp.float32), cmd0)
            info_r["command"] = cmd_h
        return state.replace(info=info_r)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        if self._alt7155_helkroppsbalans:
            step_now_b = state.info["step"] + 1
            h_start = state.info.get("hold_start", jp.bool_(False))
            h_slut = state.info.get("hold_slut", jp.int32(150))
            b_val = state.info.get("broms_val", jp.bool_(False))
            b_start = state.info.get("broms_start", jp.int32(300))
            v_orig = state.info.get("v_orig_bal", jp.float32(1.5))
            cmd_old = state.info["command"]

            # 1) Fritt stående i starten -> mjuk upprampning (0 -> v_orig)
            in_hold0 = h_start & (step_now_b < h_slut)
            in_ramp0 = h_start & (step_now_b >= h_slut) & (step_now_b < h_slut + 75)
            # 2) Alt 7216: explosivt jaktutfall (skritt -> 3,6–4,96 m/s) strax före tvärbroms!
            u_val = state.info.get("utfall_val", jp.bool_(False))
            u_v = state.info.get("utfall_v", jp.float32(4.4))
            in_utfall = (~h_start) & u_val & (step_now_b >= b_start - 110) & (step_now_b < b_start)
            # 3) Gång/rusning/sväng -> kontrollerad inbromsning -> 2,5 s upprätt stopp -> NY START (0 -> v_orig)!
            in_broms = (~h_start) & b_val & (step_now_b >= b_start) & (step_now_b < b_start + 195)
            in_nystart = (~h_start) & b_val & (step_now_b >= b_start + 195) & (step_now_b < b_start + 275)

            v_ny = cmd_old[0]
            v_ny = jp.where(in_hold0, jp.float32(0.0), v_ny)
            v_ny = jp.where(in_ramp0, jp.minimum(v_orig, cmd_old[0] + jp.float32(0.024)), v_ny)
            v_ny = jp.where(in_utfall, jp.minimum(u_v, cmd_old[0] + jp.float32(0.045)), v_ny)
            v_ny = jp.where(in_broms, jp.maximum(jp.float32(0.0), cmd_old[0] - jp.float32(0.036 if self._alt7216_maxformaga else 0.028)), v_ny)
            v_ny = jp.where(in_nystart, jp.minimum(v_orig, cmd_old[0] + jp.float32(0.026 if self._alt7216_maxformaga else 0.022)), v_ny)
            wz_ny = jp.where(in_hold0 | in_broms, jp.float32(0.0), cmd_old[2])
            info_b = dict(state.info)
            info_b["command"] = jp.array([v_ny, cmd_old[1], wz_ny], dtype=jp.float32)
            state = state.replace(info=info_b)
        elif self._alt7141_dynamisk_broms:
            step_now_b = state.info["step"] + 1
            b_val = state.info.get("broms_val", jp.bool_(False))
            b_start = state.info.get("broms_start", jp.int32(300))
            in_broms = b_val & (step_now_b >= b_start) & (step_now_b < b_start + 240)
            cmd_old = state.info["command"]
            v_ny = jp.where(in_broms, jp.maximum(jp.float32(0.0), cmd_old[0] - jp.float32(0.025)), cmd_old[0])
            wz_ny = jp.where(in_broms, jp.float32(0.0), cmd_old[2])
            cmd_ny = jp.array([v_ny, cmd_old[1], wz_ny], dtype=jp.float32)
            info_b = dict(state.info)
            info_b["command"] = cmd_ny
            state = state.replace(info=info_b)

        if self._aktivera_knuff:
            rng, k_p, k_dir, k_mag, k_sgn = jax.random.split(state.info["rng"], 5)
            step_now = state.info["step"] + 1
            period = 140 if self._alt7155_helkroppsbalans else 160
            knuff_nu = ((step_now % period) == 75) & (jax.random.uniform(k_p, ()) < self._knuff_prob)
            mag = jax.random.uniform(k_mag, (), minval=self._knuff_min, maxval=self._knuff_max)
            if self._alt7155_helkroppsbalans:
                # Ren symmetrisk sidoknuff (±Y i kroppens lokala ram) i både stående och gång!
                rmat_k = state.data.xmat[self._backen_id].reshape(3, 3)
                lat_xy = rmat_k[:2, 1]
                sgn = jp.where(jax.random.uniform(k_sgn, ()) < 0.5, jp.float32(1.0), jp.float32(-1.0))
                dv = jp.where(knuff_nu, sgn * mag * lat_xy, jp.zeros((2,), dtype=jp.float32))
            else:
                ang = jax.random.uniform(k_dir, (), minval=-jp.pi, maxval=jp.pi)
                dv = jp.where(
                    knuff_nu,
                    jp.array([mag * jp.cos(ang), mag * jp.sin(ang)], dtype=jp.float32),
                    jp.zeros((2,), dtype=jp.float32),
                )
            data_k = state.data.replace(qvel=state.data.qvel.at[0:2].add(dv))
            info_k = dict(state.info)
            info_k["rng"] = rng
            k_prev = state.info.get("knuff_kvar", jp.int32(0))
            # Alt 6058 (Astra 6.3): 40 steg full armfrihet (50..11) + 10 steg mjuk återgång (10..1) -> lugn_arm=1 vid 0!
            info_k["knuff_kvar"] = jp.where(knuff_nu, jp.int32(75 if self._alt7155_helkroppsbalans else 50), jp.maximum(jp.int32(0), k_prev - jp.int32(1)))
            state = state.replace(data=data_k, info=info_k)

        out = super().step(state, action)
        if self._alt7141_dynamisk_broms or self._alt7155_helkroppsbalans:
            # Alt 7141/7155: belöna återvunnen upprätt balans i stopp, start, gång och sidoknuff!
            ar_stopp = (out.info["command"][0] < 0.08).astype(jp.float32)
            mat = out.data.xmat[self._backen_id].reshape(3, 3)
            v_lok = jp.matmul(mat.T, out.data.qvel[:3])
            w_lok = jp.matmul(mat.T, out.data.qvel[3:6])
            vx_lok, vy_lok = v_lok[0], v_lok[1]
            pitch_rad = -jp.arcsin(jp.clip(mat[2, 0], -1.0, 1.0))
            roll_rad = jp.arctan2(mat[2, 1], mat[2, 2])
            bal_bonus = 6.0 * jp.exp(-5.0 * (vx_lok ** 2) - 10.0 * (pitch_rad ** 2) - 12.0 * (roll_rad ** 2))
            nosdyk_straff = -18.0 * (jp.maximum(jp.float32(0.0), jp.abs(pitch_rad) - jp.float32(0.22)) ** 2)
            fart_straff = -6.0 * jp.maximum(jp.float32(0.0), jp.abs(vx_lok) - jp.float32(0.18))
            add_r = ar_stopp * (bal_bonus + nosdyk_straff + fart_straff)
            if self._alt7155_helkroppsbalans:
                # Alt 7187: fartskalad balansdämpning — full styrka i 0–1,5 m/s (stående/gång/knuff/broms/nystart),
                # mjukt avtrappad vid rusning (>1,8 m/s) så realistisk toppfart ~16 km/h (Sellers 2017) inte kvävs!
                v_cmd_abs = jp.abs(out.info["command"][0])
                bal_skala = jp.clip(jp.float32(1.0) - (v_cmd_abs - jp.float32(1.5)) / jp.float32(1.8), jp.float32(0.15), jp.float32(1.0))
                roll_straff = -24.0 * (jp.maximum(jp.float32(0.0), jp.abs(roll_rad) - jp.float32(0.12)) ** 2)
                pitch_all_straff = -16.0 * bal_skala * (jp.maximum(jp.float32(0.0), jp.abs(pitch_rad) - jp.float32(0.20)) ** 2)
                w_damp = -1.2 * bal_skala * (w_lok[0] ** 2 + w_lok[1] ** 2)
                vlat_straff = -1.8 * bal_skala * (vy_lok ** 2)
                uppratt_bonus = 2.5 * bal_skala * jp.exp(-10.0 * (roll_rad ** 2) - 8.0 * (pitch_rad ** 2) - 0.8 * (w_lok[0] ** 2 + w_lok[1] ** 2))
                # Extra stark belöning för att nå hög kommenderad fart (>2,0 m/s -> 4,96 m/s) med långa, jämna kliv (utan höftstuds!)
                ar_rus = (v_cmd_abs > jp.float32(2.0)).astype(jp.float32)
                if self._alt7216_maxformaga:
                    # Skärpt stopp (<=0,12 m/s), stark maxfartsspårning upp till 4,96 m/s och dämpad vertikal höftstuds (långa kliv i stället för trippande/skutt!)
                    stopp_extra = ar_stopp * (
                        2.5 * jp.exp(-12.0 * (vx_lok ** 2) - 14.0 * (pitch_rad ** 2) - 14.0 * (roll_rad ** 2))
                        - 6.0 * jp.maximum(jp.float32(0.0), jp.abs(vx_lok) - jp.float32(0.10))
                    )
                    rus_bonus = 6.5 * ar_rus * jp.exp(-1.8 * ((vx_lok - v_cmd_abs) ** 2))
                    hoft_studs_straff = -2.2 * ar_rus * (v_lok[2] ** 2)
                    add_r = add_r + roll_straff + pitch_all_straff + w_damp + vlat_straff + uppratt_bonus + rus_bonus + hoft_studs_straff + stopp_extra
                else:
                    rus_bonus = 4.0 * ar_rus * jp.exp(-2.5 * ((vx_lok - v_cmd_abs) ** 2))
                    add_r = add_r + roll_straff + pitch_all_straff + w_damp + vlat_straff + uppratt_bonus + rus_bonus
                # Skärpt fallspärr: avsluta direkt vid |pitch| > 45° eller |roll| > 45°!
                tippat = (jp.abs(pitch_rad) > jp.float32(0.785)) | (jp.abs(roll_rad) > jp.float32(0.785))
                out = out.replace(done=jp.where(tippat, jp.float32(1.0), out.done))
            out = out.replace(reward=out.reward + add_r)
        return out
