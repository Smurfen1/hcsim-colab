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
from mujoco import mjx
from mujoco_playground._src import mjx_env

import pilot_playground_alt3716 as pp
import universell_gang_alt6965 as ug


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
    alt7216_r2: bool = False,
    alt7220_polering: bool = False,
    alt7247_kryp_svans: bool = False,
    alt7247_v3_robust: bool = False,
    alt7250_r3_genombrott: bool = False,
    alt7251_r4_perfekt: bool = False,
    alt7268_r8_perfekt: bool = False,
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
    cfg.alt7216_r2 = bool(alt7216_r2)
    cfg.alt7220_polering = bool(alt7220_polering)
    cfg.alt7247_kryp_svans = bool(alt7247_kryp_svans)
    cfg.alt7247_v3_robust = bool(alt7247_v3_robust)
    cfg.alt7250_r3_genombrott = bool(alt7250_r3_genombrott)
    cfg.alt7251_r4_perfekt = bool(alt7251_r4_perfekt)
    cfg.alt7268_r8_perfekt = bool(alt7268_r8_perfekt)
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
    sc.feet_flight = -8.0 if ar_fyrbent else (-12.0 if alt7247_v3_robust else -6.0)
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
        self._alt7216_r2 = bool(getattr(config, "alt7216_r2", False))
        self._alt7220_polering = bool(getattr(config, "alt7220_polering", False))
        self._alt7247_kryp_svans = bool(getattr(config, "alt7247_kryp_svans", False))
        self._alt7247_v3_robust = bool(getattr(config, "alt7247_v3_robust", False))
        self._alt7250_r3_genombrott = bool(getattr(config, "alt7250_r3_genombrott", False))
        self._alt7251_r4_perfekt = bool(getattr(config, "alt7251_r4_perfekt", False))
        self._alt7268_r8_perfekt = bool(getattr(config, "alt7268_r8_perfekt", False))
        # Alt 7356 (CODEX 4562-4564): namnbaserad fot+tå-kontaktmätning per sida och värld — aldrig hårdkodad kanal eller 0,5-fallback!
        self._krav_fotkontakt_sensor = bool(
            self._alt7220_polering
            or self._alt7247_v3_robust
            or self._alt7251_r4_perfekt
            or self._alt7268_r8_perfekt
        )
        self._fot_mark_karta = ug.bygg_fot_mark_karta(
            self._mj_model,
            ar_fyrbent=self._ar_fyrbent,
            krav_komplett=self._krav_fotkontakt_sensor,
        )
        self._fot_v_sensor_idx_jp = jp.array(self._fot_mark_karta["sensor_v_idx"], dtype=jp.int32)
        self._fot_h_sensor_idx_jp = jp.array(self._fot_mark_karta["sensor_h_idx"], dtype=jp.int32)
        self._bw_n_jp = jp.float32(self._fot_mark_karta["bw_n"])
        import mujoco as _mj_sv
        _sv_idx = [
            i for i in range(self._mj_model.nu)
            if "svans" in (_mj_sv.mj_id2name(self._mj_model, _mj_sv.mjtObj.mjOBJ_ACTUATOR, i) or "").lower()
            and "pitch" in (_mj_sv.mj_id2name(self._mj_model, _mj_sv.mjtObj.mjOBJ_ACTUATOR, i) or "").lower()
        ]
        _ry_idx = [
            i for i in range(self._mj_model.nu)
            if ("rygg" in (_mj_sv.mj_id2name(self._mj_model, _mj_sv.mjtObj.mjOBJ_ACTUATOR, i) or "").lower()
                or "brost" in (_mj_sv.mj_id2name(self._mj_model, _mj_sv.mjtObj.mjOBJ_ACTUATOR, i) or "").lower())
            and "pitch" in (_mj_sv.mj_id2name(self._mj_model, _mj_sv.mjtObj.mjOBJ_ACTUATOR, i) or "").lower()
        ]
        _ka_mask = [
            1.0 if ("kake" in (_mj_sv.mj_id2name(self._mj_model, _mj_sv.mjtObj.mjOBJ_ACTUATOR, i) or "").lower()
                    or "arm_" in (_mj_sv.mj_id2name(self._mj_model, _mj_sv.mjtObj.mjOBJ_ACTUATOR, i) or "").lower())
            else 0.0
            for i in range(self._mj_model.nu)
        ]
        _ben_mask = [1.0 - x for x in _ka_mask]
        self._kake_arm_mask = jp.array(_ka_mask, dtype=jp.float32)
        self._ben_led_mask = jp.array(_ben_mask, dtype=jp.float32)
        self._jlo_jp = jp.array([float(self._mj_model.jnt_range[int(self._mj_model.actuator_trnid[i, 0]), 0]) for i in range(self._mj_model.nu)], dtype=jp.float32)
        self._jhi_jp = jp.array([float(self._mj_model.jnt_range[int(self._mj_model.actuator_trnid[i, 0]), 1]) for i in range(self._mj_model.nu)], dtype=jp.float32)
        self._svans_pitch_idx = jp.array(_sv_idx if _sv_idx else [0], dtype=jp.int32)
        self._har_svans_pitch = len(_sv_idx) > 0
        self._rygg_pitch_idx = jp.array(_ry_idx if _ry_idx else [0], dtype=jp.int32)
        self._har_rygg_pitch = len(_ry_idx) > 0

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
        rng, k_b1, k_b2, k_h1, k_h2, k_v, k_u1, k_u2, k_br = jax.random.split(rng, 9)
        state = super().reset(rng)
        info_r = dict(state.info)
        info_r["broms_val"] = (jax.random.uniform(k_b1, ()) < (0.55 if self._alt7220_polering else (0.35 if self._alt7155_helkroppsbalans else 0.40))) if self._alt7141_dynamisk_broms else jp.bool_(False)
        info_r["broms_start"] = jax.random.randint(k_b2, (), 200, 440)
        info_r["broms_dv"] = jax.random.uniform(k_br, (), minval=jp.float32(0.015), maxval=jp.float32(0.045)) if self._alt7220_polering else jp.float32(0.036 if self._alt7216_maxformaga else 0.028)
        if self._alt7155_helkroppsbalans:
            # Alt 7187/7216: 25 % äkta stillastående start (qvel=0) + 55 % broms/stopp/nystart + bred fartfördelning
            # Alt 7247: skiftar 40 % av gångkommandona till kryp/skritt (0,45–1,55 m/s) så S1 blir 100 % silkeslen!
            rng, k_lf1, k_lf2, k_rdv = jax.random.split(rng, 4)
            info_r["hold_start"] = jax.random.uniform(k_h1, ()) < (0.25 if self._alt7247_kryp_svans else 0.15)
            info_r["hold_slut"] = jax.random.randint(k_h2, (), 80, 180)
            info_r["ramp0_dv"] = jax.random.uniform(k_rdv, (), minval=jp.float32(0.008), maxval=jp.float32(0.028))
            cmd0 = state.info["command"]
            if self._alt7247_kryp_svans:
                rng, k_bk1, k_bk2 = jax.random.split(rng, 3)
                ar_lf = jax.random.uniform(k_lf1, ()) < 0.40
                v_lf = jax.random.uniform(k_lf2, (), minval=jp.float32(0.35), maxval=jp.float32(1.55))
                cmd0 = jp.where(ar_lf, jp.array([v_lf, cmd0[1], cmd0[2] * jp.float32(0.5)], dtype=jp.float32), cmd0)
                if self._alt7250_r3_genombrott:
                    # 10 % (R3) / 22 % (R4) / 28 % (R8) äkta växelvis bakåtgång (-1,05..-0,35 m/s) + 22 % djup drickhukning ([0, 0, +0,80])!
                    rng, k_hk = jax.random.split(rng)
                    p_bak = jp.float32(0.40 if self._alt7268_r8_perfekt else (0.32 if self._alt7251_r4_perfekt else 0.16))
                    v_bak_lo = jp.float32(-1.05 if self._alt7268_r8_perfekt else (-0.75 if self._alt7251_r4_perfekt else -0.65))
                    ar_bak = (~ar_lf) & (jax.random.uniform(k_bk1, ()) < p_bak)
                    v_bak = jax.random.uniform(k_bk2, (), minval=v_bak_lo, maxval=jp.float32(-0.35 if self._alt7268_r8_perfekt else -0.25))
                    cmd0 = jp.where(ar_bak, jp.array([v_bak, jp.float32(0.0), jp.float32(0.0)], dtype=jp.float32), cmd0)
                    if self._alt7268_r8_perfekt:
                        ar_huk0 = (~ar_bak) & (jax.random.uniform(k_hk, ()) < jp.float32(0.24))
                        cmd0 = jp.where(ar_huk0, jp.array([jp.float32(0.0), jp.float32(0.0), jp.float32(0.80)], dtype=jp.float32), cmd0)
                        info_r["hold_start"] = jp.where(ar_huk0, jp.bool_(False), info_r["hold_start"])
                        info_r["broms_val"] = jp.where(ar_huk0 | ar_bak, jp.bool_(False), info_r["broms_val"])
                        _mask_ej_utfall = ar_huk0 | ar_bak
                    else:
                        _mask_ej_utfall = jp.bool_(False)
                else:
                    _mask_ej_utfall = jp.bool_(False)
            else:
                _mask_ej_utfall = jp.bool_(False)
            info_r["v_orig_bal"] = jp.maximum(jp.float32(0.55 if self._alt7247_kryp_svans else 0.85), cmd0[0])
            info_r["utfall_val"] = ((jax.random.uniform(k_u1, ()) < 0.30) & (~_mask_ej_utfall)) if self._alt7216_maxformaga else jp.bool_(False)
            info_r["utfall_v"] = jax.random.uniform(k_u2, (), minval=jp.float32(3.6), maxval=jp.float32(float(self._config.v_max)))
            cmd_h = jp.where(info_r["hold_start"], jp.array([0.0, 0.0, 0.0], dtype=jp.float32), cmd0)
            info_r["command"] = cmd_h
            # Alt 7408 (v7d): synka fysiskt startläge (qpos/qvel/phase) med det faktiska startkommandot
            # så stillastående start (hold_start) inte kastas framåt i 2-3 m/s och långsam gång inte överskjuter!
            _hs = info_r["hold_start"]
            _qpos_sync = jp.where(_hs, self._init_q, state.data.qpos)
            _vx_lo = jp.minimum(jp.float32(0.0), cmd_h[0])
            _vx_hi = jp.maximum(jp.float32(0.0), cmd_h[0])
            _qvel_clamped = state.data.qvel.at[0].set(jp.clip(state.data.qvel[0], _vx_lo, _vx_hi))
            _qvel_sync = jp.where(_hs, jp.zeros_like(state.data.qvel), _qvel_clamped)
            _ctrl_sync = jp.where(_hs, self._default_pose, state.data.ctrl)
            info_r["phase"] = jp.where(_hs, self._base_phase, info_r["phase"])
            data_sync = mjx.forward(
                self._mjx_model,
                state.data.replace(qpos=_qpos_sync, qvel=_qvel_sync, ctrl=_ctrl_sync),
            )
            state = state.replace(data=data_sync)
            if self._alt7247_v3_robust:
                rng, k_ka1, k_ka2, k_ka3 = jax.random.split(rng, 4)
                info_r["beh_rand_on"] = jax.random.uniform(k_ka1, ()) < jp.float32(0.60)
                info_r["beh_phase"] = jax.random.uniform(k_ka2, (self._mj_model.nu,), minval=jp.float32(0.0), maxval=jp.float32(6.283))
                info_r["beh_freq"] = jax.random.uniform(k_ka3, (), minval=jp.float32(0.45), maxval=jp.float32(1.40))
        rng, k_koff = jax.random.split(rng)
        info_r["knuff_offset"] = jax.random.randint(k_koff, (), 40, 120)
        info_r["knuff_steg_kvar"] = jp.int32(0)
        info_r["knuff_dv_steg"] = jp.zeros((2,), dtype=jp.float32)
        info_r["rng"] = rng
        metrics_r = dict(state.metrics)
        metrics_r["sparr/icke_andlig"] = jp.zeros((), dtype=jp.float32)
        metrics_r["sparr/symmetri_bonus4"] = jp.zeros((), dtype=jp.float32)
        metrics_r["sparr/stilla_r4"] = jp.zeros((), dtype=jp.float32)
        obs_sync = self._get_obs(state.data, info_r)
        return state.replace(obs=obs_sync, info=info_r, metrics=metrics_r)

    def _las_fotlast_bw(self, data) -> tuple[jax.Array, jax.Array]:
        """Läser fot+tå marknormalkraft per sida (V, H) i BW ur namnbaserade <contact>-sensorer (per värld)."""
        if not self._fot_mark_karta["komplett"]:
            raise RuntimeError(
                f"STOPP FOTKONTAKT: Kan inte läsa fotlast utan kompletta fot+tå-sensorer "
                f"(saknade={self._fot_mark_karta['saknade_geoms']})"
            )
        sd = data.sensordata
        vals_v = sd[self._fot_v_sensor_idx_jp]
        vals_h = sd[self._fot_h_sensor_idx_jp]
        # Maskera aldrig NaN/Inf: låt icke-ändliga värden propagera till NaN-spärren!
        clamped_v = jp.where(jp.isfinite(vals_v), jp.maximum(jp.float32(0.0), vals_v), jp.float32(jp.nan))
        clamped_h = jp.where(jp.isfinite(vals_h), jp.maximum(jp.float32(0.0), vals_h), jp.float32(jp.nan))
        f_v_bw = jp.sum(clamped_v) / self._bw_n_jp
        f_h_bw = jp.sum(clamped_h) / self._bw_n_jp
        return f_v_bw, f_h_bw

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        if self._alt7155_helkroppsbalans:
            step_now_b = state.info["step"] + 1
            h_start = state.info.get("hold_start", jp.bool_(False))
            h_slut = state.info.get("hold_slut", jp.int32(150))
            b_val = state.info.get("broms_val", jp.bool_(False))
            b_start = state.info.get("broms_start", jp.int32(300))
            v_orig = state.info.get("v_orig_bal", jp.float32(1.5))
            cmd_old = state.info["command"]

            # 1) Fritt stående i starten -> mjuk upprampning (0 -> v_orig) med slumpad acceleration
            in_hold0 = h_start & (step_now_b < h_slut)
            in_ramp0 = h_start & (step_now_b >= h_slut) & (step_now_b < h_slut + 160)
            # 2) Alt 7216: explosivt jaktutfall (skritt -> 3,6–4,96 m/s) strax före tvärbroms!
            u_val = state.info.get("utfall_val", jp.bool_(False))
            u_v = state.info.get("utfall_v", jp.float32(4.4))
            in_utfall = (~h_start) & u_val & (step_now_b >= b_start - 110) & (step_now_b < b_start)
            # 3) Gång/rusning/sväng -> kontrollerad inbromsning -> 2,5-5,0 s upprätt stopp -> NY START (0 -> v_orig)!
            b_hold_len = 310 if self._alt7250_r3_genombrott else (250 if self._alt7247_v3_robust else 195)
            in_broms = (~h_start) & b_val & (step_now_b >= b_start) & (step_now_b < b_start + b_hold_len)
            in_nystart = (~h_start) & b_val & (step_now_b >= b_start + b_hold_len) & (step_now_b < b_start + b_hold_len + 80)

            v_ny = cmd_old[0]
            v_ny = jp.where(in_hold0, jp.float32(0.0), v_ny)
            r0_dv = state.info.get("ramp0_dv", jp.float32(0.018))
            v_ny = jp.where(in_ramp0, jp.minimum(v_orig, cmd_old[0] + r0_dv), v_ny)
            v_ny = jp.where(in_utfall, jp.minimum(u_v, cmd_old[0] + jp.float32(0.045)), v_ny)
            b_dv = state.info.get("broms_dv", jp.float32(0.036 if self._alt7216_maxformaga else 0.028))
            v_ny = jp.where(in_broms, jp.maximum(jp.float32(0.0), cmd_old[0] - b_dv), v_ny)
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
            rng, k_p, k_dir, k_mag, k_sgn, k_dur = jax.random.split(state.info["rng"], 6)
            step_now = state.info["step"] + 1
            period = 130 if self._alt7155_helkroppsbalans else 160
            k_off = state.info.get("knuff_offset", jp.int32(75))
            k_steg_prev = state.info.get("knuff_steg_kvar", jp.int32(0))
            k_dv_prev = state.info.get("knuff_dv_steg", jp.zeros((2,), dtype=jp.float32))
            knuff_nu = (k_steg_prev == 0) & ((step_now % period) == k_off) & (jax.random.uniform(k_p, ()) < self._knuff_prob)
            mag = jax.random.uniform(k_mag, (), minval=self._knuff_min, maxval=self._knuff_max)
            # Alt 7408 (v7d): blanda generella korta och utdragna sidoknuffar (1 steg eller 5-10 steg = 0,10-0,20 s)
            # vid slumpad fas under både gång, broms och stillastående!
            dur_long = jax.random.randint(k_dur, (), 5, 11)
            dur_ny = jp.where(jax.random.uniform(k_dir, ()) < 0.75, dur_long, jp.int32(1))
            if self._alt7155_helkroppsbalans:
                rmat_k = state.data.xmat[self._backen_id].reshape(3, 3)
                lat_xy = rmat_k[:2, 1]
                sgn = jp.where(jax.random.uniform(k_sgn, ()) < 0.5, jp.float32(1.0), jp.float32(-1.0))
                dv_tot = sgn * mag * lat_xy
            else:
                ang = jax.random.uniform(k_sgn, (), minval=-jp.pi, maxval=jp.pi)
                dv_tot = jp.array([mag * jp.cos(ang), mag * jp.sin(ang)], dtype=jp.float32)
            dv_ny_steg = dv_tot / dur_ny.astype(jp.float32)
            k_steg_cur = jp.where(knuff_nu, dur_ny, k_steg_prev)
            k_dv_cur = jp.where(knuff_nu, dv_ny_steg, k_dv_prev)
            dv = jp.where(k_steg_cur > 0, k_dv_cur, jp.zeros((2,), dtype=jp.float32))
            data_k = state.data.replace(qvel=state.data.qvel.at[0:2].add(dv))
            info_k = dict(state.info)
            info_k["rng"] = rng
            info_k["knuff_steg_kvar"] = jp.maximum(jp.int32(0), k_steg_cur - jp.int32(1))
            info_k["knuff_dv_steg"] = jp.where(k_steg_cur > 1, k_dv_cur, jp.zeros((2,), dtype=jp.float32))
            k_prev = state.info.get("knuff_kvar", jp.int32(0))
            info_k["knuff_kvar"] = jp.where(knuff_nu, jp.int32(75 if self._alt7155_helkroppsbalans else 50), jp.maximum(jp.int32(0), k_prev - jp.int32(1)))
            state = state.replace(data=data_k, info=info_k)

        if self._alt7247_v3_robust:
            # Inbyggd domänrandomisering av vidöppen käke + 200 kg framben & klor (60 % av episoderna):
            # gör 500 Hz-policyn 100 % okänslig för 43° vrålgap och 75° klösgrepp i både gång och stillastående!
            beh_on = state.info.get("beh_rand_on", jp.bool_(False)).astype(jp.float32)
            beh_ph = state.info.get("beh_phase", jp.zeros((self._mj_model.nu,), dtype=jp.float32))
            beh_fr = state.info.get("beh_freq", jp.float32(0.8))
            t_ep = state.info["step"].astype(jp.float32) * jp.float32(0.02)
            ka_act = jp.float32(0.92) * jp.sin(jp.float32(6.283185) * beh_fr * t_ep + beh_ph)
            m_ka = beh_on * self._kake_arm_mask
            action = (jp.float32(1.0) - m_ka) * action + m_ka * ka_act

        out = super().step(state, action)
        f_v_bw_m = jp.float32(0.0)
        f_h_bw_m = jp.float32(0.0)
        symmetri_bonus4_m = jp.float32(0.0)
        stilla_r4_m = jp.float32(0.0)
        if self._fot_mark_karta["komplett"]:
            f_v_bw_m, f_h_bw_m = self._las_fotlast_bw(out.data)
        elif self._krav_fotkontakt_sensor:
            raise RuntimeError("STOPP FOTKONTAKT: Fotlastsberoende belöning saknar fot+tå-sensorer")

        if self._alt7141_dynamisk_broms or self._alt7155_helkroppsbalans:
            # Alt 7141/7155/7251/7268: belöna upprätt stopp bara när v_cmd~0 OCH inte djup drickhukning (cmd[2] > 0.35)!
            ar_huk8 = (self._alt7268_r8_perfekt & (jp.abs(out.info["command"][0]) < jp.float32(0.06)) & (out.info["command"][2] > jp.float32(0.35)))
            ar_huk8_f = ar_huk8.astype(jp.float32)
            ar_stopp = (((jp.abs(out.info["command"][0]) < 0.08) & (~ar_huk8)) if self._alt7251_r4_perfekt else (out.info["command"][0] < 0.08)).astype(jp.float32)
            mat = out.data.xmat[self._backen_id].reshape(3, 3)
            v_lok = jp.matmul(mat.T, out.data.qvel[:3])
            w_lok = jp.matmul(mat.T, out.data.qvel[3:6])
            vx_lok, vy_lok = v_lok[0], v_lok[1]
            pitch_rad = -jp.arcsin(jp.clip(mat[2, 0], -1.0, 1.0))
            roll_rad = jp.arctan2(mat[2, 1], mat[2, 2])
            if self._fot_mark_karta["komplett"]:
                har_stod_v = f_v_bw_m > jp.float32(0.02)
                har_stod_h = f_h_bw_m > jp.float32(0.02)
                har_nagot_stod = (har_stod_v | har_stod_h).astype(jp.float32)
                har_bada_stod = (har_stod_v & har_stod_h).astype(jp.float32)
            else:
                har_nagot_stod = jp.float32(1.0)
                har_bada_stod = jp.float32(1.0)
            bal_bonus = har_nagot_stod * 6.0 * jp.exp(-5.0 * (vx_lok ** 2) - 10.0 * (pitch_rad ** 2) - 12.0 * (roll_rad ** 2))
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
                # Extra stark belöning för att nå exakt kommenderad fart (hela spannet 0,7->4,96 m/s) utan höftstuds eller bromsgungning
                ar_rus = (v_cmd_abs > jp.float32(2.0)).astype(jp.float32)
                if self._alt7216_r2:
                    # Alt 7216 R2: glappfri fartspårning på ALLA farter (>=0,6 m/s), hård stoppbalans från maxfart,
                    # måttlig rusningsbonus (3,5) så luftfas- och fotglidsspärrarna alltid vinner!
                    ar_ror = ((out.info["command"][0] >= jp.float32(0.55)) if self._alt7251_r4_perfekt else (v_cmd_abs >= jp.float32(0.55))).astype(jp.float32)
                    all_fart_bonus = 3.5 * ar_ror * jp.exp(-2.8 * ((vx_lok - v_cmd_abs) ** 2))
                    stopp_extra = ar_stopp * (
                        har_nagot_stod * 3.5 * jp.exp(-14.0 * (vx_lok ** 2) - 16.0 * (pitch_rad ** 2) - 16.0 * (roll_rad ** 2))
                        - 8.0 * jp.maximum(jp.float32(0.0), jp.abs(vx_lok) - jp.float32(0.10))
                        - 20.0 * (jp.maximum(jp.float32(0.0), jp.abs(pitch_rad) - jp.float32(0.18)) ** 2)
                    )
                    hoft_studs_straff = -2.5 * ar_rus * (v_lok[2] ** 2)
                    if self._alt7220_polering:
                        # Alt 7220 + Alt 7356: gemensam fot+tå-kontaktmätning mot mark_plan (aldrig sensordata[:2]!)
                        tot_f_bw = f_v_bw_m + f_h_bw_m
                        kraft_spik = -14.0 * (jp.maximum(jp.float32(0.0), tot_f_bw - jp.float32(3.1)) ** 2)
                        hoft_studs_straff = hoft_studs_straff - 1.5 * (v_lok[2] ** 2) + kraft_spik
                    if self._alt7247_kryp_svans:
                        # Alt 7247 V2 (Mål > 9,5/10 mot ref73.mp4):
                        # 1. Silkeslen, vågrät krypstart 0,25–1,65 m/s: 0 negativ bakåtfart, 0 upprätt kängurubröst!
                        ar_kryp = (((out.info["command"][0] >= jp.float32(0.25)) & (out.info["command"][0] <= jp.float32(1.65))) if self._alt7251_r4_perfekt else ((v_cmd_abs >= jp.float32(0.25)) & (v_cmd_abs <= jp.float32(1.65)))).astype(jp.float32)
                        kryp_neg = -42.0 * ar_kryp * (jp.maximum(jp.float32(0.0), -vx_lok) ** 2)
                        kryp_pitch = -44.0 * ar_kryp * (
                            jp.maximum(jp.float32(0.0), -pitch_rad - jp.float32(0.04)) ** 2
                            + jp.maximum(jp.float32(0.0), pitch_rad - jp.float32(0.11)) ** 2
                        )
                        kryp_fart = 4.5 * ar_kryp * jp.exp(-8.5 * ((vx_lok - v_cmd_abs) ** 2)) - 3.2 * ar_kryp * (w_lok[1] ** 2)
                        # 2. Horisontell rygglinje (bort med bakåtböjd bröstkorg i r072/panel 1!)
                        if self._har_rygg_pitch:
                            q_ry = out.data.qpos[jp.int32(7) + self._rygg_pitch_idx] - self._default_pose[self._rygg_pitch_idx]
                            rygg_res_straff = -28.0 * (ar_kryp + ar_stopp) * jp.sum(jp.maximum(jp.float32(0.0), -q_ry - jp.float32(0.03)) ** 2)
                        else:
                            rygg_res_straff = jp.float32(0.0)
                        # 3. Tung, horisontell svanslinje som i referensfilmen (bort med uppåtkrullad pisksvans!)
                        if self._har_svans_pitch:
                            q_sv = out.data.qpos[jp.int32(7) + self._svans_pitch_idx] - self._default_pose[self._svans_pitch_idx]
                            svans_p_straff = -18.0 * jp.sum(jp.maximum(jp.float32(0.0), jp.abs(q_sv) - jp.float32(0.05)) ** 2)
                        else:
                            svans_p_straff = jp.float32(0.0)
                        # 4. Extra stram stoppbalans (|pitch| <= 4°, |vx| <= 0,06 m/s vid v_cmd=0)
                        stopp_pitch_skarp = -34.0 * ar_stopp * (jp.maximum(jp.float32(0.0), jp.abs(pitch_rad) - jp.float32(0.07)) ** 2)
                        hoft_studs_straff = hoft_studs_straff + kryp_neg + kryp_pitch + kryp_fart + rygg_res_straff + svans_p_straff + stopp_pitch_skarp
                    if self._alt7247_v3_robust:
                        # Alt 7247 V3 / Alt 7250 R3 + Alt 7356: inbyggd ledmarginal + exakt samma fot+tå-mätning!
                        q_j = out.data.qpos[7:]
                        lo_m = jp.maximum(jp.float32(0.0), (self._jlo_jp + jp.float32(0.045)) - q_j)
                        hi_m = jp.maximum(jp.float32(0.0), q_j - (self._jhi_jp - jp.float32(0.045)))
                        led_marg_straff = -22.0 * jp.sum((lo_m ** 2 + hi_m ** 2) * self._ben_led_mask)
                        tot_f_bw2 = f_v_bw_m + f_h_bw_m
                        mjuk_bw_v3 = -10.0 * (jp.maximum(jp.float32(0.0), tot_f_bw2 - jp.float32(2.75)) ** 2)
                        hoft_studs_straff = hoft_studs_straff + led_marg_straff + mjuk_bw_v3
                    if self._alt7250_r3_genombrott:
                        # 1. Bergfast 5 s stillastående (Astra-krav: <=0,05 m/s, <=5°, 0 sidodrift, 100 % 2f!)
                        ar_stilla = (jp.abs(out.info["command"][0]) < jp.float32(0.06)).astype(jp.float32)
                        stilla_perfekt = ar_stilla * (
                            har_nagot_stod * 6.5 * jp.exp(-35.0 * (vx_lok ** 2 + vy_lok ** 2) - 40.0 * (pitch_rad ** 2 + roll_rad ** 2) - 6.0 * (w_lok[0] ** 2 + w_lok[1] ** 2))
                            - 16.0 * jp.maximum(jp.float32(0.0), jp.abs(vx_lok) - jp.float32(0.03))
                            - 14.0 * jp.maximum(jp.float32(0.0), jp.abs(vy_lok) - jp.float32(0.03))
                            - 50.0 * (jp.maximum(jp.float32(0.0), jp.abs(pitch_rad) - jp.float32(0.05)) ** 2)
                        )
                        # 2. Äkta bakåtgång (v_cmd < -0,10 m/s): belöna negativ vx_lok!
                        ar_bak_cmd = (out.info["command"][0] < jp.float32(-0.10)).astype(jp.float32)
                        bak_bonus = ar_bak_cmd * (5.5 * jp.exp(-4.0 * ((vx_lok - out.info["command"][0]) ** 2)))
                        # 3. Starkare toppfartsspårning i rusning (>3,2 m/s) så S5 når 4,2–4,5 m/s!
                        ar_topp = (out.info["command"][0] > jp.float32(3.2)).astype(jp.float32)
                        topp_bonus = ar_topp * (4.0 * jp.exp(-2.2 * ((vx_lok - out.info["command"][0]) ** 2)))
                        hoft_studs_straff = hoft_studs_straff + stilla_perfekt + bak_bonus + topp_bonus
                    if self._alt7251_r4_perfekt:
                        # Alt 7251 R4 + Alt 7356 (CODEX 4562-4564):
                        # Gemensam fot+tå-mätning per sida (V/H), noll falsk symmetribonus och noll falsk balansbelöning i luften!
                        ar_st4 = ((jp.abs(out.info["command"][0]) < jp.float32(0.06)) & (~ar_huk8)).astype(jp.float32)
                        f_v_bw4 = f_v_bw_m
                        f_h_bw4 = f_h_bw_m
                        v_xy_mag = jp.sqrt(vx_lok ** 2 + vy_lok ** 2 + jp.float32(1e-8))
                        stod_faktor4 = har_bada_stod * jp.clip(
                            jp.minimum(f_v_bw4, f_h_bw4) / jp.float32(0.25),
                            jp.float32(0.0),
                            jp.float32(1.0),
                        )
                        symmetri_bonus4 = jp.float32(3.0) * stod_faktor4 * jp.exp(-jp.float32(6.0) * ((f_v_bw4 - f_h_bw4) ** 2))
                        stilla_r4 = ar_st4 * (
                            har_nagot_stod * 12.0 * jp.exp(-75.0 * (vx_lok ** 2 + vy_lok ** 2) - 160.0 * ((pitch_rad + jp.float32(0.02)) ** 2 + roll_rad ** 2) - 14.0 * (w_lok[0] ** 2 + w_lok[1] ** 2 + w_lok[2] ** 2))
                            - 160.0 * (jp.maximum(jp.float32(0.0), jp.abs(pitch_rad + jp.float32(0.02)) - jp.float32(0.04)) ** 2)
                            - 36.0 * jp.maximum(jp.float32(0.0), v_xy_mag - jp.float32(0.025))
                            + symmetri_bonus4
                        )
                        symmetri_bonus4_m = ar_st4 * symmetri_bonus4
                        stilla_r4_m = stilla_r4
                        # 2. Äkta bakåtgång (v_cmd <= -0,15 m/s) med omvänd gångfas + växelvisa fotlyft!
                        ar_bak4 = (out.info["command"][0] <= jp.float32(-0.15)).astype(jp.float32)
                        bak_w = jp.float32(26.0 if self._alt7268_r8_perfekt else 12.0)
                        bak_r4 = ar_bak4 * (bak_w * jp.exp(-5.0 * ((vx_lok - out.info["command"][0]) ** 2)) - 14.0 * jp.maximum(jp.float32(0.0), vx_lok + jp.float32(0.15)))
                        if self._alt7268_r8_perfekt:
                            # Belöna växelvist fotlyft vid bakåtgång (inte fastklistrat 97 % dubbelstöd!)
                            enfot_bak = ((f_v_bw4 > jp.float32(0.10)) ^ (f_h_bw4 > jp.float32(0.10))).astype(jp.float32)
                            bak_r4 = bak_r4 + ar_bak4 * (4.5 * enfot_bak - 4.0 * (vy_lok ** 2))
                            # 3. DJUP BALANSERAD DRICKHUKNING (ar_huk8: [0, 0, +0,80] -> nosspets ner till vattenyta <= 0,30 m, 100 % 2f!)
                            hm_h8 = out.data.xmat[self._huvud_body_id].reshape(3, 3)
                            nos_z8 = out.data.xpos[self._huvud_body_id, 2] + jp.float32(1.15) * hm_h8[2, 0]
                            backen_z8 = out.data.xpos[self._backen_id, 2]
                            bada_fot8 = ((f_v_bw4 > jp.float32(0.15)) & (f_h_bw4 > jp.float32(0.15))).astype(jp.float32)
                            huk_r8 = ar_huk8_f * (
                                28.0 * jp.exp(-2.8 * ((nos_z8 - jp.float32(0.24)) ** 2))
                                + 10.0 * jp.exp(-3.0 * ((backen_z8 - jp.float32(2.05)) ** 2))
                                + 10.0 * bada_fot8 * jp.exp(-40.0 * (vx_lok ** 2 + vy_lok ** 2) - 40.0 * (roll_rad ** 2))
                                - 24.0 * jp.maximum(jp.float32(0.0), v_xy_mag - jp.float32(0.05))
                                - 45.0 * (jp.maximum(jp.float32(0.0), jp.abs(roll_rad) - jp.float32(0.12)) ** 2)
                                - 25.0 * jp.maximum(jp.float32(0.0), jp.float32(0.12) - nos_z8)
                            )
                        else:
                            huk_r8 = jp.float32(0.0)
                        # 4. Dämpa 3 Hz "symaskins-nickning" i rusning + mjuk symmetrisk fotlandning!
                        osc_damp_r4 = -5.5 * (1.0 - ar_huk8_f) * (w_lok[1] ** 2) - 2.5 * (w_lok[0] ** 2)
                        hoft_studs_straff = hoft_studs_straff + stilla_r4 + bak_r4 + huk_r8 + osc_damp_r4
                    add_r = add_r + roll_straff + pitch_all_straff + w_damp + vlat_straff + uppratt_bonus + all_fart_bonus + hoft_studs_straff + stopp_extra
                elif self._alt7216_maxformaga:
                    # Skärpt stopp (<=0,12 m/s), stark maxfartsspårning upp till 4,96 m/s och dämpad vertikal höftstuds (långa kliv i stället för trippande/skutt!)
                    stopp_extra = ar_stopp * (
                        har_nagot_stod * 2.5 * jp.exp(-12.0 * (vx_lok ** 2) - 14.0 * (pitch_rad ** 2) - 14.0 * (roll_rad ** 2))
                        - 6.0 * jp.maximum(jp.float32(0.0), jp.abs(vx_lok) - jp.float32(0.10))
                    )
                    rus_bonus = 6.5 * ar_rus * jp.exp(-1.8 * ((vx_lok - v_cmd_abs) ** 2))
                    hoft_studs_straff = -2.2 * ar_rus * (v_lok[2] ** 2)
                    add_r = add_r + roll_straff + pitch_all_straff + w_damp + vlat_straff + uppratt_bonus + rus_bonus + hoft_studs_straff + stopp_extra
                else:
                    rus_bonus = 4.0 * ar_rus * jp.exp(-2.5 * ((vx_lok - v_cmd_abs) ** 2))
                    add_r = add_r + roll_straff + pitch_all_straff + w_damp + vlat_straff + uppratt_bonus + rus_bonus
                # Skärpt fallspärr: avsluta direkt vid |pitch| > 45° (55° vid drickhukning!) eller |roll| > 45°!
                _p_lim = jp.where(ar_huk8, jp.float32(0.96), jp.float32(0.785))
                tippat = (jp.abs(pitch_rad) > _p_lim) | (jp.abs(roll_rad) > jp.float32(0.785))
                out = out.replace(done=jp.where(tippat, jp.float32(1.0), out.done))
            out = out.replace(reward=out.reward + add_r)

        # Alt 7356 (CODEX 4562/4565): spåra icke-ändliga värden (NaN/Inf) i observationer, belöning, fotkrafter och fysiktillstånd
        icke_andlig = (
            (~jp.isfinite(out.reward))
            | jp.any(~jp.isfinite(out.obs))
            | (~jp.isfinite(f_v_bw_m))
            | (~jp.isfinite(f_h_bw_m))
            | jp.any(~jp.isfinite(out.data.qpos))
            | jp.any(~jp.isfinite(out.data.qvel))
            | jp.any(~jp.isfinite(out.data.sensordata))
        )
        metrics_ny = dict(out.metrics)
        metrics_ny["sparr/icke_andlig"] = icke_andlig.astype(jp.float32)
        metrics_ny["sparr/symmetri_bonus4"] = symmetri_bonus4_m
        metrics_ny["sparr/stilla_r4"] = stilla_r4_m
        out = out.replace(
            done=jp.where(icke_andlig, jp.float32(1.0), out.done),
            metrics=metrics_ny,
        )
        return out
