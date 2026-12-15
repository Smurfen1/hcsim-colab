#!/usr/bin/env python3
"""Alt 4858 (Rorelser): Tyrannosaurus rex på komplett Astras P0-grund (Alt 4853/4855) med
EXAKT SPEGELSYMMETRISK POLICY pi_sym(o) = 0.5 * (f(o) + S_a f(S_o o)) i 500 Hz styv MuJoCo C!

Använder:
- P0.1 XML (Tyrannosaurus_alt4855_p0.xml): inertiafromgeom=false, explicit 3D-tröghet via parallellaxelsatsen,
  rygg_fram rulltröghet 627,9 kg*m2 (var 0,85), exakt 0,000000 V/H-spegelsymmetri.
- P0.2 Förlaga (Tyrannosaurus_ref_ga_balanserad_alt4855.npz): -4,5° inåtvinkling, 0/128 rutor utanför statisk
  stödpolygon, 0,000000 rad V/H-spegelsymmetri, 3,9° lår-marginal, forlage_koll 8/8 GRÖN.
- P0.3 Styrning & belöning: ledvis_act_scale=True (ingen fot-roll-klippning), komplett positiv_exp_beloning=True
  (med sidofartsbroms vy, V/H-kontaktasymmetri, angvel/vz/momentdämpning och kontaktkrav på glidpoäng).
- P0.4 Slutgrind: 4 fördefinierade 20 s scenarier + Astras 11-punkts maskingrind (grind_symmetri_alt4855.py)!
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import pickle
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as brax_ppo
from mujoco_playground._src import wrapper as pg_wrapper

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
_VERK_LOKAL = "/home/hakan/sandbox/pi-rorelser/n10/varelser-ue/verktyg/trex_traningslager_alt3471"
if os.path.isdir(_VERK_LOKAL):
    sys.path.insert(1, _VERK_LOKAL)

import alt4759_art_miljo as am
import forlage_koll as fk
import grind_symmetri_alt4855 as gs
import pilot_playground_alt3716 as pp
from miljo_gemensam import interpolera_q_ref

FORVANTAD_REF_SHA256 = "2b9a427779f9304ea24d79eb296c70d1ca914182b7c6ffaf7ef35a36607bc724"
SIM_DT = 0.002


def _wrap_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def bygg_obs_spegel_karta(env: pp.DinoPlaygroundEnv) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bygger exakta involutiva spegelkartor (o_perm, o_sign, a_perm, a_sign) för DinoPlaygroundEnv._get_obs()."""
    nu = int(env.action_size)
    a_perm = np.array(env._spegel_act_perm, dtype=np.int32)
    a_sign = np.array(env._spegel_act_sign, dtype=np.float32)
    n_fot = len(env._foot_site_ids)

    o_perm = []
    o_sign = []
    # [0:3] grav: [gx, -gy, gz]
    o_perm.extend([0, 1, 2]); o_sign.extend([1.0, -1.0, 1.0])
    # [3:6] linvel: [vx, -vy, vz]
    o_perm.extend([3, 4, 5]); o_sign.extend([1.0, -1.0, 1.0])
    # [6:9] angvel: [-wx, +wy, -wz]
    o_perm.extend([6, 7, 8]); o_sign.extend([-1.0, 1.0, -1.0])
    # [9 : 9+nu] q_rel
    base = 9
    o_perm.extend((base + a_perm).tolist()); o_sign.extend(a_sign.tolist())
    # [9+nu : 9+2*nu] qd
    base += nu
    o_perm.extend((base + a_perm).tolist()); o_sign.extend(a_sign.tolist())
    # [9+2*nu : 9+3*nu] last_act
    base += nu
    o_perm.extend((base + a_perm).tolist()); o_sign.extend(a_sign.tolist())
    # phase_obs = [sin(phase), cos(phase)]
    base += nu
    if n_fot == 2:
        p_fot = [1, 0]
    else:
        # [FR, FL, RR, RL] -> [FL, FR, RL, RR]
        p_fot = [1, 0, 3, 2]
    o_perm.extend([base + i for i in p_fot]); o_sign.extend([1.0] * n_fot)
    base += n_fot
    o_perm.extend([base + i for i in p_fot]); o_sign.extend([1.0] * n_fot)
    base += n_fot
    # cmd_obs = [v_cmd/v_norm, yaw_err, wz_cmd] -> [+1, -1, -1]
    o_perm.extend([base, base + 1, base + 2]); o_sign.extend([1.0, -1.0, -1.0])

    o_perm_np = np.array(o_perm, dtype=np.int32)
    o_sign_np = np.array(o_sign, dtype=np.float32)
    assert len(o_perm_np) == int(env.observation_size), f"obs_dim mismatch {len(o_perm_np)} vs {env.observation_size}"
    # Verifiera exakt involution: S_o(S_o(x)) == x och S_a(S_a(y)) == y
    rng = np.random.default_rng(4858)
    xo = rng.normal(size=(len(o_perm_np),)).astype(np.float32)
    assert float(np.max(np.abs((xo[o_perm_np] * o_sign_np)[o_perm_np] * o_sign_np - xo))) < 1e-6
    xa = rng.normal(size=(nu,)).astype(np.float32)
    assert float(np.max(np.abs((xa[a_perm] * a_sign)[a_perm] * a_sign - xa))) < 1e-6
    return o_perm_np, o_sign_np, a_perm, a_sign


def make_symmetric_ppo_networks(
    observation_size: int,
    action_size: int,
    o_perm: np.ndarray,
    o_sign: np.ndarray,
    a_perm: np.ndarray,
    a_sign: np.ndarray,
    **kwargs,
):
    """Astras avsnitt 5: Exakt speglingsekvivariant PPO-nätverk pi_sym(o) = 0.5 * [f(o) + S_a f(S_o o)].
    Garanterar algebraiskt att vänster och höger ben är 100 % spegelsymmetriska genom hela träningen!"""
    base_net = ppo_networks.make_ppo_networks(observation_size, action_size, **kwargs)
    op = jp.array(o_perm, dtype=jp.int32)
    osg = jp.array(o_sign, dtype=jp.float32)
    ap = jp.array(a_perm, dtype=jp.int32)
    asg = jp.array(a_sign, dtype=jp.float32)

    orig_pol_apply = base_net.policy_network.apply
    orig_val_apply = base_net.value_network.apply

    def sym_pol_apply(normalizer_params, policy_params, obs):
        obs_m = obs[..., op] * osg
        out1 = orig_pol_apply(normalizer_params, policy_params, obs)
        out2 = orig_pol_apply(normalizer_params, policy_params, obs_m)
        loc1, scale1 = jp.split(out1, 2, axis=-1)
        loc2, scale2 = jp.split(out2, 2, axis=-1)
        loc_sym = 0.5 * (loc1 + loc2[..., ap] * asg)
        # Standardavvikelse (log/softplus-param) permuteras V<->H utan teckenbyte!
        scale_sym = 0.5 * (scale1 + scale2[..., ap])
        return jp.concatenate([loc_sym, scale_sym], axis=-1)

    def sym_val_apply(normalizer_params, value_params, obs):
        obs_m = obs[..., op] * osg
        return 0.5 * (
            orig_val_apply(normalizer_params, value_params, obs)
            + orig_val_apply(normalizer_params, value_params, obs_m)
        )

    pol_net = base_net.policy_network.__class__(init=base_net.policy_network.init, apply=sym_pol_apply)
    val_net = base_net.value_network.__class__(init=base_net.value_network.init, apply=sym_val_apply)
    return base_net.replace(policy_network=pol_net, value_network=val_net)


def kor_utvardering_med_11punktsgrind(
    env: am.Alt4759ArtEnv,
    infer_fn,
    scenarier: list[tuple[float, float, float, float, float]],
    knuff_tider_dv: list[tuple[int, float]] | None = None,
    p90_grans: float = 0.12,
    max_flyg_pct: float = 2.0,
    z_min_grans_m: float = -0.0085,
    kor_11punktsgrind: bool = False,
    fro_bas: int = 4858,
) -> dict:
    """20,0 s (1 000 steg @ 50 Hz) deterministisk 500 Hz MuJoCo C-utvärdering + Astras 11-punkts maskingrind."""
    m = env.mj_model
    d = mujoco.MjData(m)
    act_namn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(m.nu)]
    idx = {nm: i for i, nm in enumerate(act_namn)}
    q_ref_tab = np.array(env._q_ref_tab, dtype=np.float64)
    dq_ref_tab = np.array(env._dq_ref_tab, dtype=np.float64)
    z_start_tab = np.array(env._z_start_ref_tab, dtype=np.float64)
    q_ref_mean = np.mean(q_ref_tab, axis=0)
    orig_pose = np.array(env._orig_pose, dtype=np.float64)
    default_pose = np.array(env._default_pose, dtype=np.float64)
    grav_ff = np.array(env._q_grav_ff_np, dtype=np.float64)
    act_scale = np.array(env._act_scale, dtype=np.float64)
    lowers = np.array(env._lowers, dtype=np.float64)
    uppers = np.array(env._uppers, dtype=np.float64)
    spets_ids = np.array(env._foot_site_ids)
    hal_ids = np.array(env._foot_hal_ids)
    base_phase = np.array(env._base_phase, dtype=np.float64)
    dt = float(env.dt)
    substeps = int(env.n_substeps)
    ref_v = float(env._ref_v)
    ref_cykel = float(env._ref_cykel_s)
    v_norm = float(env._config.cmd_v_norm)
    kontakt_m = 0.003 * float(env._hoft_m)
    n_ref = q_ref_tab.shape[0]
    n_steg = 1000
    warmup = 50
    mg_1pct = 0.01 * float(np.sum(m.body_mass)) * 9.81
    bid_fv = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bak_fot_V")
    bid_fh = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bak_fot_H")

    fron_res = []
    for fr, (v_mal, wz_mal, krav_yaw, v_lo, v_hi) in enumerate(scenarier):
        rng_np = np.random.default_rng(fro_bas + fr)
        i0 = int(round((fr / float(max(1, len(scenarier)))) * n_ref)) % n_ref
        fas0 = i0 / float(n_ref)
        mujoco.mj_resetData(m, d)
        d.qpos[:] = np.array(env._init_q, dtype=np.float64)
        d.qpos[2] = float(z_start_tab[i0])
        d.qpos[7:] = q_ref_tab[i0] + rng_np.normal(0.0, 0.004, size=m.nu)
        d.qvel[:] = 0.0
        v_start = float(min(v_mal, max(1.3, ref_v)))
        d.qvel[0] = v_start
        d.qvel[6:] = dq_ref_tab[i0] * (abs(v_start) / max(0.3, ref_v))
        d.ctrl[:] = np.clip(q_ref_tab[i0] + grav_ff, lowers, uppers)
        mujoco.mj_forward(m, d)

        phase = np.mod(base_phase + 2.0 * math.pi * fas0 + math.pi, 2.0 * math.pi) - math.pi
        last_act = np.zeros(m.nu, dtype=np.float64)
        prev_fxy = 0.5 * (d.site_xpos[spets_ids, :2] + d.site_xpos[hal_ids, :2])
        target_yaw = 0.0
        prev_yaw = 0.0
        tot_yaw_rad = 0.0
        glid_per_fot = [[], []]
        stod_rutor = [0, 0]
        impuls_fz = [0.0, 0.0]
        stod_kraft_rutor = [0, 0]
        klipp_per_led = np.zeros(m.nu, dtype=np.int64)
        flyg_rutor = 0
        z_min = float("inf")
        vs, huvs = [], []
        tel_rader = []
        steg = 0
        key = jax.random.PRNGKey(fro_bas + fr)

        for s in range(n_steg):
            if knuff_tider_dv:
                for ks, dv_y in knuff_tider_dv:
                    if s == ks:
                        d.qvel[1] += dv_y

            mat = d.xmat[env._backen_id].reshape(3, 3)
            grav = mat[2, :]
            linvel = mat.T @ d.qvel[:3]
            angvel = d.qvel[3:6]
            yaw_now = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
            yaw_err = _wrap_pi(yaw_now - target_yaw)
            q_rel = d.qpos[7:] - default_pose
            qd = d.qvel[6:] * 0.2
            phase_obs = np.concatenate([np.sin(phase), np.cos(phase)])
            cmd_obs = np.array([v_mal / max(0.5, v_norm), yaw_err, wz_mal], dtype=np.float32)
            obs = np.clip(
                np.concatenate([grav, linvel * 0.5, angvel * 0.25, q_rel, qd, last_act, phase_obs, cmd_obs]).astype(np.float32),
                -10.0, 10.0,
            )
            act, _ = infer_fn(jp.array(obs), key)
            act_filt = 0.5 * np.clip(np.asarray(act, dtype=np.float64), -1.0, 1.0) + 0.5 * last_act
            last_act = act_filt
            fas_01 = ((float(phase[0]) + math.pi) / (2.0 * math.pi)) % 1.0
            q_base = interpolera_q_ref(fas_01, q_ref_tab, q_ref_mean, orig_pose, abs(v_mal), ref_v, np, ramp=1.0)
            ctrl_oklippt = q_base + grav_ff + act_filt * act_scale
            ctrl_klippt = np.clip(ctrl_oklippt, lowers, uppers)
            if s >= warmup:
                klipp_per_led += (np.abs(ctrl_oklippt - ctrl_klippt) > 1e-4)
            d.ctrl[:] = ctrl_klippt

            fz_steg = [0.0, 0.0]
            for _ in range(substeps):
                mujoco.mj_step(m, d)
                # Mät verklig vertikal markkraft (Astras krav: F_z > 0,01 mg)
                for ci in range(d.ncon):
                    con = d.contact[ci]
                    b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
                    if bid_fv in (b1, b2) or bid_fh in (b1, b2):
                        cf = np.zeros(6, dtype=np.float64)
                        mujoco.mj_contactForce(m, d, ci, cf)
                        fn = max(0.0, float(cf[0]))
                        if bid_fv in (b1, b2):
                            fz_steg[0] += fn / substeps
                        if bid_fh in (b1, b2):
                            fz_steg[1] += fn / substeps
            steg += 1

            mat2 = d.xmat[env._backen_id].reshape(3, 3)
            lv = mat2.T @ d.qvel[:3]
            yaw2 = math.atan2(float(mat2[1, 0]), float(mat2[0, 0]))
            tot_yaw_rad += _wrap_pi(yaw2 - prev_yaw)
            prev_yaw = yaw2
            target_yaw = _wrap_pi(target_yaw + wz_mal * dt)

            huv_z = float(d.site_xpos[env._huvud_id, 2])
            fz = np.minimum(d.site_xpos[spets_ids, 2], d.site_xpos[hal_ids, 2])
            fxy = 0.5 * (d.site_xpos[spets_ids, :2] + d.site_xpos[hal_ids, :2])
            fv = np.linalg.norm(fxy - prev_fxy, axis=-1) / dt
            prev_fxy = fxy.copy()
            if s >= warmup:
                vs.append(float(lv[0]))
                huvs.append(100.0 * huv_z / max(0.2, env._huvud_z_ref))
                z_min = min(z_min, float(fz.min()))
                cs = [float(fz[i]) <= kontakt_m for i in range(2)]
                if not any(cs):
                    flyg_rutor += 1
                for fi, ci in enumerate(cs):
                    if ci:
                        stod_rutor[fi] += 1
                        glid_per_fot[fi].append(float(fv[fi]))
                    if fz_steg[fi] > mg_1pct:
                        stod_kraft_rutor[fi] += 1
                    impuls_fz[fi] += fz_steg[fi] * dt
                if kor_11punktsgrind:
                    fmid = 0.5 * (d.site_xpos[spets_ids] + d.site_xpos[hal_ids])
                    fv_lok = mat2.T @ (fmid[0] - d.xpos[env._backen_id])
                    fh_lok = mat2.T @ (fmid[1] - d.xpos[env._backen_id])
                    tel_rader.append({
                        "yaw_deg": math.degrees(_wrap_pi(yaw2 - target_yaw)),
                        "roll_deg": math.degrees(math.atan2(float(mat2[2, 1]), float(mat2[2, 2]))),
                        "vy": float(lv[1]),
                        "fot_V_lok": fv_lok.tolist(),
                        "fot_H_lok": fh_lok.tolist(),
                        "V_lar_pry": [math.degrees(d.qpos[7 + idx[f"act_bak_lar_V_{k}"]]) for k in ("pitch", "roll", "yaw")],
                        "H_lar_pry": [math.degrees(d.qpos[7 + idx[f"act_bak_lar_H_{k}"]]) for k in ("pitch", "roll", "yaw")],
                        "V_skank_fot": [math.degrees(d.qpos[7 + idx[k]]) for k in ("act_bak_skank_V_pitch", "act_bak_fot_V_pitch", "act_bak_fot_V_roll")],
                        "H_skank_fot": [math.degrees(d.qpos[7 + idx[k]]) for k in ("act_bak_skank_H_pitch", "act_bak_fot_H_pitch", "act_bak_fot_H_roll")],
                    })

            v_ratio = abs(v_mal) / max(0.3, ref_v)
            freq_scale = math.sqrt(v_ratio) if v_ratio > 1.0 else v_ratio
            freq = freq_scale / max(0.3, ref_cykel)
            phase = np.mod(phase + 2.0 * math.pi * dt * freq + math.pi, 2.0 * math.pi) - math.pi
            if (
                d.xpos[env._backen_id, 2] < 0.60 * env._hoft_z_ref
                or mat2[2, 2] < 0.65
                or huv_z < 0.35 * env._huvud_z_ref
                or np.isnan(d.qpos).any()
            ):
                break

        n_matt = max(1, steg - warmup)
        p90s = [round(float(np.percentile(g, 90)), 4) if g else 99.0 for g in glid_per_fot]
        stods = [round(float(sr / n_matt), 4) for sr in stod_rutor]
        flyg_pct = round(100.0 * flyg_rutor / n_matt, 2)
        v_snitt = float(np.mean(vs)) if vs else 0.0
        tot_yaw_grad = round(math.degrees(tot_yaw_rad), 1)
        yaw_ok = (tot_yaw_grad >= krav_yaw) if krav_yaw > 0 else ((tot_yaw_grad <= krav_yaw) if krav_yaw < 0 else True)

        grind11 = None
        if kor_11punktsgrind:
            # Trimma till exakt hela fascykler efter insvängning (enligt Astras spec!)
            cykel_steg = max(20, int(round(ref_cykel / dt)))
            n_hela = (len(tel_rader) // cykel_steg) * cykel_steg
            klipp_max = float(np.max(klipp_per_led)) / n_matt
            grind11 = gs.granska_rak_gang(
                tel_rader[:n_hela] if n_hela >= cykel_steg else tel_rader,
                klipp_andel_max=klipp_max,
                stod_v=stod_kraft_rutor[0] / n_matt,
                stod_h=stod_kraft_rutor[1] / n_matt,
                impuls_v=impuls_fz[0],
                impuls_h=impuls_fz[1],
                fall_eller_nan=(0 if steg == n_steg else 1),
                warmup=0,
            )

        if knuff_tider_dv:
            ok = bool(steg == n_steg and v_snitt >= v_lo)
        else:
            ok = bool(
                steg == n_steg
                and (v_lo <= v_snitt <= v_hi)
                and yaw_ok
                and flyg_pct <= max_flyg_pct
                and max(p90s) <= p90_grans
                and min(stods) >= 0.40
                and z_min >= z_min_grans_m
                and (grind11["godkand"] if grind11 is not None else True)
            )
        fron_res.append({
            "fro": fr,
            "v_mal": v_mal,
            "wz_mal": wz_mal,
            "steg": steg,
            "v_snitt": round(v_snitt, 3),
            "tot_yaw_grad": tot_yaw_grad,
            "p90_m_s": p90s,
            "stod_andel": stods,
            "flyg_pct": flyg_pct,
            "z_min_cm": round(100.0 * z_min, 2),
            "huv_pct": round(float(np.mean(huvs)) if huvs else 0.0, 1),
            "grind11": grind11,
            "ok": ok,
        })

    return {
        "n_fron": len(scenarier),
        "klara_20s": sum(1 for r in fron_res if r["steg"] == n_steg),
        "klara_allt": sum(1 for r in fron_res if r["ok"]),
        "klara_grind11": sum(1 for r in fron_res if (r["grind11"] and r["grind11"]["godkand"])),
        "fron": fron_res,
    }


def main():
    torrprov = "--torrprov" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    timesteps = int(args[0]) if len(args) > 0 else 25_000_000
    num_envs = int(args[1]) if len(args) > 1 else 1024
    lr = 2.0e-4
    ent = 0.003
    for a in sys.argv[1:]:
        if a.startswith("--lr="):
            lr = float(a.split("=", 1)[1])
        elif a.startswith("--ent="):
            ent = float(a.split("=", 1)[1])

    xml_path = os.path.join(DIR, "Tyrannosaurus_alt4855_p0.xml")
    map_path = os.path.join(DIR, "Tyrannosaurus_mappning.json")
    ref_ga = os.path.join(DIR, "Tyrannosaurus_ref_ga_balanserad_alt4855.npz")
    sha_ref = hashlib.sha256(open(ref_ga, "rb").read()).hexdigest()
    print("=== Alt 4858 (Rorelser): T. rex P0 (3D-tröghet, balanserad förlaga, EXAKT spegelsymmetrisk PPO, 11-punkts grind) ===", flush=True)
    print(f"JAX devices: {jax.devices()} | ref_sha256={sha_ref}", flush=True)
    assert sha_ref == FORVANTAD_REF_SHA256, f"Fel ref sha256: {sha_ref}"

    fk_res = fk.krava_gron_forlaga("Tyrannosaurus", map_path, xml_path, ref_ga)
    print(f"[SPÄRR 1 GRÖN] forlage_koll 8/8 | p90_max={fk_res['fotglid_p90_max_m_s']:.5f} m/s", flush=True)

    map_doc = json.load(open(map_path, encoding="utf-8"))
    map_doc["xml"] = xml_path
    cfg_train = am.make_alt4759_art_config(
        ar_fyrbent=False, v_min=0.80, v_max=2.50, sim_dt=SIM_DT,
        wz_max=0.35, cmd_v_norm=1.60, aktivera_knuff=True, knuff_min=0.50, knuff_max=1.00,
    )
    cfg_eval = am.make_alt4759_art_config(
        ar_fyrbent=False, v_min=0.80, v_max=2.50, sim_dt=SIM_DT,
        wz_max=0.35, cmd_v_norm=1.60, aktivera_knuff=False,
    )
    env = am.Alt4759ArtEnv(map_doc, cfg_train, ref_ga_path=ref_ga, anvand_ref_residual=True)
    eval_env = am.Alt4759ArtEnv(map_doc, cfg_eval, ref_ga_path=ref_ga, anvand_ref_residual=True)
    o_perm, o_sign, a_perm, a_sign = bygg_obs_spegel_karta(env)

    # SPÄRR 2: K1 CPU-nollprov
    ok_k1 = pp.k1_cpu_nollprov(env, "Tyrannosaurus_P0_500Hz", 1.30)
    assert ok_k1, "STOPP: K1 CPU-nollprov RÖD!"

    # SPÄRR 3: MJX 8x5 0 NaN + bevis på exakt speglingsekvivarians hos SymmetricPPONetworks!
    k_b = jax.random.split(jax.random.PRNGKey(4858), 8)
    sb = jax.jit(jax.vmap(env.reset))(k_b)
    step_b = jax.jit(jax.vmap(env.step))
    z_a = jp.zeros((8, env.action_size), dtype=jp.float32)
    for _ in range(5):
        sb = step_b(sb, z_a)
        assert bool(jp.all(jp.isfinite(sb.data.qpos))) and bool(jp.all(jp.isfinite(sb.reward))) and bool(jp.all(jp.isfinite(sb.obs)))

    make_networks = functools.partial(
        make_symmetric_ppo_networks,
        o_perm=o_perm, o_sign=o_sign, a_perm=a_perm, a_sign=a_sign,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )
    test_net = make_networks(env.observation_size, env.action_size)
    p_init = test_net.policy_network.init(jax.random.PRNGKey(0))
    obs_t = jax.random.normal(jax.random.PRNGKey(1), (4, env.observation_size))
    obs_tm = obs_t[:, o_perm] * o_sign
    loc_t = jp.split(test_net.policy_network.apply(None, p_init, obs_t), 2, axis=-1)[0]
    loc_tm = jp.split(test_net.policy_network.apply(None, p_init, obs_tm), 2, axis=-1)[0]
    sym_err = float(jp.max(jp.abs(loc_tm - loc_t[:, a_perm] * a_sign)))
    assert sym_err < 1e-5, f"STOPP: Policyn ej speglingsekvivariant! err={sym_err}"
    print(f"[SPÄRR 3 MJX + SPEGELSYMMETRI GRÖN] obs={env.observation_size} act={env.action_size} sym_err={sym_err:.2e} rew5={float(jp.mean(sb.reward)):+.4f}", flush=True)

    if torrprov:
        r0 = kor_utvardering_med_11punktsgrind(
            env, lambda o, k: (jp.zeros(env.action_size), None),
            [(1.30, 0.0, 0.0, 1.10, 1.50)], kor_11punktsgrind=True, fro_bas=4858,
        )
        print(f"[SPÄRR 4 FÖRE-TRÄNING RÖDPROV] ok={r0['fron'][0]['ok']} steg={r0['fron'][0]['steg']}", flush=True)
        assert not r0["fron"][0]["ok"], "STOPP: Grinden måste kunna bli RÖD före träning!"
        print("ALT4858_TREX_P0_TORRPROV_GRON_OK", flush=True)
        return

    t0 = time.time()
    out_best = os.path.join(DIR, "trex_alt4858_p0_best_params.pkl")
    out_last = os.path.join(DIR, "trex_alt4858_p0_last_params.pkl")
    meta_path = os.path.join(DIR, "trex_alt4858_p0_colab_meta.json")
    best_rew = [-1e9]
    best_step = [0]
    hist = []

    def progress(num_steps, metrics):
        rew = float(metrics.get("eval/episode_reward", 0.0))
        elen = float(metrics.get("eval/avg_episode_length", 0.0))
        hist.append({"step": int(num_steps), "tid_s": round(time.time() - t0, 1), "eval_reward": round(rew, 3), "avg_ep_len": round(elen, 1)})
        print(f"  [alt4858-trex-p0] step={num_steps:>10,d} ({time.time()-t0:5.0f}s) eval_rew={rew:+8.2f} ep_len={elen:5.1f}", flush=True)

    def save_ckpt(current_step, make_policy, params):
        tmp = out_last + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(params, f)
        os.replace(tmp, out_last)
        cur_rew = hist[-1]["eval_reward"] if hist else -1e9
        if cur_rew >= best_rew[0] or not os.path.isfile(out_best):
            best_rew[0] = cur_rew
            best_step[0] = int(current_step)
            tmp_b = out_best + ".tmp"
            with open(tmp_b, "wb") as f:
                pickle.dump(params, f)
            os.replace(tmp_b, out_best)
        json.dump(
            {
                "alt": "Alt 4858 (T. rex P0 + exakt spegelsymmetrisk PPO + 11-punkts maskingrind)",
                "art": "Tyrannosaurus",
                "obs_dim": int(env.observation_size),
                "action_dim": int(env.action_size),
                "sim_dt": SIM_DT,
                "timesteps": int(current_step),
                "target_timesteps": timesteps,
                "best_step": best_step[0],
                "best_eval_reward": best_rew[0],
                "tid_s": round(time.time() - t0, 1),
                "hist": hist,
            },
            open(meta_path, "w", encoding="utf-8"),
            indent=2,
            ensure_ascii=False,
        )

    make_inf, params, _ = brax_ppo.train(
        environment=env,
        eval_env=eval_env,
        wrap_env_fn=pg_wrapper.wrap_for_brax_training,
        num_timesteps=timesteps,
        num_evals=26,
        reward_scaling=1.0,
        episode_length=500,
        normalize_observations=True,
        action_repeat=1,
        unroll_length=20,
        num_minibatches=32,
        num_updates_per_batch=4,
        discounting=0.985,
        learning_rate=lr,
        entropy_cost=ent,
        num_envs=num_envs,
        batch_size=256,
        network_factory=make_networks,
        progress_fn=progress,
        policy_params_fn=save_ckpt,
        seed=4858,
    )
    save_ckpt(timesteps, make_inf, params)
    print(f"  [alt4858-trex-p0] TRÄNING KLAR på {time.time()-t0:.1f} s | best_rew={best_rew[0]:+.2f}", flush=True)

    # 4 fördefinierade 20 s slutprov + Astras 11-punkts maskingrind på rak gång!
    utfall = {}
    for etikett, pkl_p in (("best", out_best), ("last", out_last)):
        inf = jax.jit(make_inf(pickle.load(open(pkl_p, "rb")), deterministic=True))
        r_rak = kor_utvardering_med_11punktsgrind(
            env, inf, [(1.30, 0.0, 0.0, 1.15, 1.45)] * 10,
            p90_grans=0.12, max_flyg_pct=0.5, z_min_grans_m=-0.0081,
            kor_11punktsgrind=True, fro_bas=4858,
        )
        r_svang = kor_utvardering_med_11punktsgrind(
            env, inf,
            [(1.30, +0.25, +180.0, 1.00, 1.60)] * 3 + [(1.30, -0.25, -180.0, 1.00, 1.60)] * 3,
            p90_grans=0.15, max_flyg_pct=1.0, z_min_grans_m=-0.0095, fro_bas=4870,
        )
        r_jakt = kor_utvardering_med_11punktsgrind(
            env, inf, [(2.40, 0.0, 0.0, 2.05, 2.85)] * 5,
            p90_grans=0.18, max_flyg_pct=2.0, z_min_grans_m=-0.0105, fro_bas=4880,
        )
        r_knuff = kor_utvardering_med_11punktsgrind(
            env, inf, [(1.30, 0.0, 0.0, 1.00, 1.80)] * 5,
            knuff_tider_dv=[(200, +1.0), (500, -1.0), (800, +1.0)],
            fro_bas=4890,
        )
        gron = bool(
            r_rak["klara_allt"] >= 8
            and r_svang["klara_allt"] >= 5
            and r_jakt["klara_allt"] >= 4
            and r_knuff["klara_allt"] >= 4
        )
        utfall[etikett] = {
            "gron_alla_4": gron,
            "rak_gang_b2_med_grind11": r_rak,
            "svang_vanster_hoger": r_svang,
            "snabb_jakt": r_jakt,
            "knuffparering": r_knuff,
        }
        print(
            f"  [ALT4858 {etikett.upper()}] rak_b2+grind11={r_rak['klara_allt']}/10 (g11={r_rak['klara_grind11']}/10) | "
            f"svang={r_svang['klara_allt']}/6 | jakt={r_jakt['klara_allt']}/5 | knuff={r_knuff['klara_allt']}/5 | GRÖN={gron}",
            flush=True,
        )

    json.dump(utfall, open(os.path.join(DIR, "alt4858_trex_p0_eval.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
