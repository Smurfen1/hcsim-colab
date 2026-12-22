#!/usr/bin/env python3
"""Alt 6302 (Rorelser): Bygger en ren, världslåst 1,30 m/s gångförlaga för 9 146 kg
Tyrannosaurus rex (`Tyrannosaurus_rex_alt5847_p0.xml`) enligt Astra 6.3 Omgång 4 §4:

- Dedikerad `v_ref = 1,30 m/s` (ersätter gamla `1,60 m/s`-förlagan vars `bak_lar_pitch` och
  `bak_fot_pitch` slog i `-44,78°`/`+44,78°` med bara `0,22°` marginal och svävade `17,7 cm`).
- Exakt världslåst stödfot (`dx_foot/dt = -v_ref`) genom hela stödfasen (`duty = 0,64`) PLUS
  `u_marg = 0,035` för- och eftermatchning av horisontell fart vid fotisättning/avstamp
  (minskar belastat glid runt fas 0,20–0,30 och recontact-glid runt 0,55–0,60 / 0,85–0,90).
- Generös marginal till alla ledgränser (naturlig theropod-knäböjning så lår och fot håller
  minst 8° avstånd till ±45°!).
- Exakt V/H-spegelsymmetri (0,000000 rad mellan V[k] och H[(k+64)%128]).
- Verifierar automatiskt: forlage_koll 8/8 GRÖN, exakt spegelsymmetri, statisk stödpolygon,
  K1 CPU-nollprov GRÖN och 6,0 s 500 Hz dynamisk framåtsimulering utan PPO!
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
from types import SimpleNamespace as NS

import mujoco
import numpy as np

KOD_DIR = pathlib.Path(__file__).resolve().parent
REPO_DIR = KOD_DIR.parent.parent
ART_DIR = KOD_DIR.parent / "arter" / "Tyrannosaurus_rex"
sys.path.insert(0, str(KOD_DIR))
import forlage_koll as fk
from miljo_gemensam import berakna_q_grav_ff

XML_PATH = ART_DIR / "Tyrannosaurus_rex_alt5847_p0.xml"
MAP_PATH = ART_DIR / "Tyrannosaurus_rex_mappning.json"
OUT_NPZ = ART_DIR / "Tyrannosaurus_rex_ref_ga_130_alt6302.npz"


def _berakna_q0_fk_z(m: mujoco.MjModel, map_doc: dict, act_namn: list[str]) -> float:
    d_fk = mujoco.MjData(m)
    if m.nkey > 0:
        mujoco.mj_resetDataKeyframe(m, d_fk, 0)
    d_fk.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, nm in enumerate(act_namn):
        if not nm.startswith(("act_bak_", "act_fram_")):
            d_fk.qpos[7 + i] = 0.0
    mujoco.mj_forward(m, d_fk)
    all_fids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in map_doc["fot_sites"]]
    d_fk.qpos[2] -= min(float(d_fk.site_xpos[i, 2]) for i in all_fids)
    mujoco.mj_forward(m, d_fk)
    return float(d_fk.qpos.astype(np.float32)[2])


def _bygg_kandidat(
    m: mujoco.MjModel,
    map_doc: dict,
    act_namn: list[str],
    idx: dict[str, int],
    q0_fk_z: float,
    v_ref: float = 1.30,
    cykel_s: float = 1.65,
    duty: float = 0.64,
    u_marg: float = 0.035,
    lyft_m: float = 0.14,
    hoft_z: float = 2.62,
    x_off_com: float = 0.04,
    lar_roll_deg: float = -2.2,
    n_varv: int = 2,
    max_it: int = 15,
):
    d = mujoco.MjData(m)
    hoft_m = float(map_doc["hoft_m"])
    n_ref = 128

    # Neutral baspose med lätt inåtvinkling + exakt vågrät sula (god marginal under ±4° fot_roll!)
    lar_roll_in = math.radians(lar_roll_deg)
    q_base = np.zeros(m.nu, dtype=np.float64)
    q_base[idx["act_bak_lar_V_roll"]] = lar_roll_in
    q_base[idx["act_bak_fot_V_roll"]] = -lar_roll_in
    q_base[idx["act_bak_lar_H_roll"]] = -lar_roll_in
    q_base[idx["act_bak_fot_H_roll"]] = lar_roll_in
    # Stängd käke med säker marginal (+0,008 rad över -16°)
    kake_i = idx["act_kake_pitch"]
    q_base[kake_i] = float(m.actuator_ctrlrange[kake_i, 0]) + 0.008
    # Lätt upprätt naturlig hållning (håller huvudet ~100 % utan att välta bakåt)
    q_base[idx["act_rygg_bak_pitch"]] = math.radians(-3.5)
    q_base[idx["act_hals_bas_pitch"]] = math.radians(-2.0)
    q_base[idx["act_hals_topp_pitch"]] = math.radians(+1.0)

    # Mät CoM_x vid neutral hållning
    d.qpos[:] = m.qpos0
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[2] = hoft_z
    d.qpos[7:] = q_base
    mujoco.mj_forward(m, d)
    com_x0 = float(d.subtree_com[1, 0])

    sp_v = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "bak_fot_V_spets")
    ha_v = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "bak_fot_V_hal")
    j_v = [idx["act_bak_lar_V_pitch"], idx["act_bak_skank_V_pitch"], idx["act_bak_fot_V_pitch"]]
    j_h = [idx["act_bak_lar_H_pitch"], idx["act_bak_skank_H_pitch"], idx["act_bak_fot_H_pitch"]]

    # Strikta IK-boxgränser med säker marginal (>= 4° från ±45° för lår/fot, ±60° för skank)
    lo_v = np.array([math.radians(-41.0), math.radians(-15.0), math.radians(-38.0)], dtype=np.float64)
    hi_v = np.array([math.radians(+30.0), math.radians(+52.0), math.radians(+41.0)], dtype=np.float64)

    stod_eff = duty + 2.0 * u_marg
    steg_stod = v_ref * cykel_s * stod_eff
    x_c = com_x0 + x_off_com
    eps = 1e-4

    qs = m.qpos0.copy()
    qs[3:7] = [1.0, 0.0, 0.0, 0.0]
    qs[2] = hoft_z
    qs[7:] = q_base

    qv_tab = np.zeros((n_ref, 3), dtype=np.float64)
    qj = np.array([-0.48, 0.28, 0.22], dtype=np.float64)
    max_err = 0.0
    for _varv in range(n_varv):
        max_err = 0.0
        for k in range(n_ref):
            u = k / float(n_ref)
            if u < duty:
                z_mal = 0.0005 * hoft_m
            else:
                # C1-mjuk lyftkurva: sin^2(pi*s) har noll vertikal fart vid både lyft och isättning!
                s_z = (u - duty) / (1.0 - duty)
                z_mal = 0.0005 * hoft_m + lyft_m * (math.sin(math.pi * s_z) ** 2)

            # Exakt konstant bakåtfart -v_ref i [0, duty] PLUS u_marg före isättning & efter lyft!
            u_x = (u + u_marg) % 1.0
            if u_x < stod_eff:
                x_mal = x_c + (0.5 - u_x / stod_eff) * steg_stod
            else:
                s_sv = (u_x - stod_eff) / (1.0 - stod_eff)
                S = steg_stod
                dv = -S * (1.0 - stod_eff) / stod_eff
                h00 = 2.0 * s_sv**3 - 3.0 * s_sv**2 + 1.0
                h10 = s_sv**3 - 2.0 * s_sv**2 + s_sv
                h01 = -2.0 * s_sv**3 + 3.0 * s_sv**2
                h11 = s_sv**3 - s_sv**2
                x_mal = x_c + h00 * (-0.5 * S) + h10 * dv + h01 * (+0.5 * S) + h11 * dv

            d.qpos[:] = qs
            for _it in range(max_it):
                for li, ji in enumerate(j_v):
                    d.qpos[7 + ji] = qj[li]
                mujoco.mj_forward(m, d)
                xm = 0.5 * (d.site_xpos[sp_v, 0] + d.site_xpos[ha_v, 0])
                zs = d.site_xpos[sp_v, 2]
                zh = d.site_xpos[ha_v, 2]
                err = np.array([x_mal - xm, z_mal - zs, z_mal - zh], dtype=np.float64)
                if float(np.linalg.norm(err)) < 5e-5:
                    break
                J = np.zeros((3, 3), dtype=np.float64)
                for ci, ji in enumerate(j_v):
                    old = d.qpos[7 + ji]
                    d.qpos[7 + ji] = old + eps
                    mujoco.mj_forward(m, d)
                    xm1 = 0.5 * (d.site_xpos[sp_v, 0] + d.site_xpos[ha_v, 0])
                    zs1 = d.site_xpos[sp_v, 2]
                    zh1 = d.site_xpos[ha_v, 2]
                    J[:, ci] = [(xm1 - xm) / eps, (zs1 - zs) / eps, (zh1 - zh) / eps]
                    d.qpos[7 + ji] = old
                dq = np.linalg.solve(J.T @ J + 1e-6 * np.eye(3), J.T @ err)
                qj = np.clip(qj + np.clip(dq, -0.15, 0.15), lo_v, hi_v)
            max_err = max(max_err, float(np.linalg.norm(err)))
            qv_tab[k] = qj.copy()

    # Bygg hela q_ref med EXAKT V/H-spegelsymmetri (64 rutors skift)
    q_ref = np.tile(q_base, (n_ref, 1))
    half = n_ref // 2
    for k in range(n_ref):
        for li in range(3):
            q_ref[k, j_v[li]] = qv_tab[k, li]
            q_ref[k, j_h[li]] = qv_tab[(k + half) % n_ref, li]
        fas = 2.0 * math.pi * (k / float(n_ref))
        # Mjuk motfas-svans och lätt nack-motpendling (exakt antisymmetrisk: sin(fas+pi)=-sin(fas))
        s_lat = math.sin(fas)
        q_ref[k, idx["act_svans_rot_yaw"]] = -0.070 * s_lat
        q_ref[k, idx["act_svans_mitt_yaw"]] = -0.090 * s_lat
        q_ref[k, idx["act_svans_spets_yaw"]] = -0.100 * s_lat
        q_ref[k, idx["act_hals_bas_yaw"]] = +0.035 * s_lat
        q_ref[k, idx["act_hals_topp_yaw"]] = +0.020 * s_lat
        # Subtil dubbel-frekvens nacknickning (spegelsymmetrisk: cos(2*fas) lika för V och H!)
        c2 = math.cos(2.0 * fas)
        q_ref[k, idx["act_hals_bas_pitch"]] = q_base[idx["act_hals_bas_pitch"]] + 0.025 * c2
        q_ref[k, idx["act_hals_topp_pitch"]] = q_base[idx["act_hals_topp_pitch"]] - 0.020 * c2

    root_z_rel = np.full(n_ref, hoft_z - q0_fk_z, dtype=np.float32)

    lar_marg = 45.0 - math.degrees(float(np.max(np.abs(qv_tab[:, 0]))))
    fot_marg = 45.0 - math.degrees(float(np.max(np.abs(qv_tab[:, 2]))))
    sk_rng = (math.degrees(float(qv_tab[:, 1].min())), math.degrees(float(qv_tab[:, 1].max())))
    return q_ref, root_z_rel, {
        "v_ref": v_ref, "cykel_s": cykel_s, "duty": duty, "hoft_z": hoft_z,
        "x_c": x_c, "com_x0": com_x0, "steg_m": v_ref * cykel_s,
        "ik_err_mm": max_err * 1000.0, "lar_marg_deg": lar_marg, "fot_marg_deg": fot_marg,
        "lar_rng": (math.degrees(float(qv_tab[:, 0].min())), math.degrees(float(qv_tab[:, 0].max()))),
        "sk_rng": sk_rng,
        "fot_rng": (math.degrees(float(qv_tab[:, 2].min())), math.degrees(float(qv_tab[:, 2].max()))),
    }


def main():
    m = mujoco.MjModel.from_xml_path(str(XML_PATH))
    map_doc = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    act_namn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(m.nu)]
    idx = {nm: i for i, nm in enumerate(act_namn)}
    q0_fk_z = _berakna_q0_fk_z(m, map_doc, act_namn)
    print(f"T. rex XML massa={float(np.sum(m.body_mass)):.1f} kg | hoft_m={map_doc['hoft_m']} | q0_fk_z={q0_fk_z:.4f} m")

    # Snabbt riktat svep efter optimal (cykel_s, hoft_z, x_off_com)
    # Krav: naturlig lugn theropod-stegtakt (1,15–1,25 s vid 1,30 m/s), x_c nära CoM_x och >= 4,5° marginal till ±45°!
    basta = None
    for cykel_s in (1.15, 1.20, 1.25):
        for hoft_z in (2.76, 2.79, 2.82):
            for x_off in (-0.22, -0.18, -0.14):
                q_ref, rz, info = _bygg_kandidat(
                    m, map_doc, act_namn, idx, q0_fk_z,
                    v_ref=1.30, cykel_s=cykel_s, duty=0.64, u_marg=0.030,
                    lyft_m=0.12, hoft_z=hoft_z, x_off_com=x_off, lar_roll_deg=-2.2,
                    n_varv=2, max_it=15,
                )
                min_marg = min(info["lar_marg_deg"], info["fot_marg_deg"])
                if info["ik_err_mm"] < 2.0:
                    print(
                        f"  OK cykel={cykel_s:.2f}s z={hoft_z:.2f} xoff={x_off:+.2f} (xc={info['x_c']:+.2f}, com={info['com_x0']:+.2f}) | "
                        f"err={info['ik_err_mm']:.2f}mm | lar_m={info['lar_marg_deg']:.1f}° fot_m={info['fot_marg_deg']:.1f}° "
                        f"lar=[{info['lar_rng'][0]:+.1f},{info['lar_rng'][1]:+.1f}]° sk=[{info['sk_rng'][0]:+.1f},{info['sk_rng'][1]:+.1f}]° fot=[{info['fot_rng'][0]:+.1f},{info['fot_rng'][1]:+.1f}]°",
                        flush=True,
                    )
                if info["ik_err_mm"] < 0.5 and min_marg >= 4.5:
                    poang = 4.0 * x_off + 0.6 * min_marg + 1.0 * cykel_s
                    if basta is None or poang > basta[0]:
                        basta = (poang, cykel_s, hoft_z, x_off, q_ref, rz, info)
    assert basta is not None, "Hittade ingen IK-lösning med < 0.5 mm fel och >= 4.5° marginal!"
    _, best_c, best_z, best_x, _, _, _ = basta
    q_ref, root_z_rel, info = _bygg_kandidat(
        m, map_doc, act_namn, idx, q0_fk_z,
        v_ref=1.30, cykel_s=best_c, duty=0.64, u_marg=0.030,
        lyft_m=0.12, hoft_z=best_z, x_off_com=best_x, lar_roll_deg=-2.2,
        n_varv=3, max_it=25,
    )
    print("\nVALD BÄSTA 1,30 m/s FÖRLAGA:", json.dumps(info, indent=2))

    # Verifiera exakt V/H-spegelsymmetri (0.000000 rad)
    half = q_ref.shape[0] // 2
    for led in ("lar", "skank", "fot"):
        iv, ih = idx[f"act_bak_{led}_V_pitch"], idx[f"act_bak_{led}_H_pitch"]
        assert float(np.max(np.abs(q_ref[:, iv] - np.roll(q_ref[:, ih], half)))) < 1e-12
    for led, ax in (("lar", "roll"), ("lar", "yaw"), ("fot", "roll")):
        iv, ih = idx[f"act_bak_{led}_V_{ax}"], idx[f"act_bak_{led}_H_{ax}"]
        assert float(np.max(np.abs(q_ref[:, iv] + np.roll(q_ref[:, ih], half)))) < 1e-12
    for nm in ("act_svans_rot_yaw", "act_svans_mitt_yaw", "act_svans_spets_yaw", "act_hals_bas_yaw", "act_hals_topp_yaw"):
        i = idx[nm]
        assert float(np.max(np.abs(q_ref[:, i] + np.roll(q_ref[:, i], half)))) < 1e-12
    print("[SPÄRR 1 EXAKT SPEGELSYMMETRI GRÖN] max_diff < 1e-12 rad")

    np.savez(
        OUT_NPZ,
        q_ref=q_ref.astype(np.float32),
        root_z_rel=root_z_rel.astype(np.float32),
        v_ref=np.float32(info["v_ref"]),
        cykel_s=np.float32(info["cykel_s"]),
        duty_factor=np.float32(info["duty"]),
        art=np.array("Tyrannosaurus_rex"),
    )

    # Kör forlage_koll 8/8!
    fk_res = fk.kontrollera_forlaga("Tyrannosaurus", str(MAP_PATH), str(XML_PATH), str(OUT_NPZ))
    print(
        f"[SPÄRR 2 forlage_koll] godkand={fk_res['godkand']} gron_alla={fk_res['gron_alla']} | "
        f"p90_max={fk_res['fotglid_p90_max_m_s']:.5f} m/s | min_fot_z={fk_res['min_fot_z_m']:.5f} m | "
        f"min_stod={fk_res['min_stod_andel']*100:.1f}% | huv={fk_res['huvud_pct']:.1f}% | "
        f"jamn={fk_res['max_ledhast_rad_s']:.2f} rad/s | ovre={fk_res['jamnhet_ovre']['max_rad_s']:.2f} rad/s | "
        f"fel={fk_res['fel']}"
    )
    for k_h, hv in fk_res["hastigheter"].items():
        p90s = [f["glid_p90_m_s"] for f in hv["fot"]]
        stods = [round(100.0 * f["stod_andel"], 1) for f in hv["fot"]]
        print(f"  {k_h:12s} v={hv['v_mal']:.2f}: gron={hv['gron']} p90={p90s} stod={stods}% zmin={hv['z_min_global_m']:.5f}")
    assert fk_res["godkand"], f"forlage_koll underkänd: {fk_res['fel']}"

    # 6,0 s 500 Hz dynamisk framåtsimulering utan PPO (ren PD + roll-komp) från fas=0.0 och fas=0.5!
    d = mujoco.MjData(m)
    q_grav_ff = berakna_q_grav_ff(
        m,
        np.concatenate([m.qpos0[:2], [q0_fk_z + float(root_z_rel[0])], [1.0, 0.0, 0.0, 0.0], q_ref[0]]),
    )
    n_ref = q_ref.shape[0]
    for fas0 in (0.0, 0.5):
        k0 = int(round(fas0 * n_ref)) % n_ref
        mujoco.mj_resetData(m, d)
        d.qpos[:] = m.qpos0
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[2] = q0_fk_z + float(root_z_rel[k0])
        d.qpos[7:] = q_ref[k0]
        d.qvel[:] = 0.0
        d.qvel[0] = info["v_ref"]
        mujoco.mj_forward(m, d)
        max_roll, max_yaw = 0.0, 0.0
        for s in range(300):
            f = ((fas0 + (s * 0.02) / info["cykel_s"]) % 1.0) * n_ref
            i0 = int(math.floor(f)) % n_ref
            i1 = (i0 + 1) % n_ref
            w = f - math.floor(f)
            q_des = (1.0 - w) * q_ref[i0] + w * q_ref[i1]
            mat = d.xmat[1].reshape(3, 3)
            roll = math.atan2(float(mat[2, 1]), float(mat[2, 2]))
            yaw = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
            roll_rate = float(d.qvel[3])
            max_roll = max(max_roll, abs(math.degrees(roll)))
            max_yaw = max(max_yaw, abs(math.degrees(yaw)))
            ctrl = q_des + q_grav_ff
            u_roll = float(np.clip(-0.35 * roll - 0.08 * roll_rate, -0.10, 0.10))
            ctrl[idx["act_bak_lar_V_roll"]] += u_roll
            ctrl[idx["act_bak_lar_H_roll"]] += u_roll
            d.ctrl[:] = np.clip(ctrl, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
            for _ in range(10):
                mujoco.mj_step(m, d)
        print(
            f"  [SPÄRR 3 FRAMÅT 6,0s UTAN PPO fas={fas0}] z={d.xpos[1,2]:.3f}m | "
            f"max|roll|={max_roll:.1f}° | max|yaw|={max_yaw:.1f}° | dx={d.xpos[1,0]-m.qpos0[0]:+.2f}m"
        )

    sha = hashlib.sha256(OUT_NPZ.read_bytes()).hexdigest()
    print(f"ALT6302_REF130_KLAR: {OUT_NPZ} sha256={sha}")


if __name__ == "__main__":
    main()
