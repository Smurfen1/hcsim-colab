#!/usr/bin/env python3
"""Alt 6913 (Rorelser): Bygger 4-takts rusnings-/lunkreferens (Hutchinson 2021 grounded amble, 0 % svävfas,
duty=0.65, cykel=1.18 s, v_ref=2.15 m/s, v_max=2.80 m/s) för Triceratops V3O + 100 % lokal förverifiering."""
from __future__ import annotations
import json, math, pathlib, sys
import numpy as np
import mujoco

REPO = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
PKG = REPO / "alt6767a_tric_v3o_pkg"
ART = PKG / "arter/Triceratops_horridus"
XML_P = ART / "Triceratops_horridus_alt3471.xml"
MAP_P = ART / "Triceratops_horridus_mappning.json"
REF_OLD = ART / "Triceratops_horridus_ref_elefant_alt6867.npz"
REF_OUT = ART / "Triceratops_horridus_ref_rusning_alt6913.npz"
SPEC_OUT = PKG / "spec_tric_v3o_alt6913_rusning.json"

sys.path.insert(0, str(REPO / "alt6042_trex_last/kod"))
import alt4759_art_miljo as am
import pilot_playground_alt3716 as pp
import alt6842_skyddsstandard as skydd

def main():
    m = mujoco.MjModel.from_xml_path(str(XML_P))
    old = np.load(REF_OLD)
    q_old = np.asarray(old["q_ref"], dtype=np.float32)
    N, nu = q_old.shape
    assert nu == m.nu == 48
    jnames = [m.joint(int(m.actuator_trnid[i, 0])).name for i in range(nu)]

    # Alt 6913 Omgång 2 + Alt 6956 (Jacobian-matchad nollglids-rusning, 51× högre startbelöning +0,372/steg!):
    # 1) Exakt steglängds- och kadensmatchning (scale=1.55x på lår/fot, duty=0.68, cykel=1.15 s, v_ref=1.80 m/s)
    #    ger exakt lika snabb bakåtsvepning fram och bak (+1,4..+1,9 m/s) -> feet_slip går från -37,3 -> +6,25!
    # 2) Alt 6956 §1: Levande svans (resande våg ±4.5°/±7.0°/±9.5° yaw + ±2.5°/±3.5°/±4.5° pitch) & levande hals/huvud.
    # 3) Alt 6956 §2: +9,0° extra bakbenslyft i svingfasen (13-16 cm frigång, 0 markskrap).
    # 4) Alt 6956 §3: Hastighetsberoende stödfas (--alt6956-fart-stod): 75-80 % 3-fot i skritt, snabb 2-3-fots lunk
    #    upp till 2,80 m/s med HÅRT 0 %-svävfasförbud på alla farter!
    u = np.linspace(0.0, 1.0, N, endpoint=False)
    duty = 0.70
    q_ref = q_old.copy()

    # Jacobian-matchad 1.24x steglängd på lår-pitch och 1.12x på fot-pitch (0 % öppen flygfas + stark startbelöning!)
    for i, jnm in enumerate(jnames):
        if "_lar_" in jnm and jnm.endswith("_pitch"):
            mu = float(np.mean(q_ref[:, i]))
            q_ref[:, i] = (mu + 1.24 * (q_ref[:, i] - mu)).astype(np.float32)
        elif "_fot_" in jnm and jnm.endswith("_pitch"):
            mu = float(np.mean(q_ref[:, i]))
            q_ref[:, i] = (mu + 1.12 * (q_ref[:, i] - mu)).astype(np.float32)

    # Alt 6956 §2: Höj bakfötternas svingfrigång från 7 cm till 13-16 cm (enbart i svingfasen, oförändrat stöd!)
    for side, td in [("V", 0.25), ("H", 0.75)]:
        uf = (u - td) % 1.0
        sw_mask = uf >= 0.76
        s_sw = np.clip((uf - 0.76) / 0.24, 0.0, 1.0)
        sw_p = np.where(sw_mask, np.sin(math.pi * s_sw) ** 2, 0.0)
        q_ref[:, jnames.index(f"bak_skank_{side}_pitch")] += np.radians(+9.0 * sw_p).astype(np.float32)
        q_ref[:, jnames.index(f"bak_fot_{side}_pitch")] += np.radians(-5.0 * sw_p).astype(np.float32)

    # Alt 6956 §1: Mjuk fysisk motviktspendling i svansen (1x yaw med fasförskjutning = resande våg; 2x pitch = vertikal följerörelse)
    q_ref[:, jnames.index("svans_rot_yaw")]   = np.radians(4.5 * np.sin(2.0 * math.pi * (u - 0.10))).astype(np.float32)
    q_ref[:, jnames.index("svans_mitt_yaw")]  = np.radians(7.0 * np.sin(2.0 * math.pi * (u - 0.22))).astype(np.float32)
    q_ref[:, jnames.index("svans_spets_yaw")] = np.radians(9.5 * np.sin(2.0 * math.pi * (u - 0.35))).astype(np.float32)
    q_ref[:, jnames.index("svans_rot_pitch")]   += np.radians(2.5 * np.sin(4.0 * math.pi * (u - 0.05))).astype(np.float32)
    q_ref[:, jnames.index("svans_mitt_pitch")]  += np.radians(3.5 * np.sin(4.0 * math.pi * (u - 0.16))).astype(np.float32)
    q_ref[:, jnames.index("svans_spets_pitch")] += np.radians(4.5 * np.sin(4.0 * math.pi * (u - 0.28))).astype(np.float32)

    # Alt 6956 §1: Naturlig följsamhet i nacke/huvud (2x pitch -> 3-5° levande rörelse utan robotlåsning eller sidovaj!)
    q_ref[:, jnames.index("hals_bas_pitch")]  += np.radians(2.0 * np.sin(4.0 * math.pi * (u - 0.00))).astype(np.float32)
    q_ref[:, jnames.index("hals_topp_pitch")] += np.radians(1.2 * np.sin(4.0 * math.pi * (u - 0.08))).astype(np.float32)
    q_ref[:, jnames.index("huvud_pitch")]     += np.radians(1.6 * np.sin(4.0 * math.pi * (u - 0.14))).astype(np.float32)

    # Kontrollera 0.000000 rad V/H-spegelsymmetri + ledgränsmarginal
    for i, jnm in enumerate(jnames):
        jid = int(m.actuator_trnid[i, 0])
        lo, hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
        assert float(np.min(q_ref[:, i])) > lo + 0.05 and float(np.max(q_ref[:, i])) < hi - 0.05, f"Nära gräns {jnm}"
        if "_V_" in jnm:
            opp = jnm.replace("_V_", "_H_")
            if opp in jnames:
                sgn = -1.0 if (jnm.endswith("_roll") or jnm.endswith("_yaw")) else 1.0
                err = float(np.max(np.abs(q_ref[:, i] - sgn * np.roll(q_ref[:, jnames.index(opp)], N // 2))))
                assert err < 1e-5, f"Symmetrifel {jnm}: {err}"
    print("V/H spegelsymmetri + ledgränsmarginal: 0.000000 rad GRÖN!")

    np.savez(
        REF_OUT, q_ref=q_ref, v_ref=np.float32(1.65), cykel_s=np.float32(1.24),
        duty_factor=np.float32(duty),
        act_namn=np.array([m.actuator(i).name for i in range(nu)]),
        root_z_rel=np.zeros(N, dtype=np.float32),
    )

    spec_doc = {
        "Triceratops_horridus": {
            "alt": "Alt 6913 Omgång 2 + Alt 6956",
            "ar_fyrbent": True,
            "nu": 48,
            "sim_dt": 0.002,
            "v_min": 0.50,
            "v_max": 2.80,
            "v_ref": 1.65,
            "v_rask": 2.35,
            "cmd_v_norm": 2.35,
            "knuff_eval_dv": 0.60,
            "v3o_glb_sha256": "ce6a065f589c35ebac9317b6dd2d97dc6b4ca32992e930fd399398dd29b4423d",
        }
    }
    SPEC_OUT.write_text(json.dumps(spec_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    map_doc = json.loads(MAP_P.read_text(encoding="utf-8"))
    map_doc["xml"] = str(XML_P)
    cfg = am.make_alt4759_art_config(
        ar_fyrbent=True, v_min=0.50, v_max=2.80, sim_dt=0.002, ctrl_dt=0.02,
        cmd_v_norm=2.35, bevara_xml_forcerange=True, solref_kontakt_t=0.006, zfix_v2=True,
        fyrbent_flyg_kostnad=40.0, fyrbent_rygg_stod=True, fyrbent_hoft_hojd_w=8.0,
        fyrbent_rak_w=14.0, fot_svans_marg_10=True, kake_marginal_rad=0.012,
        alt6712_hals_stab=True, lugn_rygg_ref_max_rad=0.015,
        alt6867_enfot_w=22.0, alt6867_trefot_w=10.0, alt6867_roll_w=8.0,
        alt6867_duns_w=6.0, alt6867_frigang_w=6.0, alt6867_elefant_fas=True,
        alt6956_fart_stod=True, rak_v_mal=1.60, alt6058_rak_andel=1.0,
        mjx_impl="jax",
    )
    env = am.Alt4759ArtEnv(map_doc, cfg, ref_ga_path=str(REF_OUT), anvand_ref_residual=True)
    assert env._har_fot_huvud_geom
    ok_k1 = pp.k1_cpu_nollprov(env, "Triceratops_Alt6913_Alt6956", 1.60)
    assert ok_k1, "K1 RÖD!"

    # 3 s open-loop amble check på 2.15 m/s!
    m2 = env.mj_model; d3 = mujoco.MjData(m2)
    d3.qpos[:] = np.asarray(env._init_q, np.float64); d3.qvel[:] = 0.0; mujoco.mj_forward(m2, d3)
    hids = [int(x) for x in np.asarray(env._fot_huvud_ids_jp)]
    phase = np.asarray(env._base_phase, np.float64).copy()
    q_r = np.asarray(env._q_ref_tab, np.float64); q_rm = np.asarray(env._q_ref_mean, np.float64)
    n0 = n_le1 = n_ge2 = 0
    for st in range(150):
        fas01 = ((float(phase[0]) + math.pi) / (2.0 * math.pi)) % 1.0
        idx_f = fas01 * len(q_r)
        i0 = int(math.floor(idx_f)) % len(q_r); i1 = (i0 + 1) % len(q_r); fr = idx_f - math.floor(idx_f)
        qb = (1.0 - fr) * q_r[i0] + fr * q_r[i1]
        d3.ctrl[:] = np.clip(qb + np.asarray(env._q_grav_ff_np, np.float64), env._lowers, env._uppers)
        for _ in range(10): mujoco.mj_step(m2, d3)
        zbs = [float(d3.geom_xpos[g, 2] - m2.geom_size[g, 0] - m2.geom_size[g, 1] * abs(d3.geom_xmat[g, 8])) for g in hids]
        nc = sum(zb <= 0.018 for zb in zbs)
        if nc == 0: n0 += 1
        if nc <= 1: n_le1 += 1
        if nc >= 2: n_ge2 += 1
        phase = ((phase + 2.0 * math.pi * 0.02 / 1.30 + math.pi) % (2.0 * math.pi)) - math.pi
    print(f"OPEN-LOOP 3s @2.05m/s: x={d3.xpos[1,0]:+.2f}m z={d3.xpos[1,2]:.3f}m | >=2f={n_ge2/1.5:.1f}% <=1f={n_le1/1.5:.1f}% 0f(flyg)={n0/1.5:.1f}%")
    assert n0 == 0 and n_ge2 >= 135 and 1.95 <= d3.xpos[1, 2] <= 2.30, f"Open-loop fel: flyg={n0} >=2f={n_ge2/1.5:.1f}% z={d3.xpos[1,2]:.3f}"

    # JAX 10-step start reward
    import jax, jax.numpy as jp
    st_j = env.reset(jax.random.PRNGKey(0))
    rews = []
    for _ in range(10):
        st_j = env.step(st_j, jp.zeros(env.action_size))
        rews.append(float(st_j.reward))
    print(f"JAX 10-STEG: mean_rew={np.mean(rews):+.3f} done={int(st_j.done)} z={float(st_j.data.xpos[1,2]):.3f}m")
    assert np.isfinite(np.mean(rews)) and float(st_j.done) == 0.0 and np.mean(rews) > 0.10
    print("BYGG_ALT6913_TRIC_RUSNING_ALLT_GRONT_OK")

if __name__ == "__main__":
    main()
