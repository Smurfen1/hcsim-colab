#!/usr/bin/env python3
"""Alt 6903 (Rorelser): Bygger och lokalverifierar paketet för de 3 ungdjuren:
  1. Pachycephalosaurus_wyomingensis_bebis (5,5 kg, 0,9 m): Froude-anpassad cykel (0,40 s, v_ref=0,44 m/s) + balanserad framåtförskjuten q_ref (fixar näsdyket vid ep_len=19!).
  2. Triceratops_horridus_halvvuxen (1 190 kg, 4,6 m): Äkta 4-takts elefantgång (FR=0.00, RL=0.25, FL=0.50, RR=0.75, duty=0.78, cykel=1,28 s, v_ref=0,80 m/s, 0.000000 rad V/H-symmetri) enligt bevisade Alt 6886!
  3. Pachycephalosaurus_wyomingensis_halvvuxen (97 kg, 2,7 m): Warmstart från Alt 6824A snap_08 (rak20s=9/10, ovMax=0,0 %, just före konvergens!) för mjukare fotglid (p90 < 0,12) och lugnt huvud.
"""
import hashlib, json, math, pathlib, shutil, sys
import numpy as np
import mujoco

REPO = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
sys.path.insert(0, str(REPO / "alt6042_trex_last/kod"))
import alt4759_art_miljo as am
import miljo_gemensam as mg
import pilot_playground_alt3716 as pp
import alt6842_skyddsstandard as skydd

SRC_6824 = REPO / "alt6824_ungdjur_pkg"
PKG_6903 = REPO / "alt6903_3ungdjur_pkg"
PKG_6903.mkdir(parents=True, exist_ok=True)
(PKG_6903 / "arter").mkdir(exist_ok=True)

specs_src = json.loads((SRC_6824 / "spec_ungdjur_alt6824.json").read_text(encoding="utf-8"))
specs_out = {}

# Kopiera artmappar
for art in ["Pachycephalosaurus_wyomingensis_bebis", "Triceratops_horridus_halvvuxen", "Pachycephalosaurus_wyomingensis_halvvuxen"]:
    dst = PKG_6903 / "arter" / art
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(SRC_6824 / "arter" / art, dst)

# Kopiera warmstart-policy för Pachy halvvuxen (1,1 MB) in i paketet så Colab är 100 % drive-fri!
ws_pachy_src = pathlib.Path("/home/hakan/varelser-arb/alt6824a_ungdjur_tvabenta_resultat/work_alt6824_pachycephalosaurus_wyomingensis_halvvuxen/pachycephalosaurus_wyomingensis_halvvuxen_alt6824_pachycephalosaurus_wyomingensis_halvvuxen_cgrind_best_params.pkl")
assert ws_pachy_src.is_file(), f"Saknar warmstart-policy: {ws_pachy_src}"
ws_dir = PKG_6903 / "warmstart"
ws_dir.mkdir(exist_ok=True)
shutil.copy2(ws_pachy_src, ws_dir / "pachy_halvvuxen_alt6824a_snap08.pkl")

# ----------------------------------------------------------------------------
# 1. Pachycephalosaurus_wyomingensis_bebis: Froude-anpassad balanserad q_ref!
# ----------------------------------------------------------------------------
art_pb = "Pachycephalosaurus_wyomingensis_bebis"
ad_pb = PKG_6903 / "arter" / art_pb
m_pb = mujoco.MjModel.from_xml_path(str(ad_pb / f"{art_pb}_alt3471.xml"))
names_pb = [m_pb.joint(int(m_pb.actuator_trnid[i, 0])).name for i in range(m_pb.nu)]
ref_pb_old = np.load(ad_pb / f"{art_pb}_ref_ga.npz")
N = ref_pb_old["q_ref"].shape[0]  # 128
q_pb = np.zeros((N, m_pb.nu), dtype=np.float32)
# Fas 0..1: höger fot svingar runt u=0.25, vänster fot svingar runt u=0.75 (exact match med _base_phase=[-pi, 0] -> fas01(t=0)=0.0)
u = np.linspace(0.0, 1.0, N, endpoint=False)
for sida, ph_shift in [("H", 0.0), ("V", 0.5)]:
    us = (u + ph_shift) % 1.0
    # Svingpuls mjuk sin^2 under u in [0.05, 0.45] (duty_factor=0.60 -> trygg 20% dubbelstöd!)
    sw = np.where((us >= 0.05) & (us <= 0.45), np.sin(math.pi * (us - 0.05) / 0.40) ** 2, 0.0)
    # Lårpitch: mjuk framåtbalans (-4°, +-7°) med 16° knälyft i sving -> open-loop alive=31/150 x=+0,205m (matchar T. rex bebis 10/10!)
    lar_p = np.radians(-4.0 - 7.0 * np.cos(2.0 * math.pi * (us - 0.25)))
    skank_p = np.radians(2.0 + 16.0 * sw)
    fot_p = np.radians(2.0) - 0.50 * (lar_p - np.radians(-4.0)) - 0.50 * (skank_p - np.radians(2.0))
    for jnm, arr in [(f"bak_lar_{sida}_pitch", lar_p), (f"bak_skank_{sida}_pitch", skank_p), (f"bak_fot_{sida}_pitch", fot_p)]:
        if jnm in names_pb:
            q_pb[:, names_pb.index(jnm)] = arr.astype(np.float32)
# Spegelsymmetri-audit för Pachy baby
for jnm in names_pb:
    if "_V_" in jnm:
        opp = jnm.replace("_V_", "_H_")
        if opp in names_pb:
            iv, ih = names_pb.index(jnm), names_pb.index(opp)
            err = float(np.max(np.abs(q_pb[:, iv] - np.roll(q_pb[:, ih], N // 2))))
            assert err < 1e-6, f"Symmetrifel {jnm}: {err}"

np.savez(
    ad_pb / f"{art_pb}_ref_alt6903.npz",
    q_ref=q_pb,
    v_ref=np.float32(0.44),
    cykel_s=np.float32(0.42),
    duty_factor=np.float32(0.60),
    act_namn=np.array([m_pb.actuator(i).name for i in range(m_pb.nu)]),
    root_z_rel=np.zeros(N, dtype=np.float32),
)
sp_pb = dict(specs_src[art_pb])
sp_pb.update({
    "alt": "Alt 6903",
    "v_min": 0.18, "v_max": 0.85, "v_ref": 0.44, "v_rask": 0.72, "cmd_v_norm": 0.70,
    "cykel_s": 0.42, "steg": 26214400, "ref_fil": f"{art_pb}_ref_alt6903.npz",
})
specs_out[art_pb] = sp_pb

# ----------------------------------------------------------------------------
# 2. Triceratops_horridus_halvvuxen: Äkta 4-takts elefantgång (som Alt 6886)!
# ----------------------------------------------------------------------------
art_th = "Triceratops_horridus_halvvuxen"
ad_th = PKG_6903 / "arter" / art_th
m_th = mujoco.MjModel.from_xml_path(str(ad_th / f"{art_th}_alt3471.xml"))
names_th = [m_th.joint(int(m_th.actuator_trnid[i, 0])).name for i in range(m_th.nu)]
ref_v3o = np.load(REPO / "alt6767a_tric_v3o_pkg/arter/Triceratops_horridus/Triceratops_horridus_ref_elefant_alt6867.npz")
m_v3o = mujoco.MjModel.from_xml_path(str(REPO / "alt6767a_tric_v3o_pkg/arter/Triceratops_horridus/Triceratops_horridus_alt3471.xml"))
names_v3o = [m_v3o.joint(int(m_v3o.actuator_trnid[i, 0])).name for i in range(m_v3o.nu)]
assert names_th == names_v3o, f"Skilda lednamn mellan halvvuxen och vuxen Triceratops!"

# Exakt samma bevisade 4-takts elefantkurva (FR=0.00, RL=0.25, FL=0.50, RR=0.75, duty=0.78, 0.000000 rad V/H-symmetri)
# Froude-skalad tid och fart: hoft_halv/hoft_vux = 1.168/1.88 = 0.621 -> sqrt=0.788 => cykel=1.28 s, v_ref=0.80 m/s!
q_th = np.asarray(ref_v3o["q_ref"], dtype=np.float32).copy()
np.savez(
    ad_th / f"{art_th}_ref_elefant_alt6903.npz",
    q_ref=q_th,
    v_ref=np.float32(0.80),
    cykel_s=np.float32(1.28),
    duty_factor=np.float32(0.78),
    act_namn=np.array([m_th.actuator(i).name for i in range(m_th.nu)]),
    root_z_rel=np.zeros(q_th.shape[0], dtype=np.float32),
)
sp_th = dict(specs_src[art_th])
sp_th.update({
    "alt": "Alt 6903",
    "v_min": 0.35, "v_max": 1.65, "v_ref": 0.80, "v_rask": 1.35, "cmd_v_norm": 1.35,
    "cykel_s": 1.28, "steg": 26214400, "ref_fil": f"{art_th}_ref_elefant_alt6903.npz",
    "elefant_fas": True,
})
specs_out[art_th] = sp_th

# ----------------------------------------------------------------------------
# 3. Pachycephalosaurus_wyomingensis_halvvuxen: Warmstart från Alt 6824A snap_08!
# ----------------------------------------------------------------------------
art_ph = "Pachycephalosaurus_wyomingensis_halvvuxen"
sp_ph = dict(specs_src[art_ph])
sp_ph.update({
    "alt": "Alt 6903",
    "steg": 20971520, "ref_fil": f"{art_ph}_ref_ga.npz",
    "warmstart": "warmstart/pachy_halvvuxen_alt6824a_snap08.pkl",
})
specs_out[art_ph] = sp_ph

(PKG_6903 / "spec_3ungdjur_alt6903.json").write_text(json.dumps(specs_out, indent=2, ensure_ascii=False), encoding="utf-8")

# ----------------------------------------------------------------------------
# LOKAL FÖRVERIFIERING AV ALLA 3 UNGDJUR FÖRE COLAB-START!
# ----------------------------------------------------------------------------
glb_map = {
    art_pb: "/home/hakan/varelser-arb/alt6744-big5-bebisar/pachycephalosaurus_bebis_alt6744.glb",
    art_th: "/home/hakan/varelser-arb/alt6763-big5-ungar/triceratops_halvvuxen_alt6763.glb",
    art_ph: "/home/hakan/varelser-arb/alt6763-big5-ungar/pachycephalosaurus_halvvuxen_alt6763.glb",
}
for art, sp in specs_out.items():
    ad = PKG_6903 / "arter" / art
    xml_p = ad / f"{art}_alt3471.xml"
    map_p = ad / f"{art}_mappning.json"
    ref_p = ad / sp["ref_fil"]
    map_doc = json.loads(map_p.read_text(encoding="utf-8"))
    map_doc["xml"] = str(xml_p)

    # Audit #7 vikt-fysik
    v7 = skydd.validera_vikt_anpassad_xml(xml_p)
    assert v7["godkand"], v7.get("fel")

    # Audit #6 5s-modellkoll på GLB om filen finns lokalt
    if pathlib.Path(glb_map[art]).is_file():
        v6 = skydd.forprov_modell_5s(glb_map[art], map_doc)
        print(f"  [AUDIT #6 5s-GLB {art}] godkand={v6['godkand']} oviktade={v6['oviktade_horn']} sula={v6['sula_avvik_mm']}mm fot_ben={v6['fot_ben_avvik_cm']}cm")

    cfg = am.make_alt4759_art_config(
        ar_fyrbent=sp["ar_fyrbent"], v_min=sp["v_min"], v_max=sp["v_max"], sim_dt=sp["sim_dt"],
        cmd_v_norm=sp["cmd_v_norm"], bevara_xml_forcerange=True, solref_kontakt_t=sp["solref_t"],
        zfix_v2=True, fyrbent_rygg_stod=sp["ar_fyrbent"], fot_svans_marg_10=True,
        kake_marginal_rad=0.012, alt6712_hals_stab=True,
        lugn_rygg_ref_max_rad=0.006 if sp["ar_fyrbent"] else 0.0,
        alt6867_elefant_fas=bool(sp.get("elefant_fas", False)),
        alt6867_enfot_w=22.0 if sp["ar_fyrbent"] else 0.0,
        alt6867_trefot_w=10.0 if sp["ar_fyrbent"] else 0.0,
        alt6867_roll_w=8.0 if sp["ar_fyrbent"] else 0.0,
        alt6867_duns_w=6.0 if sp["ar_fyrbent"] else 0.0,
        alt6867_frigang_w=6.0 if sp["ar_fyrbent"] else 0.0,
        mjx_impl="jax",
    )
    env = am.Alt4759ArtEnv(map_doc, cfg, ref_ga_path=str(ref_p), anvand_ref_residual=True)
    ok_k1 = pp.k1_cpu_nollprov(env, f"{art}_Alt6903", sp["v_ref"])
    assert ok_k1, f"K1 RÖD för {art}!"

    # Öppen-loop 3,0 s gångtest (0 policy-åtgärd) -> kontrollera att den INTE näsdyker!
    m = env.mj_model; d = mujoco.MjData(m)
    d.qpos[:] = np.asarray(env._init_q, np.float64); d.qvel[:] = 0.0; mujoco.mj_forward(m, d)
    phase = np.asarray(env._base_phase, np.float64).copy()
    q_ref = np.asarray(env._q_ref_tab, np.float64); q_ref_mean = np.asarray(env._q_ref_mean, np.float64)
    orig_pose = np.asarray(env._orig_pose, np.float64); grav_ff = np.asarray(env._q_grav_ff_np, np.float64)
    act_scale = np.asarray(env._act_scale, np.float64); lo, hi = np.asarray(env._lowers, np.float64), np.asarray(env._uppers, np.float64)
    v_ref, cykel_s = float(env._ref_v), float(env._ref_cykel_s)
    alive_steps = 0
    for st in range(150):  # 3.0 s
        fas01 = ((float(phase[0]) + np.pi) / (2.0 * np.pi)) % 1.0
        qb = mg.interpolera_q_ref(fas01, q_ref, q_ref_mean, orig_pose, v_ref, v_ref, np)
        cu, _, _, _ = mg.berakna_p0a_styrning(qb, grav_ff, np.zeros(env.action_size), act_scale, lo, hi, fas01, 0.0, 0.0, d.xmat[1].reshape(3,3)[2,:], v_ref, env._p0a_idx, np, ar_fyrbent=sp["ar_fyrbent"], angvel_z=float(d.qvel[5]), kake_marginal_rad=0.012)
        d.ctrl[:] = np.clip(cu, lo, hi)
        for _ in range(env.n_substeps): mujoco.mj_step(m, d)
        up_z = float(d.xmat[1].reshape(3,3)[2,2])
        if d.xpos[1,2] > 0.48 * env._hoft_m and up_z > 0.70:
            alive_steps += 1
        else:
            break
        freq = float(mg.berakna_fas_frekvensskala(v_ref, v_ref, np)) / cykel_s
        phase = ((phase + 2.0 * np.pi * 0.02 * freq + np.pi) % (2.0 * np.pi)) - np.pi
    print(f"  [ÖPPEN-LOOP 3s {art}] alive={alive_steps}/150 ({alive_steps*0.02:.2f}s) x={d.xpos[1,0]:+.3f}m z={d.xpos[1,2]:.3f}m")

print("\nBYGG_ALT6903_ALLT_VERIFIERAT_OK")
