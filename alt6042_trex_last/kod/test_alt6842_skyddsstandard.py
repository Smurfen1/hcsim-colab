#!/usr/bin/env python3
"""Rött-till-grönt-prov (Regel 16 / Alt 6838 + Alt 6842) för samtliga 7 fasta skyddsspärrar
samt JAX jit(reset)+jit(step) i pilot_playground_alt3716 med tramp-straffet aktivt."""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile

import jax
import numpy as np

REPO = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
sys.path.insert(0, str(REPO / "alt6042_trex_last/kod"))

import alt4759_art_miljo as am  # noqa: E402
import alt6842_skyddsstandard as s6842  # noqa: E402

META_V3O = pathlib.Path("/mnt/hermes-storage/alt6536-neon-high/alt6793_tric_v3o_skogsglanta_data/meta.json")
GLB_TRIC_BEBIS = pathlib.Path("/home/hakan/sandbox/pi/n10/varelser-ue/Triceratops_horridus/triceratops_bebis_alt6763.glb")
GLB_TRIC_HALV = pathlib.Path("/home/hakan/sandbox/pi/n10/varelser-ue/Triceratops_horridus/triceratops_halvvuxen_alt6763.glb")
XML_PACHY_BEBIS = REPO / "alt6824_ungdjur_pkg/arter/Pachycephalosaurus_wyomingensis_bebis/Pachycephalosaurus_wyomingensis_bebis_alt3471.xml"
XML_TRIC_HALV = REPO / "alt6824_ungdjur_pkg/arter/Triceratops_horridus_halvvuxen/Triceratops_horridus_halvvuxen_alt3471.xml"


def prov_1_tramp_pa_stallet():
    # RÖDPROV mot verkliga alt6793_tric_v3o_skogsglanta_data/meta.json (16/50 korta tramp < 0,35 m!)
    meta = json.loads(META_V3O.read_text(encoding="utf-8"))
    r_rod = s6842.validera_inga_tramp_pa_stallet_alt6838(meta["hoof_plants"], min_stegl_m=0.35, max_tillatna_tramp=0, plan_axlar=(0, 2))
    assert not r_rod["godkand"], "RÖDPROV #1 misslyckades — alt6793 måste stoppas!"
    assert r_rod["antal_tramp"] == 16 and r_rod["antal_steg_totalt"] == 50, f"Oväntat antal tramp: {r_rod}"
    assert "STOPP Alt 6838" in r_rod["fel"]

    # GRÖNPROV med rena 1,10 m-steg
    rena = [
        {"individ_id": 0, "fot_id": "bak_V", "sim_tid_s": i * 1.1, "ruta_idx": i * 26, "kontakt_pos_varld": [i * 1.10, 0.0, 0.0]}
        for i in range(6)
    ]
    r_gron = s6842.validera_inga_tramp_pa_stallet_alt6838(rena, min_stegl_m=0.35, max_tillatna_tramp=0, plan_axlar=(0, 2))
    assert r_gron["godkand"] and r_gron["antal_tramp"] == 0, f"GRÖNPROV #1 föll: {r_gron}"
    print(f"[PASS #1 tramp] RÖD={r_rod['antal_tramp']}/{r_rod['antal_steg_totalt']} (<0,35m, värsta={r_rod['kortaste_steg_m']:.3f}m) -> GRÖN=0/5", flush=True)


def prov_2_fotglid():
    # RÖDPROV: foten glider 0,40 m/s under markkontakt
    dt = 1.0 / 24.0
    t = np.arange(30) * dt
    pos_rod = np.zeros((30, 2, 3), dtype=np.float64)
    pos_rod[:, 0, 0] = 0.40 * t  # 40 cm/s glid vid z=0!
    r_rod = s6842.validera_fotglid_stod(pos_rod, dt, hoft_m=2.15)
    assert not r_rod["godkand"], "RÖDPROV #2 misslyckades!"

    # GRÖNPROV: foten står stilla i markkontakt (< 0,01 m/s)
    pos_gron = np.zeros((30, 2, 3), dtype=np.float64)
    pos_gron[:, 0, 0] = 0.005 * t
    r_gron = s6842.validera_fotglid_stod(pos_gron, dt, hoft_m=2.15)
    assert r_gron["godkand"], f"GRÖNPROV #2 föll: {r_gron}"
    print(f"[PASS #2 fotglid] RÖD p90={r_rod['glid_p90_m_s']} m/s -> GRÖN p90={r_gron['glid_p90_m_s']} m/s", flush=True)


def prov_3_sving_ryck():
    dt = 1.0 / 24.0
    pos_rod = np.zeros((20, 2, 3), dtype=np.float64)
    pos_rod[10:, 0, 0] = 0.752  # 0,752 m på 1/24 s = 18,05 m/s (Edmontosaurus r287-288!)
    r_rod = s6842.validera_sving_ryck_och_leder(pos_rod, dt, hoft_m=2.2)
    assert not r_rod["godkand"] and r_rod["max_fot_v_m_s"] > 17.5, f"RÖDPROV #3 föll: {r_rod}"

    pos_gron = np.zeros((20, 2, 3), dtype=np.float64)
    for i in range(20):
        pos_gron[i, 0, 0] = i * 0.12  # 2,88 m/s mjukt sving
    r_gron = s6842.validera_sving_ryck_och_leder(pos_gron, dt, hoft_m=2.2, led_overtramp_max_grad=0.5)
    assert r_gron["godkand"], f"GRÖNPROV #3 föll: {r_gron}"
    print(f"[PASS #3 svingryck] RÖD max_v={r_rod['max_fot_v_m_s']} m/s -> GRÖN max_v={r_gron['max_fot_v_m_s']} m/s", flush=True)


def prov_4_sula_och_hinder():
    # RÖDPROV: 150,97 mm svävande sula (Edmo r20) + 2,36 mm stockskärning (r36)
    r_rod_s = s6842.validera_sula_och_hinder([2.0, 150.97], [0.0, 0.2])
    r_rod_h = s6842.validera_sula_och_hinder([1.0, 4.0], [0.0, 2.36])
    assert not r_rod_s["godkand"] and not r_rod_h["godkand"], "RÖDPROV #4 misslyckades!"

    r_gron = s6842.validera_sula_och_hinder([0.5, 4.2], [0.0, 0.3])
    assert r_gron["godkand"], f"GRÖNPROV #4 föll: {r_gron}"
    print(f"[PASS #4 sula/hinder] RÖD sväv={r_rod_s['max_svav_vid_jordlast_mm']}mm / hinder={r_rod_h['max_hinder_intrangning_mm']}mm -> GRÖN", flush=True)


def prov_5_huvud_och_hoft():
    # RÖDPROV: 27,1° pitch-spann + 220 mm plötslig höftsänkning (T. rex r280)
    hp_rod = np.linspace(-13.55, 13.55, 40)
    hz_rod = np.full(40, 2.20)
    hz_rod[20:] -= 0.220
    r_rod = s6842.validera_huvud_och_hoft(hp_rod, hz_rod, hoft_m=2.20)
    assert not r_rod["godkand"], "RÖDPROV #5 misslyckades!"

    hp_gron = np.linspace(-3.5, 3.5, 40)
    hz_gron = 2.20 + 0.015 * np.sin(np.linspace(0, 6.28, 40))
    r_gron = s6842.validera_huvud_och_hoft(hp_gron, hz_gron, hoft_m=2.20)
    assert r_gron["godkand"], f"GRÖNPROV #5 föll: {r_gron}"
    print(f"[PASS #5 huvud/höft] RÖD pitch={r_rod['huvud_pitch_spann_grad']}° / dz={r_rod['max_hoft_sankning_ruta_mm']}mm -> GRÖN pitch={r_gron['huvud_pitch_spann_grad']}° / dz={r_gron['max_hoft_sankning_ruta_mm']}mm", flush=True)


def prov_6_modellkoll_5s():
    # RÖDPROV: minimal GLB utan skin/skelett -> MÅSTE stoppas!
    with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as tf:
        jbytes = json.dumps({"asset": {"version": "2.0"}, "nodes": [], "meshes": []}).encode("utf-8")
        pad = (4 - len(jbytes) % 4) % 4
        jbytes += b" " * pad
        hdr = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(jbytes))
        ch = struct.pack("<II", len(jbytes), 0x4E4F534A)
        tf.write(hdr + ch + jbytes)
        bad_p = pathlib.Path(tf.name)
    try:
        r_rod = s6842.forprov_modell_5s(bad_p)
        assert not r_rod["godkand"], "RÖDPROV #6 misslyckades!"
    finally:
        bad_p.unlink(missing_ok=True)

    # GRÖNPROV: riktig Triceratops halvvuxen GLB + mappning!
    mapp = json.loads((REPO / "alt6824_ungdjur_pkg/arter/Triceratops_horridus_halvvuxen/Triceratops_horridus_halvvuxen_mappning.json").read_text(encoding="utf-8"))
    r_gron = s6842.forprov_modell_5s(GLB_TRIC_HALV, mapp)
    assert r_gron["godkand"], f"GRÖNPROV #6 föll: {r_gron}"
    print(f"[PASS #6 5s-modellkoll] RÖD=saknar skin -> GRÖN {r_gron['glb']} ben={r_gron['antal_ben']} oviktade={r_gron['oviktade_horn']} sula={r_gron['sula_avvik_mm']}mm", flush=True)


def prov_7_vikt_anpassad_fysik_och_jax_step():
    # RÖDPROV: 5,5 kg Pachy-bebis som felaktigt har sim_dt=0.002 och 100x vuxen-kp -> MÅSTE stoppas!
    xml_txt = XML_PACHY_BEBIS.read_text(encoding="utf-8")
    bad_xml = xml_txt.replace('timestep="0.0010"', 'timestep="0.0020"').replace('kp="40.', 'kp="40000.')
    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, encoding="utf-8") as tf:
        tf.write(bad_xml)
        bad_p = pathlib.Path(tf.name)
    try:
        r_rod = s6842.validera_vikt_anpassad_xml(bad_p)
        assert not r_rod["godkand"], "RÖDPROV #7 misslyckades!"
    finally:
        bad_p.unlink(missing_ok=True)

    # GRÖNPROV på både 5,5 kg Pachy-bebis och 1190 kg halvvuxen Triceratops
    r_gron_b = s6842.validera_vikt_anpassad_xml(XML_PACHY_BEBIS)
    r_gron_h = s6842.validera_vikt_anpassad_xml(XML_TRIC_HALV)
    assert r_gron_b["godkand"] and r_gron_h["godkand"], f"GRÖNPROV #7 föll: {r_gron_b} | {r_gron_h}"

    # Slutprov: JAX jit(reset)+jit(step) i riktiga Alt4759ArtEnv med Alt 6838 + Alt 6842 aktiva!
    art_dir = REPO / "alt6824_ungdjur_pkg/arter/Triceratops_horridus_halvvuxen"
    mapp = json.loads((art_dir / "Triceratops_horridus_halvvuxen_mappning.json").read_text(encoding="utf-8"))
    mapp["xml"] = str(art_dir / "Triceratops_horridus_halvvuxen_alt3471.xml")
    cfg = am.make_alt4759_art_config(
        ar_fyrbent=True, v_min=0.35, v_max=1.95, sim_dt=0.002, ctrl_dt=0.02, cmd_v_norm=1.45,
        mjx_impl="jax", bevara_xml_forcerange=True, solref_kontakt_t=0.006, zfix_v2=True,
        fyrbent_rygg_stod=True, fyrbent_rak_w=14.0, alt6712_hals_stab=True,
        alt6838_tramp_w=14.0, alt6838_stilla_w=6.0, alt6842_sving_w=4.0, alt6842_hoft_ryck_w=8.0,
    )
    env = am.Alt4759ArtEnv(mapp, cfg, ref_ga_path=str(art_dir / "Triceratops_horridus_halvvuxen_ref_ga.npz"), anvand_ref_residual=True)
    st0 = jax.jit(env.reset)(jax.random.PRNGKey(6842))
    assert "last_plant_xy" in st0.info and "prev_hoft_z" in st0.info
    st1 = jax.jit(env.step)(st0, jax.numpy.zeros(env.action_size, dtype=jax.numpy.float32))
    assert np.isfinite(float(st1.reward)), f"NaN reward i Alt 6842 env: {st1.reward}"
    print(f"[PASS #7 vikt-fysik + JAX step] RÖD={r_rod['fel'][:55]}... -> GRÖN bebis={r_gron_b['massa_kg']}kg dt={r_gron_b['sim_dt']} + JAX rew={float(st1.reward):.4f}", flush=True)


if __name__ == "__main__":
    prov_1_tramp_pa_stallet()
    prov_2_fotglid()
    prov_3_sving_ryck()
    prov_4_sula_och_hinder()
    prov_5_huvud_och_hoft()
    prov_6_modellkoll_5s()
    prov_7_vikt_anpassad_fysik_och_jax_step()
    print("ALT6838_ALT6842_ALLA_7_RODA_TILL_GRONA_PROV_GODKANDA", flush=True)
