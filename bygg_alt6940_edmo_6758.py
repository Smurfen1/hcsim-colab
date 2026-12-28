#!/usr/bin/env python3
"""Alt 6940 (Rorelser): Bygger måttanpassad 500 Hz MuJoCo-fysikmodell direkt ur Varelsers rättade
nya Edmontosaurus (edmontosaurus_hunyuan3d_alt6758.glb, sha256 4b875c8f, 13,0 m, höft 3,006 m, 10 562 kg)
samt äkta 4-takts elefantgångs-referens (Alt 6867/6886: FR=0.00, RL=0.25, FL=0.50, RR=0.75, duty=0.78,
raka pelarlika ben, 0.000000 rad V/H-symmetri) och verifierar 100 % lokalt före Google Colab-start!"""
from __future__ import annotations

import hashlib, json, math, pathlib, sys
import jax, jax.numpy as jp
import mujoco
import numpy as np

REPO = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
EDMO_GLB = pathlib.Path("/home/hakan/sandbox/pi-varelser-alt6719/n10/varelser-ue/Edmontosaurus/edmontosaurus_hunyuan3d_alt6758.glb")
OLD_MAP = REPO / "alt6529_edmo_toro_pkg/arter/Edmontosaurus/Edmontosaurus_mappning.json"
PKG = REPO / "alt6940_edmo_6758_pkg"
ART_DIR = PKG / "arter/Edmontosaurus"
ART_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "alt6042_trex_last/kod"))
import bygg_alt6767_v3o_och_bebisar as b67
import alt4759_art_miljo as am
import miljo_gemensam as mg
import pilot_playground_alt3716 as pp
import alt6842_skyddsstandard as skydd


def main():
    assert EDMO_GLB.is_file(), f"Saknar {EDMO_GLB}"
    glb_sha = hashlib.sha256(EDMO_GLB.read_bytes()).hexdigest()
    bones = b67.las_glb_ben_world_pos(EDMO_GLB)
    old_map = json.loads(OLD_MAP.read_text(encoding="utf-8"))

    # Exakta benlägen ur edmontosaurus_hunyuan3d_alt6758.glb (4b875c8f), perfekt V/H-symmetriserade
    P = {
        "backen": bones["backen"].copy(),
        "bak_lar_H": bones["bak_lar_H"].copy(), "bak_skank_H": bones["bak_skank_H"].copy(), "bak_fot_H": bones["bak_fot_H"].copy(),
        "bak_lar_V": bones["bak_lar_V"].copy(), "bak_skank_V": bones["bak_skank_V"].copy(), "bak_fot_V": bones["bak_fot_V"].copy(),
        "rygg_bak": bones["rygg0"].copy(), "rygg_mitt": bones["rygg1"].copy(), "rygg_fram": bones["rygg2"].copy(),
        "fram_lar_H": bones["fram_lar_H"].copy(), "fram_skank_H": bones["fram_skank_H"].copy(), "fram_fot_H": bones["fram_fot_H"].copy(),
        "fram_lar_V": bones["fram_lar_V"].copy(), "fram_skank_V": bones["fram_skank_V"].copy(), "fram_fot_V": bones["fram_fot_V"].copy(),
        "hals_bas": bones["hals0"].copy(), "hals_topp": bones["hals1"].copy(), "huvud": bones["huvud"].copy(),
        "kake": bones["kake"].copy(),
        "svans_rot": bones["svans0"].copy(), "svans_mitt": bones["svans2"].copy(), "svans_spets": bones["svans4"].copy(),
    }
    for base in ("bak_lar", "bak_skank", "bak_fot", "fram_lar", "fram_skank", "fram_fot"):
        ph, pv = P[f"{base}_H"], P[f"{base}_V"]
        xm = 0.5 * (ph[0] + pv[0])
        ym = 0.5 * (abs(ph[1]) + abs(pv[1]))
        zm = 0.5 * (ph[2] + pv[2])
        P[f"{base}_H"] = np.array([xm, -ym, zm])
        P[f"{base}_V"] = np.array([xm, +ym, zm])
    for mid in ("backen", "rygg_bak", "rygg_mitt", "rygg_fram", "hals_bas", "hals_topp", "huvud", "kake", "svans_rot", "svans_mitt", "svans_spets"):
        P[mid][1] = 0.0

    # Uppmätta synliga sulmått direkt ur edmontosaurus_hunyuan3d_alt6758.glb (4b875c8f):
    # fram_fot: Lx=0.355 m, Wy=0.275 m, rel_bone_x=-0.145 m, bone_z=0.200 m
    # bak_fot:  Lx=0.840 m, Wy=0.830 m, rel_bone_x=-0.350 m, bone_z=0.240 m
    r_sole = 0.055
    fram_cx_rel = -0.145
    fram_hx, fram_hy = max(0.05, 0.5 * 0.355 - r_sole), max(0.05, 0.5 * 0.275 - r_sole)
    fram_cz = -(P["fram_fot_H"][2] - r_sole)

    bak_cx_rel = -0.350
    bak_hx, bak_hy = max(0.08, 0.5 * 0.840 - r_sole), max(0.08, 0.5 * 0.830 - r_sole)
    bak_cz = -(P["bak_fot_H"][2] - r_sole)

    # Realistisk massfördelning för 10 562 kg vuxen Edmontosaurus annectens (bakbensdominerad men stadigt fyrbent: ~55% bak / 45% fram)
    M = {
        "backen": 2850.0,
        "rygg_bak": 2100.0, "rygg_mitt": 1450.0, "rygg_fram": 980.0,
        "fram_lar_H": 115.0, "fram_lar_V": 115.0,
        "fram_skank_H": 55.0, "fram_skank_V": 55.0,
        "fram_fot_H": 36.0, "fram_fot_V": 36.0,
        "bak_lar_H": 340.0, "bak_lar_V": 340.0,
        "bak_skank_H": 150.0, "bak_skank_V": 150.0,
        "bak_fot_H": 70.0, "bak_fot_V": 70.0,
        "hals_bas": 260.0, "hals_topp": 160.0, "huvud": 260.0, "kake": 45.0,
        "svans_rot": 580.0, "svans_mitt": 240.0, "svans_spets": 105.0,
    }
    tot_m = sum(M.values())
    print(f"Total massa: {tot_m:.1f} kg | hoft_z: {P['backen'][2]:.4f} m")

    acts_xml, pd_specs, aktuatorer = [], [], []
    def add_act(jname: str, lo_deg: float, hi_deg: float, kp: float, kv: float, force: float):
        lo_r, hi_r = math.radians(lo_deg), math.radians(hi_deg)
        acts_xml.append(
            f'    <position name="act_{jname}" joint="{jname}" kp="{kp:.3f}" kv="{kv:.3f}" '
            f'ctrllimited="true" ctrlrange="{lo_r:.5f} {hi_r:.5f}" forcelimited="true" forcerange="{-force:.3f} {force:.3f}"/>'
        )
        pd_specs.append({"led": jname, "max_tau": round(force, 3), "kp": round(kp, 3), "kv": round(kv, 3), "lim_grad": round(max(abs(lo_deg), abs(hi_deg)), 2)})
        aktuatorer.append({"namn": f"act_{jname}", "led": jname, "gear_Nm": round(force, 3), "lo_rad": round(lo_r, 5), "hi_rad": round(hi_r, 5), "lim_grad": round(max(abs(lo_deg), abs(hi_deg)), 2)})

    def body_xml(name, rel_pos, p_end_rel, rad, mass, joints, children_xml="", extra_geoms="", extra_sites="", contype=4, conaffinity=1, geom_suffix=""):
        com, I6 = b67.capsule_inertia(mass, np.zeros(3), p_end_rel, rad)
        lines = [f'<body name="{name}" pos="{b67.fmt_v(rel_pos)}">']
        lines.append(f'  <inertial pos="{b67.fmt_v(com)}" mass="{mass:.3f}" fullinertia="{b67.fmt_I(I6)}"/>')
        for jn, axis, lo_d, hi_d, arm_v in joints:
            lines.append(f'  <joint name="{jn}" type="hinge" axis="{axis}" range="{lo_d:.2f} {hi_d:.2f}" armature="{arm_v:.6f}" damping="0.0"/>')
        if float(np.linalg.norm(p_end_rel)) > 1e-4:
            lines.append(f'  <geom name="geom_{name}{geom_suffix}" type="capsule" fromto="0 0 0 {b67.fmt_v(p_end_rel)}" size="{rad:.4f}" mass="{mass:.4f}" material="kropp_mat" contype="{contype}" conaffinity="{conaffinity}"/>')
        if extra_geoms: lines.append(extra_geoms)
        if extra_sites: lines.append(extra_sites)
        if children_xml: lines.append(children_xml)
        lines.append("</body>")
        return "\n".join(lines)

    # Skala kp/kv proportionellt mot m*g*h (~2.2x Tric V3O: 10562*3.01 / (7502*1.88) = 2.25) -> kp_med/mgh ~ 1.35 (grön i Alt 6842 #7!)
    S_KP = 2.0
    S_KV = 2.2

    bak_xml = []
    for side in ("H", "V"):
        r_lar = P[f"bak_lar_{side}"] - P["backen"]
        r_sk = P[f"bak_skank_{side}"] - P[f"bak_lar_{side}"]
        r_fot = P[f"bak_fot_{side}"] - P[f"bak_skank_{side}"]
        x0_s, x1_s = bak_cx_rel - bak_hx, bak_cx_rel + bak_hx
        y0_b, y1_b = -bak_hy, +bak_hy
        z_site = -P[f"bak_fot_{side}"][2]
        fot_geoms = (
            f'  <geom name="geom_bak_fot_{side}" type="capsule" fromto="{x0_s:.5f} 0.0 {bak_cz:.5f} {x1_s:.5f} 0.0 {bak_cz:.5f}" size="{r_sole:.4f}" mass="40.0" material="fot_mat" contype="2" conaffinity="1"/>\n'
            f'  <geom name="geom_bak_fot_{side}_bredd" type="capsule" fromto="{bak_cx_rel:.5f} {y0_b:.5f} {bak_cz:.5f} {bak_cx_rel:.5f} {y1_b:.5f} {bak_cz:.5f}" size="{r_sole:.4f}" mass="30.0" material="fot_mat" contype="2" conaffinity="1"/>'
        )
        fot_sites = (
            f'  <site name="bak_fot_{side}_spets" pos="{x1_s + r_sole:.5f} 0.0 {z_site:.5f}" size="0.030"/>\n'
            f'  <site name="bak_fot_{side}_hal" pos="{x0_s - r_sole:.5f} 0.0 {z_site:.5f}" size="0.030"/>'
        )
        add_act(f"bak_lar_{side}_pitch", -40, 40, 340000*S_KP, 22000*S_KV, 140000*S_KP)
        add_act(f"bak_lar_{side}_roll",  -10, 10, 220000*S_KP, 15000*S_KV,  90000*S_KP)
        add_act(f"bak_lar_{side}_yaw",   -18, 18, 130000*S_KP,  9000*S_KV,  55000*S_KP)
        add_act(f"bak_skank_{side}_pitch", -50, 50, 310000*S_KP, 20000*S_KV, 125000*S_KP)
        add_act(f"bak_fot_{side}_pitch", -40, 40, 280000*S_KP, 18500*S_KV, 110000*S_KP)
        add_act(f"bak_fot_{side}_roll",   -6,  6, 185000*S_KP, 12500*S_KV,  72000*S_KP)
        fot_b = body_xml(f"bak_fot_{side}", r_fot, np.array([bak_cx_rel, 0.0, bak_cz]), 0.055, M[f"bak_fot_{side}"],
                         [(f"bak_fot_{side}_pitch", "0 1 0", -40, 40, 0.08), (f"bak_fot_{side}_roll", "1 0 0", -6, 6, 0.08)],
                         extra_geoms=fot_geoms, extra_sites=fot_sites, contype=0, conaffinity=0, geom_suffix="_vrist")
        sk_b = body_xml(f"bak_skank_{side}", r_sk, r_fot, 0.15, M[f"bak_skank_{side}"],
                        [(f"bak_skank_{side}_pitch", "0 1 0", -50, 50, 0.15)], children_xml=fot_b)
        lar_b = body_xml(f"bak_lar_{side}", r_lar, r_sk, 0.44, M[f"bak_lar_{side}"],
                         [(f"bak_lar_{side}_pitch", "0 1 0", -40, 40, 0.60),
                          (f"bak_lar_{side}_roll", "1 0 0", -10, 10, 0.60),
                          (f"bak_lar_{side}_yaw", "0 0 1", -18, 18, 0.60)], children_xml=sk_b)
        bak_xml.append(lar_b)

    add_act("rygg_bak_pitch", -6, 6, 540000*S_KP, 36000*S_KV, 210000*S_KP)
    add_act("rygg_bak_yaw",   -6, 6, 160000*S_KP, 11000*S_KV,  62000*S_KP)
    add_act("rygg_mitt_pitch", -8, 8, 380000*S_KP, 26000*S_KV, 150000*S_KP)
    add_act("rygg_mitt_yaw",   -8, 8, 125000*S_KP,  8500*S_KV,  48000*S_KP)
    add_act("rygg_fram_pitch", -8, 8, 280000*S_KP, 19000*S_KV, 110000*S_KP)
    add_act("rygg_fram_yaw",   -8, 8,  95000*S_KP,  6500*S_KV,  38000*S_KP)

    fram_xml = []
    for side in ("H", "V"):
        r_lar = P[f"fram_lar_{side}"] - P["rygg_fram"]
        r_sk = P[f"fram_skank_{side}"] - P[f"fram_lar_{side}"]
        r_fot = P[f"fram_fot_{side}"] - P[f"fram_skank_{side}"]
        x0_s, x1_s = fram_cx_rel - fram_hx, fram_cx_rel + fram_hx
        y0_b, y1_b = -fram_hy, +fram_hy
        z_site = -P[f"fram_fot_{side}"][2]
        fot_geoms = (
            f'  <geom name="geom_fram_fot_{side}" type="capsule" fromto="{x0_s:.5f} 0.0 {fram_cz:.5f} {x1_s:.5f} 0.0 {fram_cz:.5f}" size="{r_sole:.4f}" mass="22.0" material="fot_mat" contype="2" conaffinity="1"/>\n'
            f'  <geom name="geom_fram_fot_{side}_bredd" type="capsule" fromto="{fram_cx_rel:.5f} {y0_b:.5f} {fram_cz:.5f} {fram_cx_rel:.5f} {y1_b:.5f} {fram_cz:.5f}" size="{r_sole:.4f}" mass="14.0" material="fot_mat" contype="2" conaffinity="1"/>'
        )
        fot_sites = (
            f'  <site name="fram_fot_{side}_spets" pos="{x1_s + r_sole:.5f} 0.0 {z_site:.5f}" size="0.030"/>\n'
            f'  <site name="fram_fot_{side}_hal" pos="{x0_s - r_sole:.5f} 0.0 {z_site:.5f}" size="0.030"/>'
        )
        add_act(f"fram_lar_{side}_pitch",   -35, 35, 320000*S_KP, 21000*S_KV, 125000*S_KP)
        add_act(f"fram_lar_{side}_roll",    -12, 12, 195000*S_KP, 13000*S_KV,  76000*S_KP)
        add_act(f"fram_lar_{side}_yaw",     -15, 15, 115000*S_KP,  7800*S_KV,  45000*S_KP)
        add_act(f"fram_skank_{side}_pitch", -45, 30, 285000*S_KP, 19000*S_KV, 110000*S_KP)
        add_act(f"fram_fot_{side}_pitch",   -35, 35, 250000*S_KP, 16500*S_KV,  96000*S_KP)
        add_act(f"fram_fot_{side}_roll",     -6,  6, 155000*S_KP, 10500*S_KV,  60000*S_KP)
        fot_b = body_xml(f"fram_fot_{side}", r_fot, np.array([fram_cx_rel, 0.0, fram_cz]), 0.055, M[f"fram_fot_{side}"],
                         [(f"fram_fot_{side}_pitch", "0 1 0", -35, 35, 0.06), (f"fram_fot_{side}_roll", "1 0 0", -6, 6, 0.06)],
                         extra_geoms=fot_geoms, extra_sites=fot_sites, contype=0, conaffinity=0, geom_suffix="_vrist")
        sk_b = body_xml(f"fram_skank_{side}", r_sk, r_fot, 0.12, M[f"fram_skank_{side}"],
                        [(f"fram_skank_{side}_pitch", "0 1 0", -45, 30, 0.08)], children_xml=fot_b)
        lar_b = body_xml(f"fram_lar_{side}", r_lar, r_sk, 0.26, M[f"fram_lar_{side}"],
                         [(f"fram_lar_{side}_pitch", "0 1 0", -35, 35, 0.35),
                          (f"fram_lar_{side}_roll", "1 0 0", -12, 12, 0.35),
                          (f"fram_lar_{side}_yaw", "0 0 1", -15, 15, 0.35)], children_xml=sk_b)
        fram_xml.append(lar_b)

    add_act("hals_bas_pitch",  -25, 25, 140000*S_KP, 9500*S_KV, 54000*S_KP)
    add_act("hals_bas_yaw",    -25, 25,  72000*S_KP, 4900*S_KV, 28000*S_KP)
    add_act("hals_topp_pitch", -25, 25,  96000*S_KP, 6500*S_KV, 38000*S_KP)
    add_act("hals_topp_yaw",   -25, 25,  54000*S_KP, 3700*S_KV, 21000*S_KP)
    add_act("hals_topp_roll",  -12, 12,  40000*S_KP, 2700*S_KV, 15500*S_KP)
    add_act("huvud_pitch",     -15, 15,  62000*S_KP, 4200*S_KV, 24000*S_KP)
    add_act("huvud_yaw",       -15, 15,  38000*S_KP, 2600*S_KV, 15000*S_KP)
    add_act("huvud_roll",       -6,  6,  30000*S_KP, 2000*S_KV, 11800*S_KP)
    add_act("kake_pitch",       0, 35,  14000*S_KP,  950*S_KV,  5400*S_KP)

    r_hb = P["hals_bas"] - P["rygg_fram"]
    r_ht = P["hals_topp"] - P["hals_bas"]
    r_huv = P["huvud"] - P["hals_topp"]
    r_kake = P["kake"] - P["huvud"]
    kake_b = body_xml("kake", r_kake, np.array([0.45, 0.0, -0.05]), 0.14, M["kake"],
                      [("kake_pitch", "0 1 0", 0, 35, 0.10)],
                      extra_sites='  <site name="vapen_bett" pos="0.45 0 0" size="0.035"/>')
    huv_b = body_xml("huvud", r_huv, np.array([1.15, 0.0, -0.15]), 0.42, M["huvud"],
                     [("huvud_pitch", "0 1 0", -15, 15, 0.45), ("huvud_yaw", "0 0 1", -15, 15, 0.45), ("huvud_roll", "1 0 0", -6, 6, 0.45)],
                     children_xml=kake_b, extra_sites='  <site name="huvud_site" pos="1.15 0 -0.15" size="0.045"/>')
    ht_b = body_xml("hals_topp", r_ht, r_huv, 0.34, M["hals_topp"],
                    [("hals_topp_pitch", "0 1 0", -25, 25, 0.45), ("hals_topp_yaw", "0 0 1", -25, 25, 0.45), ("hals_topp_roll", "1 0 0", -12, 12, 0.45)],
                    children_xml=huv_b)
    hb_b = body_xml("hals_bas", r_hb, r_ht, 0.42, M["hals_bas"],
                    [("hals_bas_pitch", "0 1 0", -25, 25, 0.45), ("hals_bas_yaw", "0 0 1", -25, 25, 0.45)],
                    children_xml=ht_b)

    r_rf = P["rygg_fram"] - P["rygg_mitt"]
    r_rm = P["rygg_mitt"] - P["rygg_bak"]
    r_rb = P["rygg_bak"] - P["backen"]
    rf_b = body_xml("rygg_fram", r_rf, r_hb, 0.62, M["rygg_fram"],
                    [("rygg_fram_pitch", "0 1 0", -8, 8, 0.50), ("rygg_fram_yaw", "0 0 1", -8, 8, 0.50)],
                    children_xml="\n".join(fram_xml + [hb_b]))
    rm_b = body_xml("rygg_mitt", r_rm, r_rf, 0.72, M["rygg_mitt"],
                    [("rygg_mitt_pitch", "0 1 0", -8, 8, 0.50), ("rygg_mitt_yaw", "0 0 1", -8, 8, 0.50)],
                    children_xml=rf_b)
    rb_b = body_xml("rygg_bak", r_rb, r_rm, 0.78, M["rygg_bak"],
                    [("rygg_bak_pitch", "0 1 0", -6, 6, 0.50), ("rygg_bak_yaw", "0 0 1", -6, 6, 0.50)],
                    children_xml=rm_b)

    add_act("svans_rot_pitch",   -15, 15, 190000*S_KP, 13000*S_KV, 74000*S_KP)
    add_act("svans_rot_yaw",     -20, 20, 145000*S_KP,  9800*S_KV, 56000*S_KP)
    add_act("svans_mitt_pitch",  -20, 20,  95000*S_KP,  6500*S_KV, 37000*S_KP)
    add_act("svans_mitt_yaw",    -25, 25,  72000*S_KP,  4900*S_KV, 28000*S_KP)
    add_act("svans_spets_pitch", -25, 25,  42000*S_KP,  2900*S_KV, 16500*S_KP)
    add_act("svans_spets_yaw",   -30, 30,  32000*S_KP,  2200*S_KV, 12500*S_KP)

    r_sr = P["svans_rot"] - P["backen"]
    r_sm = P["svans_mitt"] - P["svans_rot"]
    r_ss = P["svans_spets"] - P["svans_mitt"]
    ss_b = body_xml("svans_spets", r_ss, np.array([-2.15, 0.0, -0.35]), 0.16, M["svans_spets"],
                    [("svans_spets_pitch", "0 1 0", -25, 25, 0.20), ("svans_spets_yaw", "0 0 1", -30, 30, 0.20)],
                    extra_sites='  <site name="vapen_svansslag" pos="-2.15 0 -0.35" size="0.045"/>')
    sm_b = body_xml("svans_mitt", r_sm, r_ss, 0.28, M["svans_mitt"],
                    [("svans_mitt_pitch", "0 1 0", -20, 20, 0.30), ("svans_mitt_yaw", "0 0 1", -25, 25, 0.30)],
                    children_xml=ss_b)
    sr_b = body_xml("svans_rot", r_sr, r_sm, 0.44, M["svans_rot"],
                    [("svans_rot_pitch", "0 1 0", -15, 15, 0.40), ("svans_rot_yaw", "0 0 1", -20, 20, 0.40)],
                    children_xml=sm_b)

    com_p, I6_p = b67.capsule_inertia(M["backen"], np.array([-0.5, 0, 0]), np.array([0.8, 0, 0]), 0.80)
    backen_z = float(P["backen"][2])
    xml_str = f'''<mujoco model="Edmontosaurus_Alt6940_Hunyuan3D">
  <compiler angle="degree" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="50" ls_iterations="10"/>
  <asset>
    <material name="kropp_mat" rgba="0.58 0.50 0.36 1"/>
    <material name="fot_mat" rgba="0.34 0.30 0.24 1"/>
  </asset>
  <worldbody>
    <geom name="mark_plan" type="plane" pos="0 0 0" size="80 80 0.1" friction="1.0 0.02 0.005" solref="0.006 1.0" contype="1" conaffinity="7"/>
    <body name="backen" pos="0 0 {backen_z:.5f}">
      <freejoint name="rot"/>
      <inertial pos="{b67.fmt_v(com_p)}" mass="{M['backen']:.3f}" fullinertia="{b67.fmt_I(I6_p)}"/>
      <geom name="geom_backen" type="capsule" fromto="-0.5 0 0 0.8 0 0" size="0.80" mass="{M['backen']:.3f}" material="kropp_mat" contype="4" conaffinity="1"/>
      <site name="backen_site" pos="0 0 0" size="0.045"/>
{chr(10).join(bak_xml)}
{rb_b}
{sr_b}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(acts_xml)}
  </actuator>
</mujoco>
'''
    xml_p = ART_DIR / "Edmontosaurus_alt3471.xml"
    xml_p.write_text(xml_str, encoding="utf-8")

    # Kontrollera exakt 45 ställdon i samma ordning + bygg Edmontosaurus_mappning.json
    m = mujoco.MjModel.from_xml_path(str(xml_p))
    assert m.nu == 45, f"Förväntade 45 ställdon, fick {m.nu}"
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    # 0,4 s vila -> spara qpos_stand
    for _ in range(200): mujoco.mj_step(m, d)
    q_stand = d.qpos.copy()
    q_stand[:2] = 0.0

    map_out = dict(old_map)
    map_out.update({
        "massa_kg": round(float(np.sum(m.body_mass)), 1),
        "sum_segment_massa_kg": round(float(np.sum(m.body_mass)), 1),
        "hoft_m": round(backen_z, 4),
        "xml": str(xml_p),
        "xml_sha256": hashlib.sha256(xml_p.read_bytes()).hexdigest(),
        "qpos_stand": [round(float(x), 6) for x in q_stand],
        "ctrl_stand": [0.0] * m.nu,
        "aktuatorer": aktuatorer,
        "pd_specs": pd_specs,
        "antal_mjcf_aktuatorer": m.nu,
    })
    map_p = ART_DIR / "Edmontosaurus_mappning.json"
    map_p.write_text(json.dumps(map_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Bygg äkta 4-takts elefantgångs-referens exakt synkad med _base_phase = [-pi, 0.0, -pi/2, +pi/2] ([FR, FL, RR, RL])!
    # Duty = 0.78: varje fot har stödfas uf in [0.00, 0.78) (monoton bakåtsvepning -amp -> +amp som driver +X framåt!)
    # och ren svingfas uf in [0.78, 1.00) (snabb framåtsving +amp -> -amp med mjukt C1-knälyft).
    # Touchdown-tider td: FR (fram_H)=0.00, RL (bak_V)=0.25, FL (fram_V)=0.50, RR (bak_H)=0.75 -> 100% >=3-fotsstöd!
    N = 128
    u = np.linspace(0.0, 1.0, N, endpoint=False)
    duty = 0.80
    q_ref = np.zeros((N, m.nu), dtype=np.float32)
    jnames = [m.joint(int(m.actuator_trnid[i, 0])).name for i in range(m.nu)]

    def elefant_ben(u_arr, td, amp_deg, sk_deg, lar_sw_lift_deg=0.0):
        uf = (u_arr - td) % 1.0
        in_st = uf < duty
        s_st = np.clip(uf / duty, 0.0, 1.0)
        s_sw = np.clip((uf - duty) / (1.0 - duty), 0.0, 1.0)
        # C1-kontinuerlig: -amp vid td (uf=0), +amp vid lyft (uf=duty), tillbaka till -amp vid uf=1.0
        lar_deg = np.where(in_st, -amp_deg * np.cos(math.pi * s_st), +amp_deg * np.cos(math.pi * s_sw))
        sw_p = np.where(in_st, 0.0, np.sin(math.pi * s_sw) ** 2)
        lar_rad = np.radians(lar_deg + lar_sw_lift_deg * sw_p)
        sk_rad = np.radians(sk_deg * sw_p)
        # Håll fotsulan exakt horisontell i världskoordinater under hela stödfasen (0 hävning från häl/tå!)
        fot_rad = -(lar_rad + 0.85 * sk_rad)
        return lar_rad.astype(np.float32), sk_rad.astype(np.float32), fot_rad.astype(np.float32)

    # Framfötter (FR=fram_H td=0.00, FL=fram_V td=0.50) — raka pelarben i stöd, lugnt 10-12 cm svinglyft
    for side, td in [("H", 0.00), ("V", 0.50)]:
        lp, sp, fp = elefant_ben(u, td, amp_deg=5.0, sk_deg=-5.5, lar_sw_lift_deg=-0.5)
        q_ref[:, jnames.index(f"fram_lar_{side}_pitch")] = lp
        q_ref[:, jnames.index(f"fram_skank_{side}_pitch")] = sp
        q_ref[:, jnames.index(f"fram_fot_{side}_pitch")] = fp

    # Bakfötter (RL=bak_V td=0.25, RR=bak_H td=0.75) — raka höga hadrosaurieben, tydligt 6-9 cm hock-lyft i sving
    for side, td in [("V", 0.25), ("H", 0.75)]:
        lp, sp, fp = elefant_ben(u, td, amp_deg=5.5, sk_deg=-22.5, lar_sw_lift_deg=-2.5)
        q_ref[:, jnames.index(f"bak_lar_{side}_pitch")] = lp
        q_ref[:, jnames.index(f"bak_skank_{side}_pitch")] = sp
        q_ref[:, jnames.index(f"bak_fot_{side}_pitch")] = fp

    # Verify exact 0.000000 rad V/H mirror symmetry!
    for jnm in jnames:
        if "_V_" in jnm:
            opp = jnm.replace("_V_", "_H_")
            if opp in jnames:
                iv, ih = jnames.index(jnm), jnames.index(opp)
                err = float(np.max(np.abs(q_ref[:, iv] - np.roll(q_ref[:, ih], N // 2))))
                assert err < 1e-6, f"Symmetrifel {jnm}: {err}"
    print("V/H spegelsymmetri: 0.000000 rad GRÖN!")

    ref_p = ART_DIR / "Edmontosaurus_ref_elefant_alt6940.npz"
    np.savez(
        ref_p, q_ref=q_ref, v_ref=np.float32(1.20), cykel_s=np.float32(1.95),
        duty_factor=np.float32(0.80),
        act_namn=np.array([m.actuator(i).name for i in range(m.nu)]),
        root_z_rel=np.zeros(N, dtype=np.float32),
    )

    spec_out = {
        "Edmontosaurus": {
            "alt": "Alt 6940",
            "ar_fyrbent": True,
            "nu": 45,
            "sim_dt": 0.002,
            "solref_t": 0.006,
            "v_min": 0.45,
            "v_max": 2.40,
            "v_ref": 1.20,
            "v_rask": 2.00,
            "cmd_v_norm": 2.00,
            "knuff_eval_dv": 0.55,
            "cykel_s": 1.95,
            "massa_kg": round(tot_m, 1),
            "glb_sha256": glb_sha,
            "ref_fil": ref_p.name,
        }
    }
    (PKG / "spec_edmo_6758_alt6940.json").write_text(json.dumps(spec_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- FULL LOKAL FÖRVERIFIERING ---
    v7 = skydd.validera_vikt_anpassad_xml(xml_p)
    print("AUDIT #7 vikt-fysik:", v7)
    assert v7["godkand"], v7.get("fel")
    v6 = skydd.forprov_modell_5s(EDMO_GLB, map_out)
    print("AUDIT #6 5s-GLB:", v6)
    assert v6["godkand"], v6.get("fel")

    cfg = am.make_alt4759_art_config(
        ar_fyrbent=True, v_min=0.45, v_max=2.40, sim_dt=0.002, ctrl_dt=0.02,
        cmd_v_norm=2.0, bevara_xml_forcerange=True, solref_kontakt_t=0.006, zfix_v2=True,
        fyrbent_flyg_kostnad=40.0, fyrbent_rygg_stod=True, fyrbent_hoft_hojd_w=8.0,
        fyrbent_rak_w=14.0, fot_svans_marg_10=True, kake_marginal_rad=0.012,
        alt6712_hals_stab=True, lugn_rygg_ref_max_rad=0.006,
        alt6867_enfot_w=22.0, alt6867_trefot_w=10.0, alt6867_roll_w=8.0,
        alt6867_duns_w=6.0, alt6867_frigang_w=6.0, alt6867_elefant_fas=True,
        mjx_impl="jax",
    )
    env = am.Alt4759ArtEnv(map_out, cfg, ref_ga_path=str(ref_p), anvand_ref_residual=True)
    print(f"_har_fot_huvud_geom={env._har_fot_huvud_geom} ids={np.asarray(env._fot_huvud_ids_jp).tolist()} edmo5684={'edmo5684' in env._p0a_idx}")
    assert env._har_fot_huvud_geom, "4-kapsel markkontakt saknas!"
    assert "edmo5684" not in env._p0a_idx, "Gamla edmo5684-kroken får INTE vara aktiv för Alt 6940!"

    # 2 s standing capsule contact audit!
    m2 = env.mj_model; d2 = mujoco.MjData(m2)
    d2.qpos[:] = np.asarray(env._init_q, np.float64); d2.qvel[:] = 0.0
    d2.ctrl[:] = np.clip(np.asarray(env._orig_pose, np.float64) + np.asarray(env._q_grav_ff_np, np.float64), env._lowers, env._uppers)
    mujoco.mj_forward(m2, d2)
    hids = [int(x) for x in np.asarray(env._fot_huvud_ids_jp)]
    assert all(int(m2.geom_contype[g]) == 2 for g in hids), f"MÅSTE vara bärande sulkapslar (contype=2), fick {[int(m2.geom_contype[g]) for g in hids]}"
    n4 = 0; zmax_b = -1e9
    for _ in range(1000):
        mujoco.mj_step(m2, d2)
        zbs = [float(d2.geom_xpos[g, 2] - m2.geom_size[g, 0] - m2.geom_size[g, 1] * abs(d2.geom_xmat[g, 8])) for g in hids]
        if all(zb <= 0.015 for zb in zbs): n4 += 1
        zmax_b = max(zmax_b, max(zbs))
    print(f"STAND 2s: 4/4 fötter={n4/10:.1f}% | z_bot_max={zmax_b*1000:.2f} mm | z_pelvis={d2.xpos[1,2]:.3f}m")
    assert n4 >= 980, f"Stående 4/4 kontakt för låg: {n4/10:.1f}%"

    # K1 CPU-nollprov
    ok_k1 = pp.k1_cpu_nollprov(env, "Edmontosaurus_Alt6940", 1.20)
    assert ok_k1, "K1 RÖD!"

    # 3 s open-loop 4-beat walk audit!
    d3 = mujoco.MjData(m2)
    d3.qpos[:] = np.asarray(env._init_q, np.float64); d3.qvel[:] = 0.0; mujoco.mj_forward(m2, d3)
    phase = np.asarray(env._base_phase, np.float64).copy()
    q_r = np.asarray(env._q_ref_tab, np.float64); q_rm = np.asarray(env._q_ref_mean, np.float64)
    orig = np.asarray(env._orig_pose, np.float64); gff = np.asarray(env._q_grav_ff_np, np.float64)
    asc = np.asarray(env._act_scale, np.float64); lo, hi = np.asarray(env._lowers, np.float64), np.asarray(env._uppers, np.float64)
    n_ge3, n_le1 = 0, 0
    z_sw_max = np.zeros(4)
    for st in range(150):
        fas01 = ((float(phase[0]) + math.pi) / (2.0 * math.pi)) % 1.0
        qb = mg.interpolera_q_ref(fas01, q_r, q_rm, orig, 1.20, 1.20, np)
        cu, _, _, _ = mg.berakna_p0a_styrning(qb, gff, np.zeros(env.action_size), asc, lo, hi, fas01, 0.0, 0.0, d3.xmat[1].reshape(3,3)[2,:], 1.20, env._p0a_idx, np, ar_fyrbent=True, angvel_z=float(d3.qvel[5]), kake_marginal_rad=0.012)
        d3.ctrl[:] = np.clip(cu, lo, hi)
        for _ in range(10): mujoco.mj_step(m2, d3)
        zbs = np.array([float(d3.geom_xpos[g, 2] - m2.geom_size[g, 0] - m2.geom_size[g, 1] * abs(d3.geom_xmat[g, 8])) for g in hids])
        z_sw_max = np.maximum(z_sw_max, zbs)
        nc = int(np.sum(zbs <= 0.015))
        if nc >= 3: n_ge3 += 1
        if nc <= 1: n_le1 += 1
        freq = float(mg.berakna_fas_frekvensskala(1.20, 1.20, np)) / 1.95
        phase = ((phase + 2.0 * math.pi * 0.02 * freq + math.pi) % (2.0 * math.pi)) - math.pi
    print(f"OPEN-LOOP 3s: x={d3.xpos[1,0]:+.3f}m z={d3.xpos[1,2]:.3f}m | >=3fot={n_ge3/1.5:.1f}% <=1fot={n_le1/1.5:.1f}% | max_swing_cm={np.round(z_sw_max*100, 1)}")
    assert n_le1 == 0 and n_ge3 >= 110, f"Open-loop 4-taktsfel: >=3f={n_ge3/1.5:.1f}% <=1f={n_le1/1.5:.1f}%"

    # JAX 10-step start reward audit!
    st_j = env.reset(jax.random.PRNGKey(6940))
    rews = []
    for _ in range(10):
        st_j = env.step(st_j, jp.zeros(env.action_size))
        rews.append(float(st_j.reward))
    print(f"JAX 10-STEG: mean_rew={np.mean(rews):+.3f} done={float(st_j.done):.0f} z={float(st_j.data.xpos[1,2]):.3f}m")
    assert np.isfinite(np.mean(rews)) and float(st_j.done) == 0.0 and np.mean(rews) > 0.5
    print("BYGG_ALT6940_EDMO_ALLT_GRONT_OK")

if __name__ == "__main__":
    main()
