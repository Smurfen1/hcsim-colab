#!/usr/bin/env python3
"""Alt 6965 (Rorelser): Bygger Edmontosaurus Omgång 3 på det nya universella Colab-gångsystemet:
  1. Äkta digitigrad bakfotssula: 0,84 m -> 0,44 m tådyna (eliminerar fi=149 hälkontakt & hälsläp)
  2. Anatomisk bak-ankelspärr: bak_fot_*_pitch [-28°, +28°] (>= 38° lutning, eliminerar Z-kollaps)
  3. Mass-skalad markkontakt solref = [0.01082, 1.20] (10 562 kg)
  4. Balanserad 4-takts elefantgång (duty=0.76, Alexander-cykel 1,68 s @ 1,15 m/s),
     äkta bakfotslyft (~18–20 cm), levande motfas-svansvåg (±6,5/9,0/11,0° yaw + ±2,5/3,2/4,0° pitch)
     och naturlig nack-/huvudföljsamhet (±3–4,5° pitch)
  5. Deklarativ `edmontosaurus_gang_profil.toml` + drive-fri Colab-notebook + röd-till-grön Grind 0-koll!"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import subprocess
import sys

import mujoco
import numpy as np

REPO = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
EDMO_GLB = pathlib.Path("/home/hakan/sandbox/pi-varelser-alt6719/n10/varelser-ue/Edmontosaurus/edmontosaurus_hunyuan3d_alt6758.glb")
OLD_MAP = REPO / "alt6529_edmo_toro_pkg/arter/Edmontosaurus/Edmontosaurus_mappning.json"
PKG = REPO / "alt6965_universell_gang_pkg"
ART_DIR = PKG / "arter/Edmontosaurus"
PROF_DIR = PKG / "profiler"
ART_DIR.mkdir(parents=True, exist_ok=True)
PROF_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "alt6042_trex_last/kod"))
import bygg_alt6767_v3o_och_bebisar as b67
import universell_gang_alt6965 as ug


def body_xml(
    name: str,
    pos_rel: np.ndarray,
    seg_end: np.ndarray,
    rad: float,
    mass: float,
    joints: list,
    children_xml: str = "",
    extra_geoms: str = "",
    extra_sites: str = "",
    contype: int = 4,
    conaffinity: int = 1,
    geom_suffix: str = "",
) -> str:
    p0 = np.zeros(3)
    p1 = seg_end if np.linalg.norm(seg_end) > 0.04 else np.array([0.08, 0.0, -0.02])
    com, I6 = b67.capsule_inertia(mass, p0, p1, rad)
    j_str = "\n".join(
        f'  <joint name="{jn}" type="hinge" axis="{ax}" range="{lo} {hi}" damping="0"/>'
        for jn, ax, lo, hi, _dmp in joints
    )
    g_str = (
        f'  <geom name="geom_{name}{geom_suffix}" type="capsule" fromto="{b67.fmt_v(p0)} {b67.fmt_v(p1)}" '
        f'size="{rad:.4f}" mass="{mass:.3f}" material="kropp_mat" contype="{contype}" conaffinity="{conaffinity}"/>'
    )
    lines = [
        f'<body name="{name}" pos="{b67.fmt_v(pos_rel)}">',
        f'  <inertial pos="{b67.fmt_v(com)}" mass="{mass:.3f}" fullinertia="{b67.fmt_I(I6)}"/>',
        j_str,
        g_str,
    ]
    if extra_geoms:
        lines.append(extra_geoms)
    if extra_sites:
        lines.append(extra_sites)
    if children_xml:
        lines.append(children_xml)
    lines.append("</body>")
    return "\n".join(lines)


def main():
    assert EDMO_GLB.is_file(), f"Saknar {EDMO_GLB}"
    glb_sha = hashlib.sha256(EDMO_GLB.read_bytes()).hexdigest()
    bones = b67.las_glb_ben_world_pos(EDMO_GLB)
    old_map = json.loads(OLD_MAP.read_text(encoding="utf-8"))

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

    # Automatiskt uppmätta kroppsmått ur GLB
    hoft_hojd_m = float(P["backen"][2])
    benlangd_fram_m = float(np.linalg.norm(P["fram_skank_H"] - P["fram_lar_H"]) + np.linalg.norm(P["fram_fot_H"] - P["fram_skank_H"]) + P["fram_fot_H"][2])
    benlangd_bak_m = float(np.linalg.norm(P["bak_skank_H"] - P["bak_lar_H"]) + np.linalg.norm(P["bak_fot_H"] - P["bak_skank_H"]) + P["bak_fot_H"][2])
    svans_langd_m = float(np.linalg.norm(P["svans_mitt"] - P["svans_rot"]) + np.linalg.norm(P["svans_spets"] - P["svans_mitt"]) + 2.15)

    # Alt 6965 P0.1: Äkta digitigrad 3-tås bakfotssula (0,84 m -> 0,44 m tådyna under tårna, eliminerar fi=149 & hälsläp!)
    r_sole = 0.055
    fot_langd_fram_m = 0.355
    fram_cx_rel = -0.145
    fram_hx, fram_hy = max(0.05, 0.5 * fot_langd_fram_m - r_sole), max(0.05, 0.5 * 0.275 - r_sole)
    fram_cz = -(P["fram_fot_H"][2] - r_sole)

    fot_langd_bak_m = 0.440  # Kompakt digitigrad tådyna (aldrig 0,84 m hälkapsel!)
    bak_cx_rel = -0.140      # Centrerad under trampdynan/tårna (max 0,36 m bakom ankaret -> 0 hälsläp!)
    bak_hx, bak_hy = max(0.08, 0.5 * fot_langd_bak_m - r_sole), max(0.08, 0.5 * 0.420 - r_sole)
    bak_cz = -(P["bak_fot_H"][2] - r_sole)

    # Realistisk fyrbent massfördelning för 10 562 kg vuxen Edmontosaurus (Maidment et al. 2014 / Sellers et al. 2009):
    # Tung bröstkorg/skuldergördel (~42 % framlast / ~58 % baklast -> stadiga framben utan studs!)
    M = {
        "backen": 1805.0,
        "rygg_bak": 1350.0, "rygg_mitt": 1680.0, "rygg_fram": 2580.0,
        "fram_lar_H": 165.0, "fram_lar_V": 165.0,
        "fram_skank_H": 75.0, "fram_skank_V": 75.0,
        "fram_fot_H": 46.0, "fram_fot_V": 46.0,
        "bak_lar_H": 320.0, "bak_lar_V": 320.0,
        "bak_skank_H": 145.0, "bak_skank_V": 145.0,
        "bak_fot_H": 65.0, "bak_fot_V": 65.0,
        "hals_bas": 340.0, "hals_topp": 210.0, "huvud": 310.0, "kake": 55.0,
        "svans_rot": 350.0, "svans_mitt": 160.0, "svans_spets": 90.0,
    }
    tot_m = sum(M.values())
    t_solref, zeta_solref = ug.berakna_solref_tid(tot_m)
    solref_str = f"{t_solref:.5f} {zeta_solref:.2f}"
    print(f"Total massa: {tot_m:.1f} kg | hoft_z: {hoft_hojd_m:.4f} m | L_fram={benlangd_fram_m:.2f}m L_bak={benlangd_bak_m:.2f}m | solref={solref_str}")

    acts_xml, pd_specs, aktuatorer = [], [], []

    def add_act(jname: str, lo_deg: float, hi_deg: float, kp: float, kv: float, force: float):
        lo_r, hi_r = math.radians(lo_deg), math.radians(hi_deg)
        acts_xml.append(
            f'    <position name="act_{jname}" joint="{jname}" kp="{kp:.3f}" kv="{kv:.3f}" '
            f'ctrlrange="{lo_r:.5f} {hi_r:.5f}" forcerange="{-force:.3f} {force:.3f}"/>'
        )
        pd_specs.append({"led": jname, "kp": round(kp, 3), "kv": round(kv, 3), "forcerange": round(force, 3)})
        aktuatorer.append(f"act_{jname}")

    S_KP = 1.35
    S_KV = 2.40

    # Alt 6965 P0.2: Anatomisk has-/ankelspärr på bakbenen (bak_fot_*_pitch [-28, +28] -> >= 38° lutning, 0 Z-kollaps!)
    bak_xml = []
    for side in ("H", "V"):
        r_lar = P[f"bak_lar_{side}"] - P["backen"]
        r_sk = P[f"bak_skank_{side}"] - P[f"bak_lar_{side}"]
        r_fot = P[f"bak_fot_{side}"] - P[f"bak_skank_{side}"]
        x0_s, x1_s = bak_cx_rel - bak_hx, bak_cx_rel + bak_hx
        y0_b, y1_b = -bak_hy, +bak_hy
        z_site = -P[f"bak_fot_{side}"][2]
        fot_geoms = (
            f'  <geom name="geom_bak_fot_{side}" type="capsule" fromto="{x0_s:.5f} 0.0 {bak_cz:.5f} {x1_s:.5f} 0.0 {bak_cz:.5f}" '
            f'size="{r_sole:.4f}" mass="40.0" material="fot_mat" solref="{solref_str}" contype="2" conaffinity="1"/>\n'
            f'  <geom name="geom_bak_fot_{side}_bredd" type="capsule" fromto="{bak_cx_rel:.5f} {y0_b:.5f} {bak_cz:.5f} {bak_cx_rel:.5f} {y1_b:.5f} {bak_cz:.5f}" '
            f'size="{r_sole:.4f}" mass="30.0" material="fot_mat" solref="{solref_str}" contype="2" conaffinity="1"/>'
        )
        fot_sites = (
            f'  <site name="bak_fot_{side}_spets" pos="{x1_s + r_sole:.5f} 0.0 {z_site:.5f}" size="0.030"/>\n'
            f'  <site name="bak_fot_{side}_hal" pos="{x0_s - r_sole:.5f} 0.0 {z_site:.5f}" size="0.030"/>'
        )
        add_act(f"bak_lar_{side}_pitch",   -38, 38, 340000*S_KP, 22000*S_KV, 140000*S_KP)
        add_act(f"bak_lar_{side}_roll",    -10, 10, 220000*S_KP, 15000*S_KV,  90000*S_KP)
        add_act(f"bak_lar_{side}_yaw",     -16, 16, 130000*S_KP,  9000*S_KV,  55000*S_KP)
        add_act(f"bak_skank_{side}_pitch", -38, 35, 310000*S_KP, 20000*S_KV, 125000*S_KP)
        add_act(f"bak_fot_{side}_pitch",   -28, 28, 280000*S_KP, 18500*S_KV, 110000*S_KP)
        add_act(f"bak_fot_{side}_roll",     -6,  6, 185000*S_KP, 12500*S_KV,  72000*S_KP)
        fot_b = body_xml(
            f"bak_fot_{side}", r_fot, np.array([bak_cx_rel, 0.0, bak_cz]), 0.055, M[f"bak_fot_{side}"],
            [(f"bak_fot_{side}_pitch", "0 1 0", -28, 28, 0.08), (f"bak_fot_{side}_roll", "1 0 0", -6, 6, 0.08)],
            extra_geoms=fot_geoms, extra_sites=fot_sites, contype=0, conaffinity=0, geom_suffix="_vrist",
        )
        sk_b = body_xml(
            f"bak_skank_{side}", r_sk, r_fot, 0.15, M[f"bak_skank_{side}"],
            [(f"bak_skank_{side}_pitch", "0 1 0", -38, 35, 0.15)], children_xml=fot_b,
        )
        lar_b = body_xml(
            f"bak_lar_{side}", r_lar, r_sk, 0.44, M[f"bak_lar_{side}"],
            [(f"bak_lar_{side}_pitch", "0 1 0", -38, 38, 0.60),
             (f"bak_lar_{side}_roll", "1 0 0", -10, 10, 0.60),
             (f"bak_lar_{side}_yaw", "0 0 1", -16, 16, 0.60)], children_xml=sk_b,
        )
        bak_xml.append(lar_b)

    add_act("rygg_bak_pitch",  -6, 6, 540000*S_KP, 36000*S_KV, 210000*S_KP)
    add_act("rygg_bak_yaw",    -6, 6, 160000*S_KP, 11000*S_KV,  62000*S_KP)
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
            f'  <geom name="geom_fram_fot_{side}" type="capsule" fromto="{x0_s:.5f} 0.0 {fram_cz:.5f} {x1_s:.5f} 0.0 {fram_cz:.5f}" '
            f'size="{r_sole:.4f}" mass="22.0" material="fot_mat" solref="{solref_str}" contype="2" conaffinity="1"/>\n'
            f'  <geom name="geom_fram_fot_{side}_bredd" type="capsule" fromto="{fram_cx_rel:.5f} {y0_b:.5f} {fram_cz:.5f} {fram_cx_rel:.5f} {y1_b:.5f} {fram_cz:.5f}" '
            f'size="{r_sole:.4f}" mass="14.0" material="fot_mat" solref="{solref_str}" contype="2" conaffinity="1"/>'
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
        fot_b = body_xml(
            f"fram_fot_{side}", r_fot, np.array([fram_cx_rel, 0.0, fram_cz]), 0.055, M[f"fram_fot_{side}"],
            [(f"fram_fot_{side}_pitch", "0 1 0", -35, 35, 0.06), (f"fram_fot_{side}_roll", "1 0 0", -6, 6, 0.06)],
            extra_geoms=fot_geoms, extra_sites=fot_sites, contype=0, conaffinity=0, geom_suffix="_vrist",
        )
        sk_b = body_xml(
            f"fram_skank_{side}", r_sk, r_fot, 0.12, M[f"fram_skank_{side}"],
            [(f"fram_skank_{side}_pitch", "0 1 0", -45, 30, 0.08)], children_xml=fot_b,
        )
        lar_b = body_xml(
            f"fram_lar_{side}", r_lar, r_sk, 0.26, M[f"fram_lar_{side}"],
            [(f"fram_lar_{side}_pitch", "0 1 0", -35, 35, 0.35),
             (f"fram_lar_{side}_roll", "1 0 0", -12, 12, 0.35),
             (f"fram_lar_{side}_yaw", "0 0 1", -15, 15, 0.35)], children_xml=sk_b,
        )
        fram_xml.append(lar_b)

    add_act("hals_bas_pitch",  -25, 25, 140000*S_KP, 9500*S_KV, 54000*S_KP)
    add_act("hals_bas_yaw",    -25, 25,  72000*S_KP, 4900*S_KV, 28000*S_KP)
    add_act("hals_topp_pitch", -25, 25,  96000*S_KP, 6500*S_KV, 38000*S_KP)
    add_act("hals_topp_yaw",   -25, 25,  54000*S_KP, 3700*S_KV, 21000*S_KP)
    add_act("hals_topp_roll",  -12, 12,  40000*S_KP, 2700*S_KV, 15500*S_KP)
    add_act("huvud_pitch",     -15, 15,  62000*S_KP, 4200*S_KV, 24000*S_KP)
    add_act("huvud_yaw",       -15, 15,  38000*S_KP, 2600*S_KV, 15000*S_KP)
    add_act("huvud_roll",       -6,  6,  30000*S_KP, 2000*S_KV, 11800*S_KP)
    add_act("kake_pitch",        0, 35,  14000*S_KP,  950*S_KV,  5400*S_KP)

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
    xml_str = f'''<mujoco model="Edmontosaurus_Alt6965_Omg3_Universell">
  <compiler angle="degree" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="50" ls_iterations="10"/>
  <asset>
    <material name="kropp_mat" rgba="0.58 0.50 0.36 1"/>
    <material name="fot_mat" rgba="0.34 0.30 0.24 1"/>
  </asset>
  <worldbody>
    <geom name="mark_plan" type="plane" pos="0 0 0" size="80 80 0.1" friction="1.0 0.02 0.005" solref="{solref_str}" contype="1" conaffinity="7"/>
    <body name="backen" pos="0 0 {hoft_hojd_m:.5f}">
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
    xml_p = ART_DIR / "Edmontosaurus_alt6965.xml"
    xml_p.write_text(xml_str, encoding="utf-8")

    m = mujoco.MjModel.from_xml_path(str(xml_p))
    assert m.nu == 45
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for _ in range(200):
        mujoco.mj_step(m, d)
    q_stand = d.qpos.copy()
    q_stand[:2] = 0.0

    map_out = dict(old_map)
    map_out.update({
        "art": "Edmontosaurus_annectens",
        "massa_kg": round(float(np.sum(m.body_mass)), 1),
        "sum_segment_massa_kg": round(float(np.sum(m.body_mass)), 1),
        "hoft_m": round(hoft_hojd_m, 4),
        "fot_bredd_frigang_mm": 180.0,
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

    # Mät exakt ben-Jacobian för att matcha referensfotsvep med skrittfart v_skritt (~1,15 m/s) och ge >= 18 cm bakfotslyft!
    jnames = [m.joint(int(m.actuator_trnid[i, 0])).name for i in range(m.nu)]
    idx_j = {nm: i for i, nm in enumerate(jnames)}

    def _jac(jnm: str, gnm: str) -> tuple[float, float]:
        d0 = mujoco.MjData(m)
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gnm)
        mujoco.mj_forward(m, d0)
        p0 = d0.geom_xpos[gid].copy()
        d0.qpos[7 + idx_j[jnm]] = 0.10
        mujoco.mj_forward(m, d0)
        dp = (d0.geom_xpos[gid] - p0) / 0.10
        return float(dp[0]), float(dp[2])

    dx_fl, _ = _jac("fram_lar_H_pitch", "geom_fram_fot_H")
    dx_bl, _ = _jac("bak_lar_H_pitch", "geom_bak_fot_H")
    _, dz_fs = _jac("fram_skank_H_pitch", "geom_fram_fot_H")
    _, dz_bs = _jac("bak_skank_H_pitch", "geom_bak_fot_H")
    print(f"Jacobian: fram_lar dx={dx_fl:+.3f} m/rad, bak_lar dx={dx_bl:+.3f} m/rad | fram_sk dz={dz_fs:+.3f}, bak_sk dz={dz_bs:+.3f}")

    # Bygg 4-takts elefantgångs-referens synkad med Alexander-takt (Fr=0.045 -> v_ref=1.15 m/s, cykel_s=1.70 s, duty=0.76)
    N = 128
    u = np.linspace(0.0, 1.0, N, endpoint=False)
    fr_skritt = 0.045
    v_ref = ug.froude_till_fart(fr_skritt, hoft_hojd_m)   # ~1.15 m/s
    cykel_s = ug.alexander_cykeltid(fr_skritt, hoft_hojd_m)  # ~1.70 s
    duty = 0.78
    q_ref = np.zeros((N, m.nu), dtype=np.float32)

    # Beräkna exakt höft-/axelvinkelamplitud så fotens bakåtsvep under stödfasen exakt matchar v_ref * cykel_s * duty!
    steg_svep_m = v_ref * cykel_s * duty
    amp_fram_deg = min(17.0, max(10.0, math.degrees(0.5 * steg_svep_m / max(0.5, abs(dx_fl)))))
    amp_bak_deg = min(15.5, max(9.5, math.degrees(0.5 * steg_svep_m / max(0.5, abs(dx_bl)))))
    # Om dx/d(lar) < 0 så ger ÖKANDE lar (sgn=+1) bakåtsvep (dx_fot < 0 -> kroppen drivs framåt +X)!
    sgn_fl = 1.0 if dx_fl < 0 else -1.0
    sgn_bl = 1.0 if dx_bl < 0 else -1.0
    sgn_fs_up = 1.0 if dz_fs > 0 else -1.0
    sgn_bs_up = 1.0 if dz_bs > 0 else -1.0

    def elefant_ben(u_arr, td, amp_deg, sgn_sweep, sk_lift_deg, sgn_sk_up, lar_sw_extra_deg=0.0):
        uf = (u_arr - td) % 1.0
        in_st = uf < duty
        s_st = np.clip(uf / duty, 0.0, 1.0)
        s_sw = np.clip((uf - duty) / (1.0 - duty), 0.0, 1.0)
        # Mjukt framåt->bakåt svep i stödfas, C1-sinus tillbaka i svingfas
        lar_st = sgn_sweep * amp_deg * (2.0 * s_st - 1.0)
        lar_sw = sgn_sweep * amp_deg * np.cos(math.pi * s_sw) + sgn_sweep * (-lar_sw_extra_deg) * np.sin(math.pi * s_sw)
        lar = np.where(in_st, lar_st, lar_sw)
        sw_bell = np.where(in_st, 0.0, np.sin(math.pi * s_sw) ** 1.35)
        sk = sgn_sk_up * sk_lift_deg * sw_bell
        # Håll foten helt plan mot golvet under stödfas och lätt vinklad i sving (inom [-24, +24]!)
        fot = np.clip(-0.72 * lar - 0.55 * sk, -22.0, 22.0)
        return np.radians(lar), np.radians(sk), np.radians(fot)

    # Touchdown-tider: FR=0.00, RL=0.25, FL=0.50, RR=0.75 (ren 4-takts elefantgång, 100 % V/H-symmetrisk!)
    # Mjukare frambenslyft (~12 cm) så 10,5-tons framkroppen aldrig studsar, och rent ~17 cm bakfotslyft!
    td_map = {"fram_H": 0.00, "bak_V": 0.25, "fram_V": 0.50, "bak_H": 0.75}
    for prefix, amp_d, sgn_s, sk_d, sgn_u, extra_l in (
        ("fram", min(11.5, amp_fram_deg), sgn_fl, 9.0,  sgn_fs_up, 1.5),
        ("bak",  min(12.5, amp_bak_deg),  sgn_bl, 19.0, sgn_bs_up, 3.5),
    ):
        for side in ("H", "V"):
            l_r, s_r, f_r = elefant_ben(u, td_map[f"{prefix}_{side}"], amp_d, sgn_s, sk_d, sgn_u, extra_l)
            q_ref[:, idx_j[f"{prefix}_lar_{side}_pitch"]] = l_r
            q_ref[:, idx_j[f"{prefix}_skank_{side}_pitch"]] = s_r
            q_ref[:, idx_j[f"{prefix}_fot_{side}_pitch"]] = f_r

    # Levande motfas-svansvåg A_k * sin(2*pi*phi - 0.15*k) (Astra Alt 6965: ±6–11° yaw + ±2,5–4° pitch!)
    # Perfekt V/H-spegelsymmetrisk: sin(2*pi*(u + 0.5)) == -sin(2*pi*u) för yaw, och 2x-frekvens för vertikal följerörelse!
    phi = 2.0 * math.pi * u
    q_ref[:, idx_j["svans_rot_yaw"]]     = np.radians(5.5 * np.sin(phi - 0.15 * 0))
    q_ref[:, idx_j["svans_mitt_yaw"]]    = np.radians(7.5 * np.sin(phi - 0.15 * 1))
    q_ref[:, idx_j["svans_spets_yaw"]]   = np.radians(9.5 * np.sin(phi - 0.15 * 2))
    q_ref[:, idx_j["svans_rot_pitch"]]   = np.radians(2.5 * np.sin(2.0 * phi - 0.25))
    q_ref[:, idx_j["svans_mitt_pitch"]]  = np.radians(3.2 * np.sin(2.0 * phi - 0.55))
    q_ref[:, idx_j["svans_spets_pitch"]] = np.radians(4.0 * np.sin(2.0 * phi - 0.85))

    # Mjuk naturlig nack- och huvudföljsamhet (3–5° pitch i takt med frambensstegen, 0° sidovaj!)
    q_ref[:, idx_j["hals_bas_pitch"]]  = np.radians(3.2 * np.sin(2.0 * phi + 0.30))
    q_ref[:, idx_j["hals_topp_pitch"]] = np.radians(-2.2 * np.sin(2.0 * phi + 0.55))
    q_ref[:, idx_j["huvud_pitch"]]     = np.radians(-3.5 * np.sin(2.0 * phi + 0.70))

    # Kontrollera 0,000000 rad V/H-symmetri (shift N//2 + teckenvänd yaw/roll)
    half = N // 2
    max_asym = 0.0
    for nm, i in idx_j.items():
        if "_V_" in nm:
            j = idx_j[nm.replace("_V_", "_H_")]
            sgn = -1.0 if ("_roll" in nm or "_yaw" in nm) else 1.0
            max_asym = max(max_asym, float(np.max(np.abs(q_ref[:, i] - sgn * np.roll(q_ref[:, j], half)))))
        elif nm.endswith(("_yaw", "_roll")):
            max_asym = max(max_asym, float(np.max(np.abs(q_ref[:, i] + np.roll(q_ref[:, i], half)))))
    print(f"q_ref V/H-symmetri max_asym={max_asym:.6f} rad | v_ref={v_ref:.3f} m/s cykel={cykel_s:.3f} s amp_f={amp_fram_deg:.1f}° amp_b={amp_bak_deg:.1f}°")
    assert max_asym < 1e-5, f"Asymmetri i q_ref: {max_asym}"

    # Mät verklig max svinghöjd i q_ref (kinematiskt) för fram & bak!
    d_k = mujoco.MjData(m)
    gids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ("geom_fram_fot_H", "geom_fram_fot_V", "geom_bak_fot_H", "geom_bak_fot_V")]
    z_kin = np.zeros((N, 4))
    for k in range(N):
        d_k.qpos[:] = q_stand
        d_k.qpos[7:] = q_ref[k]
        mujoco.mj_forward(m, d_k)
        for fi, g in enumerate(gids):
            z_kin[k, fi] = float(d_k.geom_xpos[g, 2] - m.geom_size[g, 0] - m.geom_size[g, 1] * abs(d_k.geom_xmat[g, 8]))
        z_kin[k] -= np.min(z_kin[k])
    print(f"q_ref kinematisk svingfrigång [FR, FL, RR, RL] max cm: {np.round(100.0 * np.max(z_kin, axis=0), 1)}")

    ref_p = ART_DIR / "Edmontosaurus_ref_elefant_alt6965.npz"
    np.savez(
        ref_p,
        q_ref=q_ref,
        v_ref=np.float32(v_ref),
        cykel_s=np.float32(cykel_s),
        duty_factor=np.float32(duty),
        root_z_rel=np.zeros(N, dtype=np.float32),
    )

    # Skriv deklarativ `edmontosaurus_gang_profil.toml` (100 % enligt Astra 6.3:s schema!)
    toml_txt = f'''# Deklarativ artprofil för Alt 6965 Universellt Colab-gångsystem (Edmontosaurus Omgång 3)
[art]
namn = "Edmontosaurus_annectens"
kroppsklass = "tung_fyrbent_elefantgang"
glb = "/home/hakan/sandbox/pi-varelser-alt6719/n10/varelser-ue/Edmontosaurus/edmontosaurus_hunyuan3d_alt6758.glb"
xml = "../arter/Edmontosaurus/Edmontosaurus_alt6965.xml"
mappning = "../arter/Edmontosaurus/Edmontosaurus_mappning.json"
ref_ga = "../arter/Edmontosaurus/Edmontosaurus_ref_elefant_alt6965.npz"

[auto_uppmatt_ur_glb]
glb_sha256 = "{glb_sha}"
massa_kg = {tot_m:.1f}
hoft_hojd_m = {hoft_hojd_m:.4f}
benlangd_fram_m = {benlangd_fram_m:.4f}
benlangd_bak_m = {benlangd_bak_m:.4f}
fot_langd_fram_m = {fot_langd_fram_m:.3f}
fot_langd_bak_m = {fot_langd_bak_m:.3f}
svans_langd_m = {svans_langd_m:.2f}
kropps_langd_m = 13.00

[fartspann]
fr_kryp = 0.015
fr_skritt = 0.045
fr_rask = 0.14
fr_max = 0.25
svang_max_rad_s = 0.28

[anatomi_granser]
bak_metatarsus_min_lut_deg = 38.0
bak_fot_max_flex_deg = 30.0
max_sula_kvot_av_fot = 1.05
krav_contype_sula = 2

[overlinje_liv]
svans_yaw_deg = [6.0, 11.0]
svans_pitch_deg = [2.5, 4.0]
huvud_pitch_deg = [3.0, 5.5]
blick_fixation_s = [0.40, 0.65]

[traning]
timesteps = 32768000
num_envs = 1024
lr = 1.8e-4
ent = 0.0018
num_evals = 12
seed = 6965
'''
    prof_p = PROF_DIR / "edmontosaurus_gang_profil.toml"
    prof_p.write_text(toml_txt, encoding="utf-8")

    # Skapa drive-fri Google Colab-notebook för Edmontosaurus Omgång 3 på universella systemet!
    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Alt 6965 — Edmontosaurus Omgång 3 på universellt Colab-gångsystem (L4/T4 Warp)\n",
                    "100 % drive-fri (`Smurfen1/hcsim-colab`, gren `alt6965-universell-gang`), styrd av `edmontosaurus_gang_profil.toml`.\n",
                    "Inkluderar: 0,44 m digitigrad bakfotssula, >=38° ankelspärr, mass-skalad solref [0.01082, 1.20], per-fot duty + bakfotslyft, levande svansvåg och Grind 0/1/2.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os, subprocess, sys\n",
                    "subprocess.run(['nvidia-smi'], check=True)\n",
                    "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', 'mujoco', 'mujoco-mjx', 'mujoco-playground', 'brax', 'warp-lang'], check=True)\n",
                    "if os.path.exists('/content/hcsim-colab'):\n",
                    "    subprocess.run(['rm', '-rf', '/content/hcsim-colab'], check=True)\n",
                    "subprocess.run(['git', 'clone', '--depth', '1', '-b', 'alt6965-universell-gang', 'https://github.com/Smurfen1/hcsim-colab.git', '/content/hcsim-colab'], check=True)\n",
                    "head = subprocess.check_output(['git', '-C', '/content/hcsim-colab', 'rev-parse', '--short', 'HEAD'], text=True).strip()\n",
                    "print('KLONAD GREN alt6965-universell-gang HEAD =', head)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import subprocess, sys\n",
                    "cmd = [\n",
                    "    sys.executable, '/content/hcsim-colab/trana_universell_gang.py',\n",
                    "    '--profil', '/content/hcsim-colab/alt6965_universell_gang_pkg/profiler/edmontosaurus_gang_profil.toml',\n",
                    "    '--out-dir', '/content/work_alt6965_edmo_omg3',\n",
                    "    '--auto-stopp',\n",
                    "]\n",
                    "print('KÖR:', ' '.join(cmd), flush=True)\n",
                    "res = subprocess.run(cmd)\n",
                    "assert res.returncode == 0, f'Träning gav rc={res.returncode}'\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import hashlib, subprocess\n",
                    "from google.colab import files\n",
                    "ark = '/content/alt6965_edmo_omg3_universell_resultat.tar.gz'\n",
                    "subprocess.run(['tar', '-czf', ark, '-C', '/content', 'work_alt6965_edmo_omg3'], check=True)\n",
                    "sha = hashlib.sha256(open(ark, 'rb').read()).hexdigest()\n",
                    "print('ALT 6965 EDMO OMG3 KLAR | SHA256 =', sha, flush=True)\n",
                    "files.download(ark)\n",
                ],
            },
        ],
    }
    nb_p = REPO / "Alt6965_Edmontosaurus_Omg3_Universell_L4_Warp.ipynb"
    if not nb_p.exists():
        nb_p.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- RÖD-TILL-GRÖN BEVIS AV GRIND 0 ----
    print("\n--- RÖD-TILL-GRÖN TEST AV GRIND 0 (bevisar att gamla 0,84 m sulan + ±40° ankeln stoppas RÖDA!) ---")
    bad_xml = xml_str.replace(
        f'fromto="{bak_cx_rel - bak_hx:.5f} 0.0 {bak_cz:.5f} {bak_cx_rel + bak_hx:.5f} 0.0 {bak_cz:.5f}"',
        f'fromto="-0.71500 0.0 {bak_cz:.5f} 0.01500 0.0 {bak_cz:.5f}"',
    ).replace('range="-28 28"', 'range="-40 40"')
    bad_xml_p = ART_DIR / "_tmp_rodprov_edmo.xml"
    bad_xml_p.write_text(bad_xml, encoding="utf-8")
    bad_prof = ug.las_gang_profil(prof_p)
    import trana_universell_gang as tug
    bad_prof["art"]["xml"] = str(bad_xml_p)
    env_bad, _, _, _, _ = tug._bygg_env_fran_profil(bad_prof, mjx_impl="jax")
    g0_rod = ug.kor_grind0_startkontroll(bad_prof, env_bad, repo_root=REPO, kor_jax_roktest=False)
    bad_xml_p.unlink(missing_ok=True)
    assert not g0_rod["godkand"], "FEL: Grind 0 borde ha blivit RÖD på 0,84 m bakfot + ±40° ankel!"
    print(f"RÖDPROV GRIND 0 BEKRÄFTAT RÖTT ({len(g0_rod['fel'])} fångade fel): {g0_rod['fel']}")

    # ---- GRÖN GRIND 0 VIA trana_universell_gang.py --endast-grind0 ----
    print("\n--- FULL GRÖN GRIND 0 PÅ NYA EDMONTOSAURUS OMGÅNG 3 ---")
    res = subprocess.run(
        [sys.executable, str(REPO / "trana_universell_gang.py"), "--profil", str(prof_p), "--endast-grind0"],
        check=True,
    )
    print("BYGG_ALT6965_EDMO_OMG3_ALLT_GRONT_OK")


if __name__ == "__main__":
    main()
