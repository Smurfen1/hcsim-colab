#!/usr/bin/env python3
"""Bygger båda drive-fria Google Colab L4-paketen och verifierar dem lokalt i MuJoCo 4.1.0 + Alt4759ArtEnv:
  1. Alt 6672 (Colab Plats 1/2): Nya Triceratops horridus V3L (48 aktuatorer) med rörliga skulderblad
     (skulderblad_H/V under rygg_fram), halvutspärrad 143,8° armbåge, 1:1 exakta synliga fotsulor
     (0,282x0,435 m fram / 0,376x0,644 m bak, Y_min=0,0000 m) och 4:51-referens (68 % stöd / 32 % sving,
     v_min=0,45..v_max=2,60 m/s för både tung gång och halvtrav/löpning).
  2. Alt 6677 (Colab Plats 2/2): Filmens övriga 4 huvudarter (Tyrannosaurus_rex först, sedan
     Ankylosaurus_magniventris, Edmontosaurus och Pachycephalosaurus_wyomingensis) med filmens exakta
     gångtakter (ZXLZCCgQexc) och bredare fartspann varmstartade från respektive bästa .pkl.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import pickle
import shutil
import sys
from types import SimpleNamespace as NS

import mujoco
import numpy as np

REPO = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
V3L_SPEC = pathlib.Path("/home/hakan/Projekt/software30/piharness/work/realism-alt6624/alt6672_skulderblad_fysik/alt6672_v3l_skelett_spec.json")
OLD_TRIC_DIR = REPO / "alt6504_tric21dec_pkg/arter/Triceratops_horridus"
sys.path.insert(0, str(REPO / "alt6042_trex_last/kod"))


def gltf_to_mj(p):
    """glTF (X fram, Y upp, Z höger) -> MuJoCo (X fram, Y vänster, Z upp)."""
    return np.array([float(p[0]), -float(p[2]), float(p[1])], dtype=np.float64)


def capsule_inertia(mass: float, p1: np.ndarray, p2: np.ndarray, r: float):
    """Enkel analytisk tröghetstensor för homogen kapsel (positivt definit, stabil i MuJoCo)."""
    mid = 0.5 * (p1 + p2)
    L = float(np.linalg.norm(p2 - p1))
    # Cylinder + halvsfärer approximerat som kapsel runt lokal axel
    I_ax = max(0.05, 0.45 * mass * r * r)
    I_tr = max(0.05, mass * (L * L / 12.0 + 0.35 * r * r))
    if L < 1e-6:
        return mid, (I_tr, I_tr, I_tr, 0.0, 0.0, 0.0)
    u = (p2 - p1) / L
    # I = I_tr * E + (I_ax - I_tr) * (u u^T)
    I_mat = I_tr * np.eye(3) + (I_ax - I_tr) * np.outer(u, u)
    return mid, (
        float(I_mat[0, 0]), float(I_mat[1, 1]), float(I_mat[2, 2]),
        float(I_mat[0, 1]), float(I_mat[0, 2]), float(I_mat[1, 2]),
    )


def fmt_v(v):
    return f"{v[0]:.5f} {v[1]:.5f} {v[2]:.5f}"


def fmt_I(I6):
    return " ".join(f"{x:.6f}" for x in I6)


def bygg_alt6672_v3l_paket():
    spec = json.loads(V3L_SPEC.read_text(encoding="utf-8"))
    old_map = json.loads((OLD_TRIC_DIR / "Triceratops_horridus_mappning.json").read_text(encoding="utf-8"))
    bones = {b["name"]: gltf_to_mj(b["world_pos_m"]) for b in spec["full_benhierarki_54_ben"]}
    soles = spec["synliga_sulmatt_alla_4_fotter"]

    # Exakta världslägen i MuJoCo från V3L-skelettet (1:1 till 0,1 mm!)
    P = {
        "backen": bones["backen"],
        "bak_lar_H": bones["bak_lar_H"], "bak_skank_H": bones["bak_skank_H"], "bak_fot_H": bones["bak_fot_H"],
        "bak_lar_V": bones["bak_lar_V"], "bak_skank_V": bones["bak_skank_V"], "bak_fot_V": bones["bak_fot_V"],
        "rygg_bak": bones["rygg0"], "rygg_mitt": bones["rygg1"], "rygg_fram": bones["rygg2"],
        "skulderblad_H": bones["skulderblad_H"], "fram_lar_H": bones["fram_lar_H"],
        "fram_skank_H": bones["fram_skank_H"], "fram_fot_H": bones["fram_fot_H"],
        "skulderblad_V": bones["skulderblad_V"], "fram_lar_V": bones["fram_lar_V"],
        "fram_skank_V": bones["fram_skank_V"], "fram_fot_V": bones["fram_fot_V"],
        "hals_bas": bones["hals0"], "hals_topp": bones["hals1"], "huvud": bones["huvud"],
        "svans_rot": bones["svans0"], "svans_mitt": bones["svans2"], "svans_spets": bones["svans4"],
    }
    # Förändringar som säkerställer exakt spegelsymmetri mellan H och V (H: y<0, V: y>0)
    for base in ("bak_lar", "bak_skank", "bak_fot", "skulderblad", "fram_lar", "fram_skank", "fram_fot"):
        ph, pv = P[f"{base}_H"], P[f"{base}_V"]
        xm = 0.5 * (ph[0] + pv[0])
        ym = 0.5 * (abs(ph[1]) + abs(pv[1]))
        zm = 0.5 * (ph[2] + pv[2])
        P[f"{base}_H"] = np.array([xm, -ym, zm])
        P[f"{base}_V"] = np.array([xm, +ym, zm])

    # Synliga sulmått (spegelsymmetriserade < 1 mm för involutiv spegelsymmetri i MuJoCo Warp!)
    r_sole = 0.045
    sf_h = soles["fram_fot_H"]["synlig_sula_y_lt_45mm"]
    sf_v = soles["fram_fot_V"]["synlig_sula_y_lt_45mm"]
    fram_Lx = 0.5 * (sf_h["langd_x_m"] + sf_v["langd_x_m"])       # ~0.2819 m
    fram_Wy = 0.5 * (sf_h["bredd_z_m"] + sf_v["bredd_z_m"])       # ~0.4351 m
    fram_cx_rel = 0.5 * (sf_h["sulcentrum_rel_fotben_world_m"][0] + sf_v["sulcentrum_rel_fotben_world_m"][0])  # ~-0.0219 m
    fram_cz = -(P["fram_fot_H"][2] - r_sole)                      # så botten = Z=0.0000 m exakt!
    fram_hx = max(0.03, 0.5 * fram_Lx - r_sole)
    fram_hy = max(0.05, 0.5 * fram_Wy - r_sole)

    sb_h = soles["bak_fot_H"]["synlig_sula_y_lt_45mm"]
    sb_v = soles["bak_fot_V"]["synlig_sula_y_lt_45mm"]
    bak_Lx = 0.5 * (sb_h["langd_x_m"] + sb_v["langd_x_m"])        # ~0.3756 m
    bak_Wy = 0.5 * (sb_h["bredd_z_m"] + sb_v["bredd_z_m"])        # ~0.6437 m
    bak_cx_rel = 0.5 * (sb_h["sulcentrum_rel_fotben_world_m"][0] + sb_v["sulcentrum_rel_fotben_world_m"][0])   # ~-0.2322 m
    bak_cy_abs = 0.5 * (abs(sb_h["sulcentrum_rel_fotben_world_m"][2]) + abs(sb_v["sulcentrum_rel_fotben_world_m"][2]))  # ~0.0527 m inåt mot mittlinjen
    bak_cz = -(P["bak_fot_H"][2] - r_sole)                        # så botten = Z=0.0000 m exakt!
    bak_hx = max(0.04, 0.5 * bak_Lx - r_sole)
    bak_hy = max(0.08, 0.5 * bak_Wy - r_sole)

    # Massfördelning ~7 400 kg (balanserad över 4-fots stödpolygonen: 58 % fram / 42 % bak!)
    M = {
        "backen": 2020.0,
        "rygg_bak": 1680.0, "rygg_mitt": 960.0, "rygg_fram": 440.0,
        "skulderblad_H": 85.0, "skulderblad_V": 85.0,
        "fram_lar_H": 52.0, "fram_lar_V": 52.0,
        "fram_skank_H": 22.0, "fram_skank_V": 22.0,
        "fram_fot_H": 24.0, "fram_fot_V": 24.0,
        "bak_lar_H": 95.0, "bak_lar_V": 95.0,
        "bak_skank_H": 36.0, "bak_skank_V": 36.0,
        "bak_fot_H": 26.0, "bak_fot_V": 26.0,
        "hals_bas": 340.0, "hals_topp": 190.0, "huvud": 690.0,
        "svans_rot": 340.0, "svans_mitt": 90.0, "svans_spets": 40.0,
    }

    # Aktuator- och ledlista (48 st: exakt samma ordning som gamla 44 + 4 skulderbladsleder!)
    acts_xml = []
    pd_specs = []
    aktuatorer = []

    def add_act(jname: str, lo_deg: float, hi_deg: float, kp: float, kv: float, force: float):
        lo_r, hi_r = math.radians(lo_deg), math.radians(hi_deg)
        acts_xml.append(
            f'    <position name="act_{jname}" joint="{jname}" kp="{kp:.3f}" kv="{kv:.3f}" '
            f'ctrllimited="true" ctrlrange="{lo_r:.5f} {hi_r:.5f}" forcelimited="true" forcerange="{-force:.3f} {force:.3f}"/>'
        )
        pd_specs.append({"led": jname, "max_tau": round(force, 3), "kp": round(kp, 3), "kv": round(kv, 3), "lim_grad": round(max(abs(lo_deg), abs(hi_deg)), 2)})
        aktuatorer.append({"namn": f"act_{jname}", "led": jname, "gear_Nm": round(force, 3), "lo_rad": round(lo_r, 5), "hi_rad": round(hi_r, 5), "lim_grad": round(max(abs(lo_deg), abs(hi_deg)), 2)})

    def body_xml(name, rel_pos, p_end_rel, rad, mass, joints, children_xml="", extra_geoms="", extra_sites=""):
        com, I6 = capsule_inertia(mass, np.zeros(3), p_end_rel, rad)
        lines = [f'<body name="{name}" pos="{fmt_v(rel_pos)}">']
        lines.append(f'  <inertial pos="{fmt_v(com)}" mass="{mass:.3f}" fullinertia="{fmt_I(I6)}"/>')
        for jn, axis, lo_d, hi_d, arm_v in joints:
            lines.append(f'  <joint name="{jn}" type="hinge" axis="{axis}" range="{lo_d:.2f} {hi_d:.2f}" armature="{arm_v:.6f}" damping="0.0"/>')
        if float(np.linalg.norm(p_end_rel)) > 1e-4:
            lines.append(f'  <geom name="geom_{name}" type="capsule" fromto="0 0 0 {fmt_v(p_end_rel)}" size="{rad:.4f}" mass="{mass:.4f}" material="kropp_mat" contype="4" conaffinity="1"/>')
        if extra_geoms:
            lines.append(extra_geoms)
        if extra_sites:
            lines.append(extra_sites)
        if children_xml:
            lines.append(children_xml)
        lines.append("</body>")
        return "\n".join(lines)

    # Bygg bakben (H, V)
    bak_xml = []
    for side, sgn in (("H", -1.0), ("V", +1.0)):
        r_lar = P[f"bak_lar_{side}"] - P["backen"]
        r_sk = P[f"bak_skank_{side}"] - P[f"bak_lar_{side}"]
        r_fot = P[f"bak_fot_{side}"] - P[f"bak_skank_{side}"]
        cy_s = -sgn * bak_cy_abs  # H (sgn=-1): +bak_cy_abs inåt mot Y=0; V (sgn=+1): -bak_cy_abs inåt mot Y=0!
        x0_s, x1_s = bak_cx_rel - bak_hx, bak_cx_rel + bak_hx
        y0_b, y1_b = cy_s - bak_hy, cy_s + bak_hy
        z_site = -(P[f"bak_fot_{side}"][2])  # Z = 0.0000 exakt!
        fot_geoms = (
            f'  <geom name="geom_bak_fot_{side}_sula" type="capsule" fromto="{x0_s:.5f} {cy_s:.5f} {bak_cz:.5f} {x1_s:.5f} {cy_s:.5f} {bak_cz:.5f}" size="{r_sole:.4f}" mass="15.0" material="fot_mat" contype="2" conaffinity="1"/>\n'
            f'  <geom name="geom_bak_fot_{side}_bredd" type="capsule" fromto="{bak_cx_rel:.5f} {y0_b:.5f} {bak_cz:.5f} {bak_cx_rel:.5f} {y1_b:.5f} {bak_cz:.5f}" size="{r_sole:.4f}" mass="11.0" material="fot_mat" contype="2" conaffinity="1"/>'
        )
        fot_sites = (
            f'  <site name="bak_fot_{side}_spets" pos="{x1_s + r_sole:.5f} {cy_s:.5f} {z_site:.5f}" size="0.025"/>\n'
            f'  <site name="bak_fot_{side}_hal" pos="{x0_s - r_sole:.5f} {cy_s:.5f} {z_site:.5f}" size="0.025"/>'
        )
        add_act(f"bak_lar_{side}_pitch", -45, 45, 285000, 19000, 100000)
        add_act(f"bak_lar_{side}_roll",  -12, 12, 205000, 13600, 72000)
        add_act(f"bak_lar_{side}_yaw",   -25, 25, 115000,  7600, 40000)
        add_act(f"bak_skank_{side}_pitch", -60, 60, 265000, 17600, 93000)
        add_act(f"bak_fot_{side}_pitch", -40, 40, 265000, 17600, 93000)
        add_act(f"bak_fot_{side}_roll",   -6,  6, 185000, 12200, 64000)

        fot_b = body_xml(
            f"bak_fot_{side}", r_fot, np.array([bak_cx_rel, cy_s, bak_cz]), 0.08, M[f"bak_fot_{side}"],
            [(f"bak_fot_{side}_pitch", "0 1 0", -40, 40, 0.06), (f"bak_fot_{side}_roll", "1 0 0", -6, 6, 0.06)],
            extra_geoms=fot_geoms, extra_sites=fot_sites,
        )
        sk_b = body_xml(
            f"bak_skank_{side}", r_sk, r_fot, 0.16, M[f"bak_skank_{side}"],
            [(f"bak_skank_{side}_pitch", "0 1 0", -60, 60, 0.10)],
            children_xml=fot_b,
        )
        lar_b = body_xml(
            f"bak_lar_{side}", r_lar, r_sk, 0.36, M[f"bak_lar_{side}"],
            [(f"bak_lar_{side}_pitch", "0 1 0", -45, 45, 0.50),
             (f"bak_lar_{side}_roll", "1 0 0", -12, 12, 0.50),
             (f"bak_lar_{side}_yaw", "0 0 1", -25, 25, 0.50)],
            children_xml=sk_b,
        )
        bak_xml.append(lar_b)

    # Ryggkedja + NYA RÖRLIGA SKULDERBLAD (skulderblad_H/V) -> halvutspärrade framben -> 1:1 framfötter!
    add_act("rygg_bak_pitch", -6, 6, 520000, 35000, 182000)
    add_act("rygg_bak_yaw",   -6, 6, 145000,  9600,  50000)
    add_act("rygg_mitt_pitch", -8, 8, 365000, 24500, 128000)
    add_act("rygg_mitt_yaw",   -8, 8, 115000,  7700,  40000)
    add_act("rygg_fram_pitch", -8, 8, 265000, 17600,  93000)
    add_act("rygg_fram_yaw",   -8, 8,  90000,  6000,  31500)

    fram_xml = []
    for side in ("H", "V"):
        r_skuld = P[f"skulderblad_{side}"] - P["rygg_fram"]
        r_lar = P[f"fram_lar_{side}"] - P[f"skulderblad_{side}"]
        r_sk = P[f"fram_skank_{side}"] - P[f"fram_lar_{side}"]
        r_fot = P[f"fram_fot_{side}"] - P[f"fram_skank_{side}"]
        x0_s, x1_s = fram_cx_rel - fram_hx, fram_cx_rel + fram_hx
        y0_b, y1_b = -fram_hy, +fram_hy
        z_site = -(P[f"fram_fot_{side}"][2])  # Z = 0.0000 exakt!
        fot_geoms = (
            f'  <geom name="geom_fram_fot_{side}_sula" type="capsule" fromto="{x0_s:.5f} 0.0 {fram_cz:.5f} {x1_s:.5f} 0.0 {fram_cz:.5f}" size="{r_sole:.4f}" mass="14.0" material="fot_mat" contype="2" conaffinity="1"/>\n'
            f'  <geom name="geom_fram_fot_{side}_bredd" type="capsule" fromto="{fram_cx_rel:.5f} {y0_b:.5f} {fram_cz:.5f} {fram_cx_rel:.5f} {y1_b:.5f} {fram_cz:.5f}" size="{r_sole:.4f}" mass="10.0" material="fot_mat" contype="2" conaffinity="1"/>'
        )
        fot_sites = (
            f'  <site name="fram_fot_{side}_spets" pos="{x1_s + r_sole:.5f} 0.0 {z_site:.5f}" size="0.025"/>\n'
            f'  <site name="fram_fot_{side}_hal" pos="{x0_s - r_sole:.5f} 0.0 {z_site:.5f}" size="0.025"/>'
        )
        # V3L rekommenderade rörelseomfång (speglade symmetriskt H <-> V!)
        add_act(f"skulderblad_{side}_pitch", -14, 14, 380000, 25500, 133000)
        add_act(f"skulderblad_{side}_roll",   -8,  8, 260000, 17400,  91000)
        add_act(f"fram_lar_{side}_pitch",    -35, 35, 345000, 23000, 121000)
        add_act(f"fram_lar_{side}_roll",     -15, 15, 205000, 13600,  72000)
        add_act(f"fram_lar_{side}_yaw",      -15, 15, 122000,  8100,  42500)
        add_act(f"fram_skank_{side}_pitch",  -45, 25, 305000, 20300, 106500)
        add_act(f"fram_fot_{side}_pitch",    -28, 22, 265000, 17600,  92500)
        add_act(f"fram_fot_{side}_roll",      -6,  6, 165000, 11000,  57500)

        fot_b = body_xml(
            f"fram_fot_{side}", r_fot, np.array([fram_cx_rel, 0.0, fram_cz]), 0.08, M[f"fram_fot_{side}"],
            [(f"fram_fot_{side}_pitch", "0 1 0", -28, 22, 0.04), (f"fram_fot_{side}_roll", "1 0 0", -6, 6, 0.04)],
            extra_geoms=fot_geoms, extra_sites=fot_sites,
        )
        sk_b = body_xml(
            f"fram_skank_{side}", r_sk, r_fot, 0.145, M[f"fram_skank_{side}"],
            [(f"fram_skank_{side}_pitch", "0 1 0", -45, 25, 0.04)],
            children_xml=fot_b,
        )
        lar_b = body_xml(
            f"fram_lar_{side}", r_lar, r_sk, 0.21, M[f"fram_lar_{side}"],
            [(f"fram_lar_{side}_pitch", "0 1 0", -35, 35, 0.25),
             (f"fram_lar_{side}_roll", "1 0 0", -15, 15, 0.25),
             (f"fram_lar_{side}_yaw", "0 0 1", -15, 15, 0.25)],
            children_xml=sk_b,
        )
        skuld_b = body_xml(
            f"skulderblad_{side}", r_skuld, r_lar, 0.22, M[f"skulderblad_{side}"],
            [(f"skulderblad_{side}_pitch", "0 1 0", -14, 14, 0.40),
             (f"skulderblad_{side}_roll", "1 0 0", -8, 8, 0.40)],
            children_xml=lar_b,
        )
        fram_xml.append(skuld_b)

    # Hals & huvud (stabiliserad nackdämpare enligt 4:51 nyckel 4!)
    add_act("hals_bas_pitch",  -25, 25, 150000, 10000, 52000)
    add_act("hals_bas_yaw",    -25, 25,  76000,  5100, 26500)
    add_act("hals_topp_pitch", -25, 25, 105000,  7000, 36500)
    add_act("hals_topp_yaw",   -25, 25,  58000,  3900, 20500)
    add_act("hals_topp_roll",  -12, 12,  42000,  2800, 14800)
    add_act("huvud_pitch",     -15, 15,  68000,  4500, 23800)
    add_act("huvud_yaw",       -15, 15,  42000,  2800, 14800)
    add_act("huvud_roll",       -6,  6,  34000,  2250, 11900)

    r_hb = P["hals_bas"] - P["rygg_fram"]
    r_ht = P["hals_topp"] - P["hals_bas"]
    r_huv = P["huvud"] - P["hals_topp"]
    huv_end = np.array([0.85, 0.0, 0.0])
    huv_b = body_xml(
        "huvud", r_huv, huv_end, 0.55, M["huvud"],
        [("huvud_pitch", "0 1 0", -15, 15, 0.50), ("huvud_yaw", "0 0 1", -15, 15, 0.50), ("huvud_roll", "1 0 0", -6, 6, 0.50)],
        extra_sites=f'  <site name="huvud_site" pos="{fmt_v(huv_end)}" size="0.039"/>',
    )
    ht_b = body_xml(
        "hals_topp", r_ht, r_huv, 0.34, M["hals_topp"],
        [("hals_topp_pitch", "0 1 0", -25, 25, 0.50), ("hals_topp_yaw", "0 0 1", -25, 25, 0.50), ("hals_topp_roll", "1 0 0", -12, 12, 0.50)],
        children_xml=huv_b,
    )
    hb_b = body_xml(
        "hals_bas", r_hb, r_ht, 0.44, M["hals_bas"],
        [("hals_bas_pitch", "0 1 0", -25, 25, 0.50), ("hals_bas_yaw", "0 0 1", -25, 25, 0.50)],
        children_xml=ht_b,
    )

    r_rf = P["rygg_fram"] - P["rygg_mitt"]
    r_rm = P["rygg_mitt"] - P["rygg_bak"]
    r_rb = P["rygg_bak"] - P["backen"]
    rf_b = body_xml(
        "rygg_fram", r_rf, P["hals_bas"] - P["rygg_fram"], 0.48, M["rygg_fram"],
        [("rygg_fram_pitch", "0 1 0", -8, 8, 0.50), ("rygg_fram_yaw", "0 0 1", -8, 8, 0.50)],
        children_xml="\n".join(fram_xml + [hb_b]),
    )
    rm_b = body_xml(
        "rygg_mitt", r_rm, r_rf, 0.52, M["rygg_mitt"],
        [("rygg_mitt_pitch", "0 1 0", -8, 8, 0.50), ("rygg_mitt_yaw", "0 0 1", -8, 8, 0.50)],
        children_xml=rf_b,
    )
    rb_b = body_xml(
        "rygg_bak", r_rb, r_rm, 0.52, M["rygg_bak"],
        [("rygg_bak_pitch", "0 1 0", -6, 6, 0.50), ("rygg_bak_yaw", "0 0 1", -6, 6, 0.50)],
        children_xml=rm_b,
    )

    # Svans (tung motviktspendel enligt 4:51 nyckel 4!)
    add_act("svans_rot_pitch",   -16, 16, 265000, 17600, 92500)
    add_act("svans_rot_yaw",     -18, 18, 115000,  7600, 40000)
    add_act("svans_mitt_pitch",  -30, 30, 162000, 10800, 56500)
    add_act("svans_mitt_yaw",    -30, 30,  81000,  5400, 28500)
    add_act("svans_spets_pitch", -35, 35,  73000,  4900, 25500)
    add_act("svans_spets_yaw",   -35, 35,  49000,  3250, 17000)

    r_sr = P["svans_rot"] - P["backen"]
    r_sm = P["svans_mitt"] - P["svans_rot"]
    r_ss = P["svans_spets"] - P["svans_mitt"]
    s_tip = bones["svans5_1"] - P["svans_spets"]
    ss_b = body_xml(
        "svans_spets", r_ss, s_tip, 0.11, M["svans_spets"],
        [("svans_spets_pitch", "0 1 0", -35, 35, 0.22), ("svans_spets_yaw", "0 0 1", -35, 35, 0.22)],
    )
    sm_b = body_xml(
        "svans_mitt", r_sm, r_ss, 0.22, M["svans_mitt"],
        [("svans_mitt_pitch", "0 1 0", -30, 30, 0.36), ("svans_mitt_yaw", "0 0 1", -30, 30, 0.36)],
        children_xml=ss_b,
    )
    sr_b = body_xml(
        "svans_rot", r_sr, r_sm, 0.30, M["svans_rot"],
        [("svans_rot_pitch", "0 1 0", -16, 16, 0.50), ("svans_rot_yaw", "0 0 1", -18, 18, 0.50)],
        children_xml=sm_b,
    )

    # Bäcken
    backen_end = P["rygg_mitt"] - P["backen"]
    b_com, b_I6 = capsule_inertia(M["backen"], np.zeros(3), backen_end, 0.52)

    xml_body = f"""<?xml version="1.0" ?>
<mujoco model="Triceratops_horridus_v3l_alt6672">
  <compiler angle="degree" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="30"/>
  <default>
    <joint damping="0.0" limited="true"/>
    <geom condim="3" friction="1.15 0.02 0.01" margin="0.001" contype="1" conaffinity="1"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.32 0.27 0.21" rgb2="0.26 0.22 0.17" width="512" height="512"/>
    <material name="mark_mat" texture="grid" texrepeat="20 20" reflectance="0.1"/>
    <material name="kropp_mat" rgba="0.42 0.37 0.30 1"/>
    <material name="fot_mat" rgba="0.30 0.26 0.22 1"/>
  </asset>
  <worldbody>
    <light pos="0 -8 12" dir="0 0.6 -0.8" diffuse="0.9 0.88 0.82"/>
    <geom name="mark_plan" type="plane" pos="0 0 0" size="200 200 0.1" material="mark_mat" contype="1" conaffinity="1"/>
    <body name="backen" pos="{fmt_v(P['backen'])}">
      <inertial pos="{fmt_v(b_com)}" mass="{M['backen']:.3f}" fullinertia="{fmt_I(b_I6)}"/>
      <freejoint name="rot_fri"/>
      <geom name="geom_backen" type="capsule" fromto="0 0 0 {fmt_v(backen_end)}" size="0.5200" mass="{M['backen']:.4f}" material="kropp_mat" contype="4" conaffinity="1"/>
      <site name="backen_site" pos="0 0 0" size="0.039"/>
{chr(10).join(bak_xml)}
{rb_b}
{sr_b}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(acts_xml)}
  </actuator>
  <sensor>
    <touch name="kontakt_bak_fot_H_spets" site="bak_fot_H_spets"/>
    <touch name="kontakt_bak_fot_H_hal" site="bak_fot_H_hal"/>
    <touch name="kontakt_bak_fot_V_spets" site="bak_fot_V_spets"/>
    <touch name="kontakt_bak_fot_V_hal" site="bak_fot_V_hal"/>
    <touch name="kontakt_fram_fot_H_spets" site="fram_fot_H_spets"/>
    <touch name="kontakt_fram_fot_H_hal" site="fram_fot_H_hal"/>
    <touch name="kontakt_fram_fot_V_spets" site="fram_fot_V_spets"/>
    <touch name="kontakt_fram_fot_V_hal" site="fram_fot_V_hal"/>
    <framepos name="huvud_pos" objtype="site" objname="huvud_site"/>
    <framepos name="backen_pos" objtype="site" objname="backen_site"/>
  </sensor>
</mujoco>
"""
    # Lös statisk jämvikt (stand keyframe) i MuJoCo 4.1.0!
    m = mujoco.MjModel.from_xml_string(xml_body)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    # Kontrollera neutrala sulhöjder
    fot_sites = ["bak_fot_H_spets", "bak_fot_H_hal", "bak_fot_V_spets", "bak_fot_V_hal",
                 "fram_fot_H_spets", "fram_fot_H_hal", "fram_fot_V_spets", "fram_fot_V_hal"]
    s_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]
    z_sites0 = [float(d.site_xpos[i, 2]) for i in s_ids]
    print(f"V3L NEUTRAL: massa={np.sum(m.body_mass):.1f} kg nu={m.nu} site_z=[{min(z_sites0):.5f}, {max(z_sites0):.5f}] com_x={d.subtree_com[0,0]:.3f}", flush=True)
    # Låt vila 2,0 s (1000 steg @ 500 Hz) med ctrl=0 för att hitta sann jämviktsställning!
    d.ctrl[:] = 0.0
    for _ in range(1000):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    qpos_stand = d.qpos.copy()
    qpos_stand[0] = 0.0
    qpos_stand[1] = 0.0
    ctrl_stand = np.zeros(m.nu, dtype=np.float64)
    # Verifiera CoM i stödpolygon & fötter på marken
    sx = [float(d.site_xpos[i, 0]) for i in s_ids]
    com_x = float(d.subtree_com[0, 0])
    assert min(sx) < com_x < max(sx), f"CoM {com_x:.3f} utanför stödpolygon [{min(sx):.3f}, {max(sx):.3f}]!"
    assert d.qpos[2] > 1.40, f"V3L föll vid vila! z={d.qpos[2]:.3f}"
    print(f"V3L STAND OK: z={qpos_stand[2]:.4f} com_x={com_x:.3f} stod_x=[{min(sx):.3f}, {max(sx):.3f}] pitch={math.degrees(2*math.asin(qpos_stand[5])):.2f}deg", flush=True)

    # Lägg in <keyframe> i XML
    qp_str = " ".join(f"{x:.6f}" for x in qpos_stand)
    ct_str = " ".join(f"{x:.6f}" for x in ctrl_stand)
    xml_final = xml_body.replace("</mujoco>", f'  <keyframe>\n    <key name="stand" qpos="{qp_str}" ctrl="{ct_str}"/>\n  </keyframe>\n</mujoco>\n')

    pkg_dir = REPO / "alt6672_tric_v3l_pkg"
    art_dir = pkg_dir / "arter/Triceratops_horridus"
    art_dir.mkdir(parents=True, exist_ok=True)
    xml_path = art_dir / "Triceratops_horridus_alt3471.xml"
    xml_path.write_text(xml_final, encoding="utf-8")
    xml_sha = hashlib.sha256(xml_final.encode("utf-8")).hexdigest()

    # Bygg 48-leds 4:51-referens (68 % stöd / 32 % låg kompakt sving, aktiv skulderbladsrörelse & armbågsflex!)
    N = 128
    act_namn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    idx_a = {n: i for i, n in enumerate(act_namn)}
    q_ref = np.zeros((N, m.nu), dtype=np.float64)
    duty = 0.68
    cykel_s = 1.56
    v_ref = 1.15

    def asym_swing(phi01: float, duty_f: float) -> float:
        """0 under stöd [0..duty_f], mjuk sin^2-båge under sving [duty_f..1]."""
        if phi01 < duty_f:
            return 0.0
        u = (phi01 - duty_f) / (1.0 - duty_f)
        return math.sin(math.pi * u) ** 2

    def asym_stride(phi01: float, duty_f: float) -> float:
        """+1 vid framisättning (phi=0), linjärt bakåt till -1 vid frånskjut (phi=duty_f), mjuk återföring under sving."""
        if phi01 < duty_f:
            u = phi01 / duty_f
            return 1.0 - 2.0 * u
        u = (phi01 - duty_f) / (1.0 - duty_f)
        return -math.cos(math.pi * u)

    def asym_load(phi01: float, duty_f: float) -> float:
        """1 mitt i stödfasen (belastningstopp), 0 under sving."""
        if phi01 >= duty_f:
            return 0.0
        u = phi01 / duty_f
        return math.sin(math.pi * u)

    # Diagonal fyrfotatakt exakt matchad mot pilot_playground_alt3716.py:
    # base_phase = [-pi, 0, 0, -pi] -> FR=0.0, FL=0.5, RR=0.5, RL=0.0
    phases_leg = {"fram_H": 0.0, "fram_V": 0.5, "bak_H": 0.5, "bak_V": 0.0}
    for k in range(N):
        f0 = k / float(N)
        for side, sgn in (("H", -1.0), ("V", +1.0)):
            # Bakben (68 % stöd / 32 % kompakt låg sving)
            pb = (f0 + phases_leg[f"bak_{side}"]) % 1.0
            st_b = asym_stride(pb, duty)
            sw_b = asym_swing(pb, duty)
            ld_b = asym_load(pb, duty)
            # Tecken verifierade mot gamla Triceratops_horridus_ref_ga.npz (positiv bak_lar_pitch = lår bakåt, pos skank = knäböj)
            q_ref[k, idx_a[f"act_bak_lar_{side}_pitch"]]   = -0.06 - 0.22 * st_b - 0.07 * sw_b
            q_ref[k, idx_a[f"act_bak_skank_{side}_pitch"]] = +0.26 + 0.16 * ld_b + 0.30 * sw_b
            q_ref[k, idx_a[f"act_bak_fot_{side}_pitch"]]   = -0.20 + 0.14 * st_b - 0.18 * sw_b
            q_ref[k, idx_a[f"act_bak_lar_{side}_roll"]]    = sgn * (0.04 * ld_b)

            # Framben + RÖRLIGT SKULDERBLAD (4:51 nyckel 2: skulderblad glider & bröstkorg sjunker under belastning!)
            pf = (f0 + phases_leg[f"fram_{side}"]) % 1.0
            st_f = asym_stride(pf, duty)
            sw_f = asym_swing(pf, duty)
            ld_f = asym_load(pf, duty)
            # Skulderblad: pitch framåt med steget (+-5,5°), roll låter bröstkorgen sjunka 5–8 % mellan skulderbladen under stöd!
            q_ref[k, idx_a[f"act_skulderblad_{side}_pitch"]] = -0.095 * st_f
            q_ref[k, idx_a[f"act_skulderblad_{side}_roll"]]  = sgn * (0.055 * ld_f)
            # Överarm + halvutspärrad armbåge (143,8° -> ~124° i djup belastning!)
            q_ref[k, idx_a[f"act_fram_lar_{side}_pitch"]]   = +0.03 - 0.20 * st_f - 0.08 * sw_f
            q_ref[k, idx_a[f"act_fram_lar_{side}_roll"]]    = sgn * (0.04 * ld_f - 0.02 * sw_f)
            q_ref[k, idx_a[f"act_fram_skank_{side}_pitch"]] = -0.14 - 0.22 * ld_f - 0.20 * sw_f
            q_ref[k, idx_a[f"act_fram_fot_{side}_pitch"]]   = +0.10 + 0.15 * st_f + 0.16 * sw_f

        # 4:51 nyckel 3 & 4: lätt ryggrörelse, dämpat stadigt huvud och svanspendel i motfas mot höft!
        s_lat = math.sin(2.0 * math.pi * f0)
        q_ref[k, idx_a["act_rygg_mitt_yaw"]]   = +0.035 * s_lat
        q_ref[k, idx_a["act_rygg_fram_yaw"]]   = -0.030 * s_lat
        q_ref[k, idx_a["act_hals_bas_yaw"]]    = +0.020 * s_lat
        q_ref[k, idx_a["act_svans_rot_yaw"]]   = -0.090 * s_lat
        q_ref[k, idx_a["act_svans_mitt_yaw"]]  = -0.140 * math.sin(2.0 * math.pi * (f0 - 0.10))
        q_ref[k, idx_a["act_svans_spets_yaw"]] = -0.180 * math.sin(2.0 * math.pi * (f0 - 0.20))

    # Beräkna exakt root_z_rel via MuJoCo-kinematik (så lägsta fotsula ligger på Z=0,000 m genom hela cykeln!)
    m_final = mujoco.MjModel.from_xml_string(xml_final)
    d_k = mujoco.MjData(m_final)
    root_z_rel = np.zeros(N, dtype=np.float32)
    z0_stand = float(qpos_stand[2])
    s_ids_f = [mujoco.mj_name2id(m_final, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]
    for k in range(N):
        d_k.qpos[:] = qpos_stand
        d_k.qpos[7:] = q_ref[k]
        mujoco.mj_forward(m_final, d_k)
        min_z = min(float(d_k.site_xpos[i, 2]) for i in s_ids_f)
        root_z_rel[k] = float((z0_stand - min_z) - z0_stand)

    np.savez(
        art_dir / "Triceratops_horridus_ref_ga.npz",
        q_ref=q_ref.astype(np.float32),
        v_ref=np.float32(v_ref),
        cykel_s=np.float32(cykel_s),
        duty_factor=np.float32(duty),
        root_z_rel=root_z_rel,
        act_namn=np.array(act_namn),
    )

    # Bygg komplett 48-aktuators mappning.json (inkl. skulderblad_H och skulderblad_V i rigg_108_mappning!)
    rigg_map = dict(old_map["rigg_108_mappning"])
    rigg_map["skulderblad_H"] = {"andel": 1.0, "mjcf_leder": ["skulderblad_H_pitch", "skulderblad_H_roll"]}
    rigg_map["skulderblad_V"] = {"andel": 1.0, "mjcf_leder": ["skulderblad_V_pitch", "skulderblad_V_roll"]}
    mappning = dict(old_map)
    mappning.update({
        "art": "Triceratops_horridus",
        "kalla_fysik": str(V3L_SPEC),
        "massa_kg": round(float(np.sum(m_final.body_mass)), 1),
        "sum_segment_massa_kg": round(float(np.sum(m_final.body_mass)), 3),
        "hoft_m": round(float(P["backen"][2]), 4),
        "dt_sim_s": 0.002,
        "v_max_m_s": 4.46,
        "xml": str(xml_path),
        "xml_sha256": xml_sha,
        "fot_sites": fot_sites,
        "fot_kroppar": ["bak_fot_H", "bak_fot_V", "fram_fot_H", "fram_fot_V"],
        "qpos_stand": [round(float(x), 6) for x in qpos_stand],
        "ctrl_stand": [0.0] * m_final.nu,
        "stand_info": {
            "com_x_m": round(com_x, 4),
            "stod_x_min_m": round(min(sx), 4),
            "stod_x_max_m": round(max(sx), 4),
            "stod_x_mitt_m": round(0.5 * (min(sx) + max(sx)), 4),
            "com_i_stodpolygon": True,
            "icke_fot_under_mark": False,
            "kake_stangd_rad": 0.0,
        },
        "antal_mjcf_segment": 24,
        "antal_mjcf_aktuatorer": int(m_final.nu),
        "antal_rigg_leder": len(rigg_map),
        "aktuatorer": aktuatorer,
        "pd_specs": pd_specs,
        "rigg_108_mappning": rigg_map,
    })
    (art_dir / "Triceratops_horridus_mappning.json").write_text(json.dumps(mappning, indent=2, ensure_ascii=False), encoding="utf-8")

    spec_6672 = {
        "Triceratops_horridus": {
            "ar_fyrbent": True,
            "nu": int(m_final.nu),
            "sim_dt": 0.002,
            "v_min": 0.45,
            "v_max": 2.60,
            "v_ref": v_ref,
            "v_rask": 2.30,
            "cmd_v_norm": 2.00,
            "knuff_eval_dv": 0.60,
            "v3l_glb_sha256": spec["model_glb_sha256"],
            "v3l_spec_sha256": hashlib.sha256(V3L_SPEC.read_bytes()).hexdigest(),
        }
    }
    (pkg_dir / "spec_tric_v3l_alt6672.json").write_text(json.dumps(spec_6672, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALT 6672 V3L PAKET BYGGT: {pkg_dir} (nu={m_final.nu}, xml_sha={xml_sha[:12]}...)", flush=True)
    return pkg_dir, spec_6672


def bygg_alt6677_film_paket():
    pkg_dir = REPO / "alt6677_film_huvudarter_pkg"
    ws_dir = pkg_dir / "varmstart"
    ws_dir.mkdir(parents=True, exist_ok=True)

    # Källor för de 4 huvudarter som tränas i Alt 6677 (i exakt prioritetsordning med T. rex allra först!)
    kand = [
        {
            "art": "Tyrannosaurus_rex",
            "src_dir": REPO / "alt6042_trex_last/arter/Tyrannosaurus_rex",
            "ws_pkl": pathlib.Path("/home/hakan/varelser-arb/alt6297_trex_ankylo_toro/resultat/work_alt6297_trex_steg2/tyrannosaurus_rex_alt6297_trex_steg2_cgrind_best_params.pkl"),
            "ws_namn": "trex_alt6297_ws.pkl",
            "film_cykel_s": 1.40,   # ZXLZCCgQexc 01:13-01:36: 1.3-1.5 s tung patrullgång!
            "film_duty": 0.65,      # 65 % stöd / 35 % sving
            "spec": {"ar_fyrbent": False, "nu": 47, "sim_dt": 0.002, "v_min": 0.60, "v_max": 3.20, "v_ref": 1.30, "v_rask": 2.80, "cmd_v_norm": 2.25, "knuff_eval_dv": 0.60},
        },
        {
            "art": "Ankylosaurus_magniventris",
            "src_dir": REPO / "alt6060_16arter_last/arter/Ankylosaurus_magniventris",
            "ws_pkl": pathlib.Path("/home/hakan/varelser-arb/alt6295_gronpush/resultat/work_alt6295_ankylo_skank_endast/ankylosaurus_magniventris_alt6295_ankylo_skank_cgrind_best_params.pkl"),
            "ws_namn": "ankylo_alt6295_ws.pkl",
            "film_cykel_s": None,   # behåll beprövad cykel, sätt filmens 74 % stöd
            "film_duty": 0.74,      # ZXLZCCgQexc 06:31-06:54: ca 75 % stöd / 25 % sving
            "spec": {"ar_fyrbent": True, "nu": 45, "sim_dt": 0.002, "v_min": 0.35, "v_max": 1.60, "v_ref": 0.75, "v_rask": 1.35, "cmd_v_norm": 1.40, "knuff_eval_dv": 0.50},
        },
        {
            "art": "Edmontosaurus",
            "src_dir": REPO / "alt6529_edmo_toro_pkg/arter/Edmontosaurus",
            "ws_pkl": pathlib.Path("/home/hakan/varelser-arb/alt6529_edmo_toro_resultat/work_alt6529_edmo_fas2/edmontosaurus_alt6529_edmo_f2_cgrind_best_params.pkl"),
            "ws_namn": "edmo_alt6529_ws.pkl",
            "film_cykel_s": None,
            "film_duty": 0.66,      # ZXLZCCgQexc kustvandring & rask gång
            "spec": {"ar_fyrbent": True, "nu": 45, "sim_dt": 0.002, "v_min": 0.60, "v_max": 3.00, "v_ref": 1.15, "v_rask": 2.40, "cmd_v_norm": 1.95, "knuff_eval_dv": 0.60},
        },
        {
            "art": "Pachycephalosaurus_wyomingensis",
            "src_dir": REPO / "alt6060_16arter_last/arter/Pachycephalosaurus_wyomingensis",
            "ws_pkl": pathlib.Path("/home/hakan/varelser-arb/alt6504a_tvabenta5_resultat/work_alt6504a_pachycephalosaurus_wyomingensis/pachycephalosaurus_wyomingensis_alt6504a_cgrind_best_params.pkl"),
            "ws_namn": "pachy_alt6504a_ws.pkl",
            "film_cykel_s": None,
            "film_duty": 0.64,
            "spec": {"ar_fyrbent": False, "nu": 47, "sim_dt": 0.002, "v_min": 0.55, "v_max": 2.80, "v_ref": 1.15, "v_rask": 2.40, "cmd_v_norm": 1.95, "knuff_eval_dv": 0.50},
        },
    ]

    spec_out = {}
    for item in kand:
        art = item["art"]
        dst = pkg_dir / "arter" / art
        dst.mkdir(parents=True, exist_ok=True)
        for fn in (f"{art}_alt3471.xml", f"{art}_mappning.json", f"{art}_ref_ga.npz"):
            shutil.copy2(item["src_dir"] / fn, dst / fn)
        shutil.copy2(item["ws_pkl"], ws_dir / item["ws_namn"])

        # Justera cykel_s och duty_factor i ref_ga.npz enligt filmbiblioteket ZXLZCCgQexc!
        rp = dst / f"{art}_ref_ga.npz"
        rd = dict(np.load(rp))
        if item["film_cykel_s"] is not None:
            rd["cykel_s"] = np.float32(item["film_cykel_s"])
        if item["film_duty"] is not None:
            rd["duty_factor"] = np.float32(item["film_duty"])
        rd["v_ref"] = np.float32(item["spec"]["v_ref"])
        np.savez(rp, **rd)

        spec_out[art] = item["spec"]
        print(f"ALT 6677 ART KLAR: {art:32s} nu={item['spec']['nu']} v=[{item['spec']['v_min']},{item['spec']['v_max']}] cykel={float(rd['cykel_s']):.3f}s duty={float(rd['duty_factor']):.2f} ws={item['ws_namn']}", flush=True)

    (pkg_dir / "spec_alt6677_film.json").write_text(json.dumps(spec_out, indent=2, ensure_ascii=False), encoding="utf-8")
    return pkg_dir, spec_out


def torrtesta_alla_miljoer():
    """Hård lokal torrtest (CPU MuJoCo + Alt4759ArtEnv + involutiv spegelkarta) före GitHub push!"""
    import alt4759_art_miljo as am
    import colab_trana_alt4890_trex_p0_omg2 as b2

    tester = [
        ("Alt6672_V3L", REPO / "alt6672_tric_v3l_pkg", "spec_tric_v3l_alt6672.json", "Triceratops_horridus", None),
        ("Alt6677_Trex", REPO / "alt6677_film_huvudarter_pkg", "spec_alt6677_film.json", "Tyrannosaurus_rex", "trex_alt6297_ws.pkl"),
        ("Alt6677_Ankylo", REPO / "alt6677_film_huvudarter_pkg", "spec_alt6677_film.json", "Ankylosaurus_magniventris", "ankylo_alt6295_ws.pkl"),
        ("Alt6677_Edmo", REPO / "alt6677_film_huvudarter_pkg", "spec_alt6677_film.json", "Edmontosaurus", "edmo_alt6529_ws.pkl"),
        ("Alt6677_Pachy", REPO / "alt6677_film_huvudarter_pkg", "spec_alt6677_film.json", "Pachycephalosaurus_wyomingensis", "pachy_alt6504a_ws.pkl"),
    ]
    for lbl, pkg, sp_fn, art, ws_fn in tester:
        sp = json.loads((pkg / sp_fn).read_text(encoding="utf-8"))[art]
        art_dir = pkg / "arter" / art
        doc = json.loads((art_dir / f"{art}_mappning.json").read_text(encoding="utf-8"))
        doc["xml"] = str(art_dir / f"{art}_alt3471.xml")
        cfg = am.make_alt4759_art_config(
            ar_fyrbent=bool(sp["ar_fyrbent"]), v_min=float(sp["v_min"]), v_max=float(sp["v_max"]),
            sim_dt=float(sp["sim_dt"]), ctrl_dt=0.02, cmd_v_norm=float(sp["cmd_v_norm"]),
            mjx_impl="jax", bevara_xml_forcerange=True, solref_kontakt_t=0.006,
            zfix_v2=True, fyrbent_rygg_stod=bool(sp["ar_fyrbent"]),
        )
        env = am.Alt4759ArtEnv(doc, cfg, ref_ga_path=str(art_dir / f"{art}_ref_ga.npz"), anvand_ref_residual=True)
        o_perm, o_sign, a_perm, a_sign = b2.bygg_obs_spegel_karta(env)
        # Involutivitets-assert (spegel(spegel(x)) == x)!
        assert np.array_equal(o_perm[o_perm], np.arange(len(o_perm))), f"{lbl}: o_perm inte involutiv!"
        assert np.array_equal(a_perm[a_perm], np.arange(len(a_perm))), f"{lbl}: a_perm inte involutiv!"
        assert np.allclose(o_sign * o_sign[o_perm], 1.0), f"{lbl}: o_sign inte involutiv!"
        assert np.allclose(a_sign * a_sign[a_perm], 1.0), f"{lbl}: a_sign inte involutiv!"
        # Kontrollera warmstart-dimensioner om ws_fn finns
        if ws_fn is not None:
            ob = pickle.load(open(pkg / "varmstart" / ws_fn, "rb"))
            assert len(ob[0].mean) == env.observation_size, f"{lbl}: ws obs {len(ob[0].mean)} != env {env.observation_size}"
            pol = ob[1]["params"]
            out_d = pol[sorted(pol.keys())[-1]]["bias"].shape[0]
            assert out_d == 2 * env.action_size, f"{lbl}: ws 2*nu {out_d} != {2*env.action_size}"
        print(f"TORRTEST OK {lbl:16s}: obs={env.observation_size} nu={env.action_size} spegel=INVOLUTIV ws={'MATCH' if ws_fn else 'SCRATCH'}", flush=True)


def skapa_notebooks():
    # Notebook 1: Alt 6672 — Nya Triceratops horridus V3L (48 leder med skulderblad & 1:1 sula, L4 Warp)
    src_6672 = """import hashlib, os, subprocess, sys, tarfile, time
from pathlib import Path

t_tot = time.time()
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

REPO_DIR = Path("/content/hcsim-colab")
if REPO_DIR.exists():
    subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "origin", "alt4128-trex"], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "-B", "alt4128-trex", "origin/alt4128-trex"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "--branch", "alt4128-trex",
                    "https://github.com/Smurfen1/hcsim-colab.git", str(REPO_DIR)], check=True)

head_sha = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "--short", "HEAD"], text=True).strip()
print(f"=== ALT 6672 TRICERATOPS V3L (48 LEDER, RÖRLIGA SKULDERBLAD, 1:1 SULA, 4:51 GÅNG+LÖPNING) | HEAD={head_sha} ===", flush=True)

need_pip = False
try:
    import mujoco, brax
    from mujoco_playground._src import mjx_env, wrapper
    if mujoco.__version__ != "4.1.0":
        need_pip = True
except Exception:
    need_pip = True

if need_pip:
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
        "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax==0.14.2",
        "playground==0.2.0", "flax==0.12.12", "optax==0.2.9", "ml-collections==1.1.0",
    ], check=True)

SKRIPT = REPO_DIR / "alt6042_trex_last" / "kod" / "colab_trana_alt5847_art.py"
PKG = REPO_DIR / "alt6672_tric_v3l_pkg"
od1 = Path("/content/work_alt6672_tric_v3l_fas1")
od2 = Path("/content/work_alt6672_tric_v3l_fas2")
logs = []

# Fas 1: Från scratch (42M steg, lr=1.5e-4) för 48-leds V3L-skelettet (v_min=0.45 .. v_max=2.60 m/s, 4:51 68% stöd)!
cmd1 = [
    sys.executable, "-u", str(SKRIPT), "Triceratops_horridus", "41943040", "1024",
    "--lr=1.5e-4", "--ent=0.0015", "--num-evals=10", "--knuff-prob=0.35",
    "--seed=6672", "--impl=warp", "--naconmax=32768", "--njmax=200",
    "--tag=alt6672_v3l_f1", f"--pkg-dir={PKG}", "--spec=spec_tric_v3l_alt6672.json",
    f"--out-dir={od1}", "--steg2-granser", "--snabb-cgrind",
    "--bevara-xml-forcerange", "--solref-kontakt=0.008", "--zfix-v2",
    "--fyrbent-flyg-kostnad=45.0", "--fyrbent-rygg-stod",
    "--fyrbent-rak-w=8.0", "--fot-svans-marg-10",
    "--feet-slip-mult=1.8", "--jnt-lim-mult=2.2", "--kake-marginal=0.012",
    "--alt6058-rak-andel=0.60", "--rak-v-mal=1.15", "--v-eval=1.15",
]
lp1 = Path("/content/alt6672_v3l_f1.log")
logs.append(lp1)
print("\\n================ [ALT 6672 FAS 1: V3L SKULDERBLAD FRÅN SCRATCH 41.9M] ================", flush=True)
with open(lp1, "w", encoding="utf-8") as lf:
    p = subprocess.Popen(cmd1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        lf.write(line)
        if any(k in line for k in ("=== ", "[K1 ", "[AUDIT ", "[alt6672", "TRÄNING KLAR", "KLAR_", "rak20s=", "C-GRIND VINNARE", "Error", "Traceback")):
            print(line, end="", flush=True)
    rc1 = p.wait()

# Fas 2: Finpolering (15.7M steg, lr=2e-6) med aktiv glidfrekvenskostnad & stram fotkontakt!
ws_f1 = od1 / "triceratops_horridus_alt6672_v3l_f1_cgrind_best_params.pkl"
rc2 = -1
if rc1 == 0 and ws_f1.is_file():
    cmd2 = [
        sys.executable, "-u", str(SKRIPT), "Triceratops_horridus", "15728640", "1024",
        "--lr=2.0e-6", "--ent=0.00008", "--num-evals=10", "--knuff-prob=0.35",
        "--seed=6673", "--impl=warp", "--naconmax=32768", "--njmax=200",
        "--tag=alt6672_v3l_f2", f"--pkg-dir={PKG}", "--spec=spec_tric_v3l_alt6672.json",
        f"--out-dir={od2}", f"--warmstart={ws_f1}", "--eval-ws",
        "--steg2-granser", "--snabb-cgrind",
        "--bevara-xml-forcerange", "--solref-kontakt=0.008", "--zfix-v2",
        "--fyrbent-flyg-kostnad=45.0", "--fyrbent-rygg-stod",
        "--fyrbent-rak-w=8.0", "--fot-svans-marg-10", "--glid-frekv-w=2.5", "--glid-kant-w=0.0",
        "--feet-slip-mult=2.4", "--jnt-lim-mult=2.5", "--kake-marginal=0.012",
        "--alt6058-rak-andel=0.65", "--rak-v-mal=1.15", "--v-eval=1.15",
    ]
    lp2 = Path("/content/alt6672_v3l_f2.log")
    logs.append(lp2)
    print("\\n================ [ALT 6672 FAS 2: V3L FINPOLERING 15.7M] ================", flush=True)
    with open(lp2, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd2, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            lf.write(line)
            if any(k in line for k in ("=== ", "[K1 ", "[AUDIT ", "[alt6672", "TRÄNING KLAR", "KLAR_", "rak20s=", "C-GRIND VINNARE", "Error", "Traceback")):
                print(line, end="", flush=True)
        rc2 = p.wait()

tar_path = Path("/content/alt6672_triceratops_v3l_resultat.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    for od in (od1, od2):
        if od.is_dir():
            for fn in sorted(od.rglob("*")):
                if fn.is_file() and fn.suffix in (".pkl", ".json"):
                    tf.add(fn, arcname=f"{od.name}/{fn.relative_to(od)}")
    for lp in logs:
        if lp.is_file():
            tf.add(lp, arcname=lp.name)

sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
mb = tar_path.stat().st_size / 1e6
print(f"\\n=== ALT 6672 KLAR rc1={rc1} rc2={rc2} på {(time.time()-t_tot)/60.0:.1f} min | {tar_path} ({mb:.1f} MB) sha256={sha} ===", flush=True)
try:
    from google.colab import files
    files.download(str(tar_path))
except Exception as e:
    print(f"files.download ej tillgänglig: {e}", flush=True)
"""

    # Notebook 2: Alt 6677 — Filmens 4 övriga huvudarter (T. rex FÖRST, Ankylosaurus, Edmontosaurus, Pachycephalosaurus!)
    src_6677 = """import hashlib, os, subprocess, sys, tarfile, time
from pathlib import Path

t_tot = time.time()
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

REPO_DIR = Path("/content/hcsim-colab")
if REPO_DIR.exists():
    subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "origin", "alt4128-trex"], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "-B", "alt4128-trex", "origin/alt4128-trex"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "--branch", "alt4128-trex",
                    "https://github.com/Smurfen1/hcsim-colab.git", str(REPO_DIR)], check=True)

head_sha = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "--short", "HEAD"], text=True).strip()
print(f"=== ALT 6677 FILMENS 4 ÖVRIGA HUVUDARTER (T. REX FÖRST, ANKYLO, EDMO, PACHY | ZXLZCCgQexc) | HEAD={head_sha} ===", flush=True)

need_pip = False
try:
    import mujoco, brax
    from mujoco_playground._src import mjx_env, wrapper
    if mujoco.__version__ != "4.1.0":
        need_pip = True
except Exception:
    need_pip = True

if need_pip:
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
        "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax==0.14.2",
        "playground==0.2.0", "flax==0.12.12", "optax==0.2.9", "ml-collections==1.1.0",
    ], check=True)

SKRIPT = REPO_DIR / "alt6042_trex_last" / "kod" / "colab_trana_alt5847_art.py"
PKG = REPO_DIR / "alt6677_film_huvudarter_pkg"
WS = PKG / "varmstart"

jobb = [
    ("Tyrannosaurus_rex", "alt6677_trex", "trex_alt6297_ws.pkl", "15728640", "1.5e-5", "0.0002", 6677, [
        "--bevara-xml-forcerange", "--solref-kontakt=0.006", "--zfix-v2",
        "--fot-svans-marg-10", "--glid-frekv-w=2.0", "--feet-slip-mult=2.2", "--jnt-lim-mult=2.5",
        "--kake-marginal=0.012", "--alt6058-rak-andel=0.60", "--rak-v-mal=1.30", "--v-eval=1.30",
    ]),
    ("Ankylosaurus_magniventris", "alt6677_ankylo", "ankylo_alt6295_ws.pkl", "15728640", "1.5e-5", "0.0002", 6678, [
        "--bevara-xml-forcerange", "--solref-kontakt=0.006", "--zfix-v2",
        "--fyrbent-flyg-kostnad=45.0", "--fyrbent-rygg-stod", "--fyrbent-rak-w=8.0",
        "--fot-svans-marg-10", "--glid-frekv-w=2.0", "--feet-slip-mult=2.2", "--jnt-lim-mult=2.5",
        "--kake-marginal=0.012", "--alt6058-rak-andel=0.65", "--rak-v-mal=0.75", "--v-eval=0.75",
    ]),
    ("Edmontosaurus", "alt6677_edmo", "edmo_alt6529_ws.pkl", "15728640", "1.5e-5", "0.0002", 6679, [
        "--bevara-xml-forcerange", "--solref-kontakt=0.006", "--zfix-v2",
        "--fyrbent-flyg-kostnad=45.0", "--fyrbent-rygg-stod", "--fyrbent-rak-w=8.0",
        "--fot-svans-marg-10", "--glid-frekv-w=2.0", "--feet-slip-mult=2.2", "--jnt-lim-mult=2.5",
        "--kake-marginal=0.012", "--alt6058-rak-andel=0.60", "--rak-v-mal=1.15", "--v-eval=1.15",
    ]),
    ("Pachycephalosaurus_wyomingensis", "alt6677_pachy", "pachy_alt6504a_ws.pkl", "15728640", "1.5e-5", "0.0002", 6680, [
        "--bevara-xml-forcerange", "--solref-kontakt=0.006", "--zfix-v2",
        "--fot-svans-marg-10", "--glid-frekv-w=2.0", "--feet-slip-mult=2.2", "--jnt-lim-mult=2.5",
        "--kake-marginal=0.012", "--alt6058-rak-andel=0.60", "--rak-v-mal=1.15", "--v-eval=1.15",
    ]),
]

out_dirs = []
logs = []
rcs = {}
for art, tag, ws_fn, steps, lr, ent, seed, extra in jobb:
    od = Path(f"/content/work_{tag}")
    out_dirs.append(od)
    lp = Path(f"/content/{tag}.log")
    logs.append(lp)
    cmd = [
        sys.executable, "-u", str(SKRIPT), art, steps, "1024",
        f"--lr={lr}", f"--ent={ent}", "--num-evals=10", "--knuff-prob=0.35",
        f"--seed={seed}", "--impl=warp", "--naconmax=32768", "--njmax=180",
        f"--tag={tag}", f"--pkg-dir={PKG}", "--spec=spec_alt6677_film.json",
        f"--out-dir={od}", f"--warmstart={WS / ws_fn}", "--eval-ws",
        "--steg2-granser", "--snabb-cgrind",
    ] + extra
    print(f"\\n================ [ALT 6677: {art} ({steps} steg, ws={ws_fn})] ================", flush=True)
    with open(lp, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            lf.write(line)
            if any(k in line for k in ("=== ", "[K1 ", "[AUDIT ", f"[{tag}", "TRÄNING KLAR", "KLAR_", "rak20s=", "C-GRIND VINNARE", "Error", "Traceback")):
                print(line, end="", flush=True)
        rcs[art] = p.wait()

tar_path = Path("/content/alt6677_film_huvudarter_resultat.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    for od in out_dirs:
        if od.is_dir():
            for fn in sorted(od.rglob("*")):
                if fn.is_file() and fn.suffix in (".pkl", ".json"):
                    tf.add(fn, arcname=f"{od.name}/{fn.relative_to(od)}")
    for lp in logs:
        if lp.is_file():
            tf.add(lp, arcname=lp.name)

sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
mb = tar_path.stat().st_size / 1e6
print(f"\\n=== ALT 6677 KLAR rcs={rcs} på {(time.time()-t_tot)/60.0:.1f} min | {tar_path} ({mb:.1f} MB) sha256={sha} ===", flush=True)
try:
    from google.colab import files
    files.download(str(tar_path))
except Exception as e:
    print(f"files.download ej tillgänglig: {e}", flush=True)
"""

    def skriv_nb(path: pathlib.Path, code: str):
        nb = {
            "nbformat": 4, "nbformat_minor": 0,
            "metadata": {
                "colab": {"provenance": [], "gpuType": "L4"},
                "kernelspec": {"name": "python3", "display_name": "Python 3"},
                "accelerator": "GPU",
            },
            "cells": [{
                "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                "source": [line + "\n" for line in code.splitlines()],
            }],
        }
        path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"NOTEBOOK SKAPAD: {path.name}", flush=True)

    skriv_nb(REPO / "Alt6672_Triceratops_V3L_Skulderblad_L4_Warp.ipynb", src_6672)
    skriv_nb(REPO / "Alt6677_FilmHuvudarter_Trex_Ankylo_Edmo_Pachy_L4_Warp.ipynb", src_6677)


if __name__ == "__main__":
    bygg_alt6672_v3l_paket()
    bygg_alt6677_film_paket()
    torrtesta_alla_miljoer()
    skapa_notebooks()
    print("ALLT_BYGGT_OCH_TORRTESTAT_OK!", flush=True)
