#!/usr/bin/env python3
"""Alt 6767 (Rorelser): Bygger två drive-fria Google Colab L4-träningspaket och verifierar ALLA lokalt
(MuJoCo 4.1.0 stand-jämvikt, K1 CPU-nollprov, involutiv spegelsymmetri, JAX jit reset+step):
  1. Alt 6767A (Colab Plats 1/2): Nya Triceratops horridus V3O (triceratops_alt6730_v3o.glb,
     höftled 2,145 m, lår 1,117 m, skank 0,878 m — upprätt gång utan nedhukning, start/gång/sväng/stopp,
     50 Hz hals-PD + 45 % fria blickar +-20° + inbyggd 500 Hz flerfas stock- & svängscreening).
  2. Alt 6767B (Colab Plats 2/2): Samtliga 5 Big Five-bebisar (Alt 6763: T. rex 1,30 m, Triceratops 1,20 m,
     Edmontosaurus 1,50 m, Ankylosaurus 1,10 m, Pachycephalosaurus 0,90 m) med exakt Froude- &
     geometrisk fysikskalning (längd s_L, massa s_M, tröghet s_M*s_L^2, v_ref*sqrt(s_L), cykel*sqrt(s_L),
     kp/tau ~ s_M*s_L, kv ~ s_M*s_L^1.5) för snabba, lätta och pigga ungsteg.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import shutil
import struct
import sys
import xml.etree.ElementTree as ET

import jax
import mujoco
import numpy as np

REPO = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
V3O_GLB = pathlib.Path("/home/hakan/Projekt/software30/piharness/work/realism-alt6624/alt6672_skulderblad_fysik/triceratops_alt6730_v3o.glb")
V3L_SPEC = pathlib.Path("/home/hakan/Projekt/software30/piharness/work/realism-alt6624/alt6672_skulderblad_fysik/alt6672_v3l_skelett_spec.json")
OLD_TRIC_DIR = REPO / "alt6504_tric21dec_pkg/arter/Triceratops_horridus"
BABY_GLB_ROOT = pathlib.Path("/home/hakan/sandbox/pi-varelser-alt6719/n10/varelser-ue")
sys.path.insert(0, str(REPO / "alt6042_trex_last/kod"))

import alt4759_art_miljo as am  # noqa: E402
import colab_trana_alt4890_trex_p0_omg2 as b2  # noqa: E402
import pilot_playground_alt3716 as pp  # noqa: E402


def gltf_to_mj(p):
    """glTF (X fram, Y upp, Z höger) -> MuJoCo (X fram, Y vänster, Z upp)."""
    return np.array([float(p[0]), -float(p[2]), float(p[1])], dtype=np.float64)


def las_glb_ben_world_pos(glb_path: pathlib.Path) -> dict[str, np.ndarray]:
    b = glb_path.read_bytes()
    clen = struct.unpack_from("<I", b, 12)[0]
    g = json.loads(b[20 : 20 + clen])
    nodes = g.get("nodes", [])
    jids = g["skins"][0]["joints"]
    parents = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parents[c] = i

    def local_mat(n):
        if "matrix" in n:
            return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
        M = np.eye(4, dtype=np.float64)
        t = n.get("translation", [0.0, 0.0, 0.0])
        r = n.get("rotation", [0.0, 0.0, 0.0, 1.0])
        s = n.get("scale", [1.0, 1.0, 1.0])
        x, y, z, w = r
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)
        M[:3, :3] = R * np.array(s, dtype=np.float64)[None, :]
        M[:3, 3] = t
        return M

    cache = {}

    def wmat(i):
        if i in cache:
            return cache[i]
        M = local_mat(nodes[i])
        if i in parents:
            M = wmat(parents[i]) @ M
        cache[i] = M
        return M

    return {nodes[ji]["name"]: gltf_to_mj(wmat(ji)[:3, 3]) for ji in jids}


def capsule_inertia(mass: float, p1: np.ndarray, p2: np.ndarray, r: float):
    mid = 0.5 * (p1 + p2)
    L = float(np.linalg.norm(p2 - p1))
    I_ax = max(0.05, 0.45 * mass * r * r)
    I_tr = max(0.05, mass * (L * L / 12.0 + 0.35 * r * r))
    if L < 1e-6:
        return mid, (I_tr, I_tr, I_tr, 0.0, 0.0, 0.0)
    u = (p2 - p1) / L
    I_mat = I_tr * np.eye(3) + (I_ax - I_tr) * np.outer(u, u)
    return mid, (
        float(I_mat[0, 0]), float(I_mat[1, 1]), float(I_mat[2, 2]),
        float(I_mat[0, 1]), float(I_mat[0, 2]), float(I_mat[1, 2]),
    )


def fmt_v(v):
    return f"{v[0]:.5f} {v[1]:.5f} {v[2]:.5f}"


def fmt_I(I6):
    return " ".join(f"{x:.6f}" for x in I6)


def bygg_alt6767a_tric_v3o():
    """Bygger Triceratops horridus V3O (högre rakare bakben, 48 ställdon, upprätt gång + 50 Hz hals-PD)."""
    assert V3O_GLB.is_file(), f"Saknar {V3O_GLB}"
    v3o_sha = hashlib.sha256(V3O_GLB.read_bytes()).hexdigest()
    bones = las_glb_ben_world_pos(V3O_GLB)
    spec_l = json.loads(V3L_SPEC.read_text(encoding="utf-8"))
    old_map = json.loads((OLD_TRIC_DIR / "Triceratops_horridus_mappning.json").read_text(encoding="utf-8"))
    soles = spec_l["synliga_sulmatt_alla_4_fotter"]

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
    for base in ("bak_lar", "bak_skank", "bak_fot", "skulderblad", "fram_lar", "fram_skank", "fram_fot"):
        ph, pv = P[f"{base}_H"], P[f"{base}_V"]
        xm = 0.5 * (ph[0] + pv[0])
        ym = 0.5 * (abs(ph[1]) + abs(pv[1]))
        zm = 0.5 * (ph[2] + pv[2])
        P[f"{base}_H"] = np.array([xm, -ym, zm])
        P[f"{base}_V"] = np.array([xm, +ym, zm])

    r_sole = 0.045
    sf_h, sf_v = soles["fram_fot_H"]["synlig_sula_y_lt_45mm"], soles["fram_fot_V"]["synlig_sula_y_lt_45mm"]
    fram_Lx = 0.5 * (sf_h["langd_x_m"] + sf_v["langd_x_m"])
    fram_Wy = 0.5 * (sf_h["bredd_z_m"] + sf_v["bredd_z_m"])
    fram_cx_rel = 0.5 * (sf_h["sulcentrum_rel_fotben_world_m"][0] + sf_v["sulcentrum_rel_fotben_world_m"][0])
    fram_cz = -(P["fram_fot_H"][2] - r_sole)
    fram_hx, fram_hy = max(0.03, 0.5 * fram_Lx - r_sole), max(0.05, 0.5 * fram_Wy - r_sole)

    sb_h, sb_v = soles["bak_fot_H"]["synlig_sula_y_lt_45mm"], soles["bak_fot_V"]["synlig_sula_y_lt_45mm"]
    bak_Lx = 0.5 * (sb_h["langd_x_m"] + sb_v["langd_x_m"])
    bak_Wy = 0.5 * (sb_h["bredd_z_m"] + sb_v["bredd_z_m"])
    bak_cx_rel = 0.5 * (sb_h["sulcentrum_rel_fotben_world_m"][0] + sb_v["sulcentrum_rel_fotben_world_m"][0])
    bak_cy_abs = 0.5 * (abs(sb_h["sulcentrum_rel_fotben_world_m"][2]) + abs(sb_v["sulcentrum_rel_fotben_world_m"][2]))
    bak_cz = -(P["bak_fot_H"][2] - r_sole)
    bak_hx, bak_hy = max(0.04, 0.5 * bak_Lx - r_sole), max(0.08, 0.5 * bak_Wy - r_sole)

    M = {
        "backen": 2020.0,
        "rygg_bak": 1680.0, "rygg_mitt": 960.0, "rygg_fram": 440.0,
        "skulderblad_H": 85.0, "skulderblad_V": 85.0,
        "fram_lar_H": 52.0, "fram_lar_V": 52.0,
        "fram_skank_H": 22.0, "fram_skank_V": 22.0,
        "fram_fot_H": 24.0, "fram_fot_V": 24.0,
        "bak_lar_H": 105.0, "bak_lar_V": 105.0,
        "bak_skank_H": 42.0, "bak_skank_V": 42.0,
        "bak_fot_H": 26.0, "bak_fot_V": 26.0,
        "hals_bas": 340.0, "hals_topp": 190.0, "huvud": 690.0,
        "svans_rot": 340.0, "svans_mitt": 90.0, "svans_spets": 40.0,
    }

    acts_xml, pd_specs, aktuatorer = [], [], []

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

    bak_xml = []
    for side, sgn in (("H", -1.0), ("V", +1.0)):
        r_lar = P[f"bak_lar_{side}"] - P["backen"]
        r_sk = P[f"bak_skank_{side}"] - P[f"bak_lar_{side}"]
        r_fot = P[f"bak_fot_{side}"] - P[f"bak_skank_{side}"]
        cy_s = -sgn * bak_cy_abs
        x0_s, x1_s = bak_cx_rel - bak_hx, bak_cx_rel + bak_hx
        y0_b, y1_b = cy_s - bak_hy, cy_s + bak_hy
        z_site = -(P[f"bak_fot_{side}"][2])
        fot_geoms = (
            f'  <geom name="geom_bak_fot_{side}_sula" type="capsule" fromto="{x0_s:.5f} {cy_s:.5f} {bak_cz:.5f} {x1_s:.5f} {cy_s:.5f} {bak_cz:.5f}" size="{r_sole:.4f}" mass="15.0" material="fot_mat" contype="2" conaffinity="1"/>\n'
            f'  <geom name="geom_bak_fot_{side}_bredd" type="capsule" fromto="{bak_cx_rel:.5f} {y0_b:.5f} {bak_cz:.5f} {bak_cx_rel:.5f} {y1_b:.5f} {bak_cz:.5f}" size="{r_sole:.4f}" mass="11.0" material="fot_mat" contype="2" conaffinity="1"/>'
        )
        fot_sites = (
            f'  <site name="bak_fot_{side}_spets" pos="{x1_s + r_sole:.5f} {cy_s:.5f} {z_site:.5f}" size="0.025"/>\n'
            f'  <site name="bak_fot_{side}_hal" pos="{x0_s - r_sole:.5f} {cy_s:.5f} {z_site:.5f}" size="0.025"/>'
        )
        add_act(f"bak_lar_{side}_pitch", -45, 45, 315000, 21000, 112000)
        add_act(f"bak_lar_{side}_roll",  -12, 12, 215000, 14200, 76000)
        add_act(f"bak_lar_{side}_yaw",   -25, 25, 120000,  8000, 42000)
        add_act(f"bak_skank_{side}_pitch", -55, 55, 295000, 19500, 105000)
        add_act(f"bak_fot_{side}_pitch", -40, 40, 275000, 18200, 96000)
        add_act(f"bak_fot_{side}_roll",   -6,  6, 185000, 12200, 64000)

        fot_b = body_xml(
            f"bak_fot_{side}", r_fot, np.array([bak_cx_rel, cy_s, bak_cz]), 0.08, M[f"bak_fot_{side}"],
            [(f"bak_fot_{side}_pitch", "0 1 0", -40, 40, 0.06), (f"bak_fot_{side}_roll", "1 0 0", -6, 6, 0.06)],
            extra_geoms=fot_geoms, extra_sites=fot_sites,
        )
        sk_b = body_xml(
            f"bak_skank_{side}", r_sk, r_fot, 0.16, M[f"bak_skank_{side}"],
            [(f"bak_skank_{side}_pitch", "0 1 0", -55, 55, 0.10)],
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
        z_site = -(P[f"fram_fot_{side}"][2])
        fot_geoms = (
            f'  <geom name="geom_fram_fot_{side}_sula" type="capsule" fromto="{x0_s:.5f} 0.0 {fram_cz:.5f} {x1_s:.5f} 0.0 {fram_cz:.5f}" size="{r_sole:.4f}" mass="14.0" material="fot_mat" contype="2" conaffinity="1"/>\n'
            f'  <geom name="geom_fram_fot_{side}_bredd" type="capsule" fromto="{fram_cx_rel:.5f} {y0_b:.5f} {fram_cz:.5f} {fram_cx_rel:.5f} {y1_b:.5f} {fram_cz:.5f}" size="{r_sole:.4f}" mass="10.0" material="fot_mat" contype="2" conaffinity="1"/>'
        )
        fot_sites = (
            f'  <site name="fram_fot_{side}_spets" pos="{x1_s + r_sole:.5f} 0.0 {z_site:.5f}" size="0.025"/>\n'
            f'  <site name="fram_fot_{side}_hal" pos="{x0_s - r_sole:.5f} 0.0 {z_site:.5f}" size="0.025"/>'
        )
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

    backen_end = P["rygg_mitt"] - P["backen"]
    b_com, b_I6 = capsule_inertia(M["backen"], np.zeros(3), backen_end, 0.52)

    xml_body = f"""<?xml version="1.0" ?>
<mujoco model="Triceratops_horridus_v3o_alt6767">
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
    m = mujoco.MjModel.from_xml_string(xml_body)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    fot_sites = ["bak_fot_H_spets", "bak_fot_H_hal", "bak_fot_V_spets", "bak_fot_V_hal",
                 "fram_fot_H_spets", "fram_fot_H_hal", "fram_fot_V_spets", "fram_fot_V_hal"]
    s_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]
    d.ctrl[:] = 0.0
    for _ in range(1000):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    qpos_stand = d.qpos.copy()
    qpos_stand[0] = 0.0
    qpos_stand[1] = 0.0
    ctrl_stand = np.zeros(m.nu, dtype=np.float64)
    sx = [float(d.site_xpos[i, 0]) for i in s_ids]
    com_x = float(d.subtree_com[0, 0])
    assert min(sx) < com_x < max(sx), f"V3O CoM {com_x:.3f} utanför [{min(sx):.3f}, {max(sx):.3f}]"
    assert d.qpos[2] > 1.85, f"V3O föll vid vila! z={d.qpos[2]:.3f}"
    print(f"V3O STAND OK: massa={np.sum(m.body_mass):.1f} kg z={qpos_stand[2]:.4f} m (vs V3N 1.65 m) com_x={com_x:.3f} stod=[{min(sx):.3f},{max(sx):.3f}]", flush=True)

    qp_str = " ".join(f"{x:.6f}" for x in qpos_stand)
    ct_str = " ".join(f"{x:.6f}" for x in ctrl_stand)
    xml_final = xml_body.replace("</mujoco>", f'  <keyframe>\n    <key name="stand" qpos="{qp_str}" ctrl="{ct_str}"/>\n  </keyframe>\n</mujoco>\n')

    pkg_dir = REPO / "alt6767a_tric_v3o_pkg"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    art_dir = pkg_dir / "arter/Triceratops_horridus"
    art_dir.mkdir(parents=True, exist_ok=True)
    xml_path = art_dir / "Triceratops_horridus_alt3471.xml"
    xml_path.write_text(xml_final, encoding="utf-8")
    xml_sha = hashlib.sha256(xml_final.encode("utf-8")).hexdigest()

    # UPPRÄTT 48-leds gångreferens för V3O (rakare bakknä i stöd: +0,08 rad i stället för +0,26 rad!)
    N = 128
    act_namn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    idx_a = {n: i for i, n in enumerate(act_namn)}
    q_ref = np.zeros((N, m.nu), dtype=np.float64)
    duty = 0.68
    cykel_s = 1.48
    v_ref = 1.15

    def asym_swing(phi01: float, duty_f: float) -> float:
        if phi01 < duty_f:
            return 0.0
        u = (phi01 - duty_f) / (1.0 - duty_f)
        return math.sin(math.pi * u) ** 2

    def asym_stride(phi01: float, duty_f: float) -> float:
        if phi01 < duty_f:
            return 1.0 - 2.0 * (phi01 / duty_f)
        return -math.cos(math.pi * (phi01 - duty_f) / (1.0 - duty_f))

    def asym_load(phi01: float, duty_f: float) -> float:
        return 0.0 if phi01 >= duty_f else math.sin(math.pi * (phi01 / duty_f))

    phases_leg = {"fram_H": 0.0, "fram_V": 0.5, "bak_H": 0.5, "bak_V": 0.0}
    for k in range(N):
        f0 = k / float(N)
        for side, sgn in (("H", -1.0), ("V", +1.0)):
            pb = (f0 + phases_leg[f"bak_{side}"]) % 1.0
            st_b, sw_b, ld_b = asym_stride(pb, duty), asym_swing(pb, duty), asym_load(pb, duty)
            # Upprätta, pelarlika bakben (hög rak höft utan 26 cm nedhukning!)
            q_ref[k, idx_a[f"act_bak_lar_{side}_pitch"]]   = -0.02 - 0.19 * st_b - 0.06 * sw_b
            q_ref[k, idx_a[f"act_bak_skank_{side}_pitch"]] = +0.08 + 0.08 * ld_b + 0.25 * sw_b
            q_ref[k, idx_a[f"act_bak_fot_{side}_pitch"]]   = -0.07 + 0.12 * st_b - 0.15 * sw_b
            q_ref[k, idx_a[f"act_bak_lar_{side}_roll"]]    = sgn * (0.03 * ld_b)

            pf = (f0 + phases_leg[f"fram_{side}"]) % 1.0
            st_f, sw_f, ld_f = asym_stride(pf, duty), asym_swing(pf, duty), asym_load(pf, duty)
            q_ref[k, idx_a[f"act_skulderblad_{side}_pitch"]] = -0.09 * st_f
            q_ref[k, idx_a[f"act_skulderblad_{side}_roll"]]  = sgn * (0.05 * ld_f)
            q_ref[k, idx_a[f"act_fram_lar_{side}_pitch"]]   = +0.02 - 0.19 * st_f - 0.07 * sw_f
            q_ref[k, idx_a[f"act_fram_lar_{side}_roll"]]    = sgn * (0.04 * ld_f - 0.02 * sw_f)
            q_ref[k, idx_a[f"act_fram_skank_{side}_pitch"]] = -0.10 - 0.18 * ld_f - 0.20 * sw_f
            q_ref[k, idx_a[f"act_fram_fot_{side}_pitch"]]   = +0.08 + 0.13 * st_f + 0.15 * sw_f

        s_lat = math.sin(2.0 * math.pi * f0)
        q_ref[k, idx_a["act_rygg_mitt_yaw"]]   = +0.030 * s_lat
        q_ref[k, idx_a["act_rygg_fram_yaw"]]   = -0.025 * s_lat
        q_ref[k, idx_a["act_hals_bas_yaw"]]    = +0.015 * s_lat
        q_ref[k, idx_a["act_svans_rot_yaw"]]   = -0.085 * s_lat
        q_ref[k, idx_a["act_svans_mitt_yaw"]]  = -0.130 * math.sin(2.0 * math.pi * (f0 - 0.10))
        q_ref[k, idx_a["act_svans_spets_yaw"]] = -0.170 * math.sin(2.0 * math.pi * (f0 - 0.20))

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
        root_z_rel[k] = float(-min_z)

    np.savez(
        art_dir / "Triceratops_horridus_ref_ga.npz",
        q_ref=q_ref.astype(np.float32), v_ref=np.float32(v_ref), cykel_s=np.float32(cykel_s),
        duty_factor=np.float32(duty), root_z_rel=root_z_rel, act_namn=np.array(act_namn),
    )

    rigg_map = dict(old_map["rigg_108_mappning"])
    rigg_map["skulderblad_H"] = {"andel": 1.0, "mjcf_leder": ["skulderblad_H_pitch", "skulderblad_H_roll"]}
    rigg_map["skulderblad_V"] = {"andel": 1.0, "mjcf_leder": ["skulderblad_V_pitch", "skulderblad_V_roll"]}
    mappning = dict(old_map)
    mappning.update({
        "art": "Triceratops_horridus",
        "kalla_fysik": str(V3O_GLB),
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
            "com_x_m": round(com_x, 4), "stod_x_min_m": round(min(sx), 4),
            "stod_x_max_m": round(max(sx), 4), "stod_x_mitt_m": round(0.5 * (min(sx) + max(sx)), 4),
            "com_i_stodpolygon": True, "icke_fot_under_mark": False, "kake_stangd_rad": 0.0,
        },
        "antal_mjcf_segment": 24,
        "antal_mjcf_aktuatorer": int(m_final.nu),
        "antal_rigg_leder": len(rigg_map),
        "aktuatorer": aktuatorer,
        "pd_specs": pd_specs,
        "rigg_108_mappning": rigg_map,
    })
    (art_dir / "Triceratops_horridus_mappning.json").write_text(json.dumps(mappning, indent=2, ensure_ascii=False), encoding="utf-8")

    spec = {
        "Triceratops_horridus": {
            "alt": "Alt 6767A",
            "ar_fyrbent": True,
            "nu": int(m_final.nu),
            "sim_dt": 0.002,
            "v_min": 0.45, "v_max": 2.60, "v_ref": v_ref, "v_rask": 2.25, "cmd_v_norm": 2.00,
            "knuff_eval_dv": 0.60,
            "v3o_glb_sha256": v3o_sha,
        }
    }
    (pkg_dir / "spec_tric_v3o_alt6767a.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")

    # Full lokal verifiering: K1 + involutiv spegel + JAX jit!
    cfg = am.make_alt4759_art_config(
        ar_fyrbent=True, v_min=0.45, v_max=2.60, sim_dt=0.002, ctrl_dt=0.02, cmd_v_norm=2.00,
        mjx_impl="jax", bevara_xml_forcerange=True, solref_kontakt_t=0.006, zfix_v2=True,
        fyrbent_rygg_stod=True, fyrbent_rak_w=14.0, fot_svans_marg_10=True, kake_marginal_rad=0.012,
        alt6712_hals_stab=True, alt6712_blick_prob=0.45,
    )
    env = am.Alt4759ArtEnv(mappning, cfg, ref_ga_path=str(art_dir / "Triceratops_horridus_ref_ga.npz"), anvand_ref_residual=True)
    assert env._alt6712_meta.get("giltig", False), "V3O alt6712_meta ogiltig!"
    o_p, o_s, a_p, a_s = b2.bygg_obs_spegel_karta(env)
    assert np.array_equal(o_p[o_p], np.arange(len(o_p))) and np.array_equal(a_p[a_p], np.arange(len(a_p)))
    assert np.allclose(o_s * o_s[o_p], 1.0) and np.allclose(a_s * a_s[a_p], 1.0)
    st0 = jax.jit(env.reset)(jax.random.PRNGKey(6767))
    st1 = jax.jit(env.step)(st0, jax.numpy.zeros(env.action_size, dtype=jax.numpy.float32))
    assert np.isfinite(float(st1.reward))
    assert pp.k1_cpu_nollprov(env, "Triceratops_V3O_Alt6767A", v_ref), "K1 RÖD för V3O!"
    print(f"ALT 6767A V3O TORRTEST GRÖN: obs={env.observation_size} nu={env.action_size} hoft={P['backen'][2]:.3f}m K1=GRÖN", flush=True)
    return pkg_dir


def skala_xml_froude(xml_in: pathlib.Path, s_L: float, s_M: float, namn_ny: str, sim_dt: float) -> str:
    """Exakt Froude- & geometrisk fysikskalning av en vuxen MuJoCo-XML till bebisstorlek (Regel 19)."""
    tree = ET.parse(str(xml_in))
    root = tree.getroot()
    root.set("model", namn_ny)
    opt = root.find("option")
    if opt is not None:
        opt.set("timestep", f"{sim_dt:.4f}")
    # Skala default margin
    for df in root.findall(".//default/geom"):
        if "margin" in df.attrib:
            df.set("margin", f"{max(0.0003, float(df.get('margin')) * s_L):.5f}")

    def scl_vec(s: str, fac: float) -> str:
        return " ".join(f"{float(x) * fac:.6f}" for x in s.split())

    s_I = s_M * (s_L ** 2)
    s_kp = s_M * s_L * 1.40      # 1,40x Hill-marginal: små djur har högre relativ muskelstyrka (L^2 vs L^3)
    s_kv = s_M * (s_L ** 1.5) * 1.30

    for el in root.iter():
        tag = el.tag
        if tag == "body":
            if "pos" in el.attrib:
                el.set("pos", scl_vec(el.get("pos"), s_L))
        elif tag == "inertial":
            if "pos" in el.attrib:
                el.set("pos", scl_vec(el.get("pos"), s_L))
            if "mass" in el.attrib:
                el.set("mass", f"{max(0.005, float(el.get('mass')) * s_M):.6f}")
            for ia in ("fullinertia", "diaginertia"):
                if ia in el.attrib:
                    vals = [float(x) * s_I for x in el.get(ia).split()]
                    # Bevara strikt positiv definithet för mycket lätta spetssegment
                    for k in range(min(3, len(vals))):
                        vals[k] = max(1e-5, vals[k])
                    el.set(ia, " ".join(f"{v:.7f}" for v in vals))
        elif tag == "geom":
            if el.get("type") == "plane":
                continue
            if "pos" in el.attrib:
                el.set("pos", scl_vec(el.get("pos"), s_L))
            if "fromto" in el.attrib:
                el.set("fromto", scl_vec(el.get("fromto"), s_L))
            if "size" in el.attrib:
                el.set("size", " ".join(f"{max(0.005, float(x) * s_L):.5f}" for x in el.get("size").split()))
            if "mass" in el.attrib:
                el.set("mass", f"{max(0.005, float(el.get('mass')) * s_M):.6f}")
        elif tag == "site":
            if "pos" in el.attrib:
                el.set("pos", scl_vec(el.get("pos"), s_L))
            if "size" in el.attrib:
                el.set("size", " ".join(f"{max(0.004, float(x) * s_L):.5f}" for x in el.get("size").split()))
        elif tag == "joint":
            if "pos" in el.attrib:
                el.set("pos", scl_vec(el.get("pos"), s_L))
            if "armature" in el.attrib:
                el.set("armature", f"{max(1e-4, float(el.get('armature')) * s_I):.6f}")
        elif tag == "position":
            if "kp" in el.attrib:
                el.set("kp", f"{max(0.5, float(el.get('kp')) * s_kp):.4f}")
            if "kv" in el.attrib:
                el.set("kv", f"{max(0.05, float(el.get('kv')) * s_kv):.4f}")
            if "forcerange" in el.attrib:
                lo, hi = [float(x) * s_kp for x in el.get("forcerange").split()]
                lo = min(-0.5, lo); hi = max(0.5, hi)
                el.set("forcerange", f"{lo:.4f} {hi:.4f}")

    # Ta bort gamla keyframes (löses om exakt i MuJoCo 4.1.0!)
    for kf in list(root.findall("keyframe")):
        root.remove(kf)
    return ET.tostring(root, encoding="unicode")


def bygg_alt6767b_fem_bebisar():
    """Bygger komplett Froude-skalat paket för alla 5 Big Five-bebisar (Alt 6763)."""
    pkg_dir = REPO / "alt6767b_big5_bebisar_pkg"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    # Källarter + exakta babylängder från Varelser Alt 6763 (rapport_alt6763_big5_ungar_riggade.md)
    bebisar = [
        {
            "namn": "Tyrannosaurus_rex_bebis",
            "ar_fyrbent": False,
            "src_dir": REPO / "alt6042_trex_last/arter/Tyrannosaurus_rex",
            "xml_in": "Tyrannosaurus_rex_alt5847_p0.xml",
            "map_in": "Tyrannosaurus_rex_mappning.json",
            "ref_in": "Tyrannosaurus_rex_ref_ga_130_alt6303_kandidat.npz",
            "glb": BABY_GLB_ROOT / "Tyrannosaurus/trex_bebis_alt6763.glb",
            "L_vuxen": 12.0, "L_bebis": 1.30, "massa_bebis": 18.0,
            "v_min": 0.22, "v_max": 1.25, "v_rask": 1.05, "cmd_v_norm": 0.90,
            "knuff_eval_dv": 0.25, "sim_dt": 0.001,
        },
        {
            "namn": "Triceratops_horridus_bebis",
            "ar_fyrbent": True,
            "src_dir": REPO / "alt6767a_tric_v3o_pkg/arter/Triceratops_horridus",
            "xml_in": "Triceratops_horridus_alt3471.xml",
            "map_in": "Triceratops_horridus_mappning.json",
            "ref_in": "Triceratops_horridus_ref_ga.npz",
            "glb": BABY_GLB_ROOT / "Triceratops_horridus/triceratops_bebis_alt6763.glb",
            "L_vuxen": 8.50, "L_bebis": 1.20, "massa_bebis": 28.0,
            "v_min": 0.18, "v_max": 1.05, "v_rask": 0.85, "cmd_v_norm": 0.80,
            "knuff_eval_dv": 0.22, "sim_dt": 0.001,
        },
        {
            "namn": "Edmontosaurus_bebis",
            "ar_fyrbent": True,
            "src_dir": REPO / "alt6529_edmo_toro_pkg/arter/Edmontosaurus",
            "xml_in": "Edmontosaurus_alt3471.xml",
            "map_in": "Edmontosaurus_mappning.json",
            "ref_in": "Edmontosaurus_ref_ga.npz",
            "glb": BABY_GLB_ROOT / "Edmontosaurus/edmontosaurus_bebis_alt6763.glb",
            "L_vuxen": 12.0, "L_bebis": 1.50, "massa_bebis": 24.0,
            "v_min": 0.18, "v_max": 1.15, "v_rask": 0.92, "cmd_v_norm": 0.85,
            "knuff_eval_dv": 0.22, "sim_dt": 0.001,
        },
        {
            "namn": "Ankylosaurus_magniventris_bebis",
            "ar_fyrbent": True,
            "src_dir": REPO / "alt6060_16arter_last/arter/Ankylosaurus_magniventris",
            "xml_in": "Ankylosaurus_magniventris_alt3471.xml",
            "map_in": "Ankylosaurus_magniventris_mappning.json",
            "ref_in": "Ankylosaurus_magniventris_ref_ga.npz",
            "glb": BABY_GLB_ROOT / "Ankylosaurus_magniventris/ankylosaurus_bebis_alt6763.glb",
            "L_vuxen": 7.00, "L_bebis": 1.10, "massa_bebis": 32.0,
            "v_min": 0.14, "v_max": 0.72, "v_rask": 0.58, "cmd_v_norm": 0.60,
            "knuff_eval_dv": 0.18, "sim_dt": 0.001,
        },
        {
            "namn": "Pachycephalosaurus_wyomingensis_bebis",
            "ar_fyrbent": False,
            "src_dir": REPO / "alt6060_16arter_last/arter/Pachycephalosaurus_wyomingensis",
            "xml_in": "Pachycephalosaurus_wyomingensis_alt3471.xml",
            "map_in": "Pachycephalosaurus_wyomingensis_mappning.json",
            "ref_in": "Pachycephalosaurus_wyomingensis_ref_ga.npz",
            "glb": BABY_GLB_ROOT / "Pachycephalosaurus_wyomingensis/pachycephalosaurus_bebis_alt6763.glb",
            "L_vuxen": 4.50, "L_bebis": 0.90, "massa_bebis": 5.5,
            "v_min": 0.25, "v_max": 1.50, "v_rask": 1.25, "cmd_v_norm": 1.10,
            "knuff_eval_dv": 0.25, "sim_dt": 0.001,
        },
    ]

    spec_all = {}
    for b in bebisar:
        namn = b["namn"]
        assert b["glb"].is_file(), f"Saknar baby-GLB {b['glb']}"
        glb_sha = hashlib.sha256(b["glb"].read_bytes()).hexdigest()
        s_L = b["L_bebis"] / b["L_vuxen"]
        map_orig = json.loads((b["src_dir"] / b["map_in"]).read_text(encoding="utf-8"))
        m_vuxen = float(map_orig["massa_kg"])
        s_M = b["massa_bebis"] / m_vuxen
        sim_dt = float(b["sim_dt"])

        xml_str = skala_xml_froude(b["src_dir"] / b["xml_in"], s_L, s_M, f"{namn}_alt6767b", sim_dt)
        m = mujoco.MjModel.from_xml_string(xml_str)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        # Lyft/sänk bäckenet så lägsta fotsite står exakt vid Z=0,000 m före vila!
        fot_sites = list(map_orig["fot_sites"])
        s_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]
        min_z0 = min(float(d.site_xpos[i, 2]) for i in s_ids)
        d.qpos[2] -= min_z0
        d.ctrl[:] = 0.0
        mujoco.mj_forward(m, d)
        for _ in range(1000):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        qpos_stand = d.qpos.copy()
        qpos_stand[0] = 0.0
        qpos_stand[1] = 0.0
        ctrl_stand = np.zeros(m.nu, dtype=np.float64)
        hoft_z = float(qpos_stand[2])
        assert hoft_z > 0.12, f"{namn} föll vid vila! z={hoft_z:.4f}"

        qp_str = " ".join(f"{x:.6f}" for x in qpos_stand)
        ct_str = " ".join(f"{x:.6f}" for x in ctrl_stand)
        xml_final = xml_str.replace("</mujoco>", f'  <keyframe>\n    <key name="stand" qpos="{qp_str}" ctrl="{ct_str}"/>\n  </keyframe>\n</mujoco>\n')

        art_dir = pkg_dir / "arter" / namn
        art_dir.mkdir(parents=True, exist_ok=True)
        xml_out = art_dir / f"{namn}_alt3471.xml"
        xml_out.write_text(xml_final, encoding="utf-8")
        xml_sha = hashlib.sha256(xml_final.encode("utf-8")).hexdigest()

        # Froude-skala ref_ga (exakta ledvinklar bevaras, v_ref & cykel_s skalas med sqrt(s_L), root_z_rel med s_L!)
        r_in = np.load(b["src_dir"] / b["ref_in"], allow_pickle=True)
        froude = math.sqrt(s_L)
        v_ref_ny = round(float(r_in["v_ref"]) * froude, 3)
        cykel_ny = round(float(r_in["cykel_s"]) * froude, 3)
        q_ref = np.asarray(r_in["q_ref"], dtype=np.float32)
        m_f = mujoco.MjModel.from_xml_string(xml_final)
        d_k = mujoco.MjData(m_f)
        s_ids_f = [mujoco.mj_name2id(m_f, mujoco.mjtObj.mjOBJ_SITE, s) for s in fot_sites]
        root_z_rel = np.zeros(len(q_ref), dtype=np.float32)
        for k in range(len(q_ref)):
            d_k.qpos[:] = qpos_stand
            d_k.qpos[7:] = q_ref[k]
            mujoco.mj_forward(m_f, d_k)
            root_z_rel[k] = float(-min(float(d_k.site_xpos[i, 2]) for i in s_ids_f))
        save_kw = {k: r_in[k] for k in r_in.files}
        save_kw["v_ref"] = np.float32(v_ref_ny)
        save_kw["cykel_s"] = np.float32(cykel_ny)
        save_kw["root_z_rel"] = root_z_rel
        np.savez(art_dir / f"{namn}_ref_ga.npz", **save_kw)

        map_ny = dict(map_orig)
        map_ny.update({
            "art": namn,
            "massa_kg": round(float(np.sum(m_f.body_mass)), 2),
            "sum_segment_massa_kg": round(float(np.sum(m_f.body_mass)), 3),
            "hoft_m": round(hoft_z, 4),
            "dt_sim_s": sim_dt,
            "v_max_m_s": round(b["v_max"] * 1.4, 2),
            "xml": str(xml_out),
            "xml_sha256": xml_sha,
            "qpos_stand": [round(float(x), 6) for x in qpos_stand],
            "ctrl_stand": [0.0] * m_f.nu,
            "bebis_skala_L": round(s_L, 5),
            "bebis_glb_sha256": glb_sha,
        })
        (art_dir / f"{namn}_mappning.json").write_text(json.dumps(map_ny, indent=2, ensure_ascii=False), encoding="utf-8")

        spec_all[namn] = {
            "alt": "Alt 6767B",
            "ar_fyrbent": b["ar_fyrbent"],
            "nu": int(m_f.nu),
            "sim_dt": sim_dt,
            "v_min": b["v_min"], "v_max": b["v_max"], "v_ref": v_ref_ny,
            "v_rask": b["v_rask"], "cmd_v_norm": b["cmd_v_norm"],
            "knuff_eval_dv": b["knuff_eval_dv"],
            "L_bebis_m": b["L_bebis"], "massa_kg": round(float(np.sum(m_f.body_mass)), 2),
            "cykel_s": cykel_ny,
            "glb_sha256": glb_sha,
        }

        # Lokal verifiering: spegelsymmetri + JAX jit + K1 CPU-nollprov!
        cfg = am.make_alt4759_art_config(
            ar_fyrbent=b["ar_fyrbent"], v_min=b["v_min"], v_max=b["v_max"],
            sim_dt=sim_dt, ctrl_dt=0.02, cmd_v_norm=b["cmd_v_norm"],
            mjx_impl="jax", bevara_xml_forcerange=True, solref_kontakt_t=0.006, zfix_v2=True,
            fyrbent_rygg_stod=b["ar_fyrbent"],
            p01_alla_arter=not b["ar_fyrbent"],
            tvabent_glid_ledbroms=not b["ar_fyrbent"],
            kake_marginal_rad=0.012,
        )
        env = am.Alt4759ArtEnv(map_ny, cfg, ref_ga_path=str(art_dir / f"{namn}_ref_ga.npz"), anvand_ref_residual=True)
        o_p, o_s, a_p, a_s = b2.bygg_obs_spegel_karta(env)
        assert np.array_equal(o_p[o_p], np.arange(len(o_p))) and np.array_equal(a_p[a_p], np.arange(len(a_p))), f"{namn} spegel ej involutiv!"
        assert np.allclose(o_s * o_s[o_p], 1.0) and np.allclose(a_s * a_s[a_p], 1.0), f"{namn} tecken ej involutiv!"
        st0 = jax.jit(env.reset)(jax.random.PRNGKey(6767))
        st1 = jax.jit(env.step)(st0, jax.numpy.zeros(env.action_size, dtype=jax.numpy.float32))
        assert np.isfinite(float(st1.reward)), f"{namn} NaN reward!"
        assert pp.k1_cpu_nollprov(env, namn, v_ref_ny), f"K1 RÖD för {namn}!"
        print(f"BEBIS OK {namn:38s}: L={b['L_bebis']:.2f}m m={np.sum(m_f.body_mass):5.1f}kg hoft={hoft_z:.3f}m v_ref={v_ref_ny:.2f}m/s T={cykel_ny:.2f}s obs={env.observation_size} nu={env.action_size} K1=GRÖN", flush=True)

    (pkg_dir / "spec_big5_bebisar_alt6767b.json").write_text(json.dumps(spec_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALT 6767B ALLA 5 BEBISAR GRÖNA: {pkg_dir}", flush=True)
    return pkg_dir


def skapa_notebooks():
    # Notebook 1: Alt 6767A — Triceratops horridus V3O (från grunden, upprätt gång + start/gång/sväng/stopp + 50 Hz hals-PD + 45 % blickar)
    nb1_src = r'''import hashlib, json, math, os, pickle, subprocess, sys, tarfile, time
from pathlib import Path
import numpy as np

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
print(f"=== ALT 6767A TRICERATOPS V3O (HÖGA BAKBEN · UPPRÄTT GÅNG · START/GÅNG/SVÄNG/STOPP · 50 HZ HALS-PD) | HEAD={head_sha} ===", flush=True)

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
PKG = REPO_DIR / "alt6767a_tric_v3o_pkg"
od1 = Path("/content/work_alt6767a_tric_v3o_fas1")
od2 = Path("/content/work_alt6767a_tric_v3o_fas2")
logs = []

# Fas 1: Från grunden på nya V3O-skelettet (36.70M steg) — ingen ärvd nedhukning från gamla V3M!
cmd1 = [
    sys.executable, "-u", str(SKRIPT), "Triceratops_horridus", "36700160", "1024",
    "--lr=1.5e-4", "--ent=0.0012", "--num-evals=10", "--knuff-prob=0.35",
    "--seed=6767", "--impl=warp", "--naconmax=32768", "--njmax=200",
    "--tag=alt6767a_v3o_f1", f"--pkg-dir={PKG}", "--spec=spec_tric_v3o_alt6767a.json",
    f"--out-dir={od1}",
    "--bevara-xml-forcerange", "--solref-kontakt=0.006", "--zfix-v2",
    "--fyrbent-flyg-kostnad=45.0", "--fyrbent-rygg-stod",
    "--fyrbent-rak-w=14.0", "--fot-svans-marg-10",
    "--feet-slip-mult=1.5", "--jnt-lim-mult=1.8", "--kake-marginal=0.012",
    "--alt6058-rak-andel=0.60", "--rak-v-mal=1.15", "--v-eval=1.15",
    "--alt6712-hals-stab", "--alt6712-blick-prob=0.45",
]
lp1 = Path("/content/alt6767a_v3o_f1.log")
logs.append(lp1)
print("\n================ [ALT 6767A FAS 1: 36.70M TRICERATOPS V3O UPPRÄTT GÅNG + SVÄNG + 50 HZ HALS-PD] ================", flush=True)
with open(lp1, "w", encoding="utf-8") as lf:
    p = subprocess.Popen(cmd1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        lf.write(line)
        if any(k in line for k in ("=== ", "[K1 ", "[AUDIT ", "[alt6767", "TRÄNING KLAR", "KLAR_", "rak20s=", "C-GRIND VINNARE", "Error", "Traceback")):
            print(line, end="", flush=True)
    rc1 = p.wait()

ws_f1 = od1 / "triceratops_horridus_alt6767a_v3o_f1_cgrind_best_params.pkl"
if not ws_f1.is_file():
    ws_f1 = od1 / "triceratops_horridus_alt6767a_v3o_f1_best_params.pkl"
rc2 = -1
if rc1 == 0 and ws_f1.is_file():
    cmd2 = [
        sys.executable, "-u", str(SKRIPT), "Triceratops_horridus", "15728640", "1024",
        "--lr=2.5e-5", "--ent=0.00015", "--num-evals=8", "--knuff-prob=0.35",
        "--seed=6768", "--impl=warp", "--naconmax=32768", "--njmax=200",
        "--tag=alt6767a_v3o_f2", f"--pkg-dir={PKG}", "--spec=spec_tric_v3o_alt6767a.json",
        f"--out-dir={od2}", f"--warmstart={ws_f1}", "--eval-ws",
        "--steg2-granser",
        "--bevara-xml-forcerange", "--solref-kontakt=0.006", "--zfix-v2",
        "--fyrbent-flyg-kostnad=45.0", "--fyrbent-rygg-stod",
        "--fyrbent-rak-w=14.0", "--fot-svans-marg-10", "--glid-frekv-w=2.0", "--glid-kant-w=0.0",
        "--feet-slip-mult=2.0", "--jnt-lim-mult=2.4", "--kake-marginal=0.012",
        "--alt6058-rak-andel=0.60", "--rak-v-mal=1.15", "--v-eval=1.15",
        "--alt6712-hals-stab", "--alt6712-blick-prob=0.45",
    ]
    lp2 = Path("/content/alt6767a_v3o_f2.log")
    logs.append(lp2)
    print("\n================ [ALT 6767A FAS 2: 15.73M FINPOLERING START/GÅNG/SVÄNG/STOPP] ================", flush=True)
    with open(lp2, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd2, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            lf.write(line)
            if any(k in line for k in ("=== ", "[K1 ", "[AUDIT ", "[alt6767", "TRÄNING KLAR", "KLAR_", "rak20s=", "C-GRIND VINNARE", "Error", "Traceback")):
                print(line, end="", flush=True)
        rc2 = p.wait()

tar_p = Path("/content/alt6767a_tric_v3o_resultat.tar.gz")
with tarfile.open(tar_p, "w:gz") as tf:
    for d in (od1, od2):
        if d.is_dir():
            tf.add(d, arcname=d.name)
    for lf in logs:
        if lf.is_file():
            tf.add(lf, arcname=lf.name)
sha = hashlib.sha256(tar_p.read_bytes()).hexdigest()
print(f"\nALT 6767A KLAR ({(time.time()-t_tot)/60:.1f} min) | rc1={rc1} rc2={rc2} | {tar_p.name} ({tar_p.stat().st_size/1e6:.2f} MB) sha256={sha}", flush=True)
try:
    from google.colab import files
    files.download(str(tar_p))
except Exception as e:
    print(f"files.download ej tillgänglig: {e}", flush=True)
'''

    # Notebook 2: Alt 6767B — Samtliga 5 Big Five-bebisar (Froude-skalade, 18.35M steg vardera på L4 Warp!)
    nb2_src = r'''import hashlib, json, os, subprocess, sys, tarfile, time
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
print(f"=== ALT 6767B BIG FIVE BEBISAR (5 ARTER · FROUDE-SKALAD FYSIK · L4 WARP) | HEAD={head_sha} ===", flush=True)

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
PKG = REPO_DIR / "alt6767b_big5_bebisar_pkg"
SPEC = json.loads((PKG / "spec_big5_bebisar_alt6767b.json").read_text(encoding="utf-8"))

ORDNING = [
    "Tyrannosaurus_rex_bebis",
    "Triceratops_horridus_bebis",
    "Edmontosaurus_bebis",
    "Ankylosaurus_magniventris_bebis",
    "Pachycephalosaurus_wyomingensis_bebis",
]

out_dirs, logs, status = [], [], {}
for idx, art in enumerate(ORDNING, 1):
    sp = SPEC[art]
    ar_fyr = bool(sp["ar_fyrbent"])
    od = Path(f"/content/work_alt6767b_{art.lower()}")
    lp = Path(f"/content/alt6767b_{art.lower()}.log")
    out_dirs.append(od)
    logs.append(lp)
    cmd = [
        sys.executable, "-u", str(SKRIPT), art, "18350080", "1024",
        "--lr=1.5e-4", "--ent=0.0012", "--num-evals=8", "--knuff-prob=0.30",
        f"--seed={6770 + idx}", "--impl=warp", "--naconmax=32768", "--njmax=200",
        f"--tag=alt6767b_{art.lower()}", f"--pkg-dir={PKG}", "--spec=spec_big5_bebisar_alt6767b.json",
        f"--out-dir={od}",
        "--bevara-xml-forcerange", "--solref-kontakt=0.006", "--zfix-v2",
        "--feet-slip-mult=1.5", "--jnt-lim-mult=1.8", "--kake-marginal=0.012",
        "--alt6058-rak-andel=0.60", f"--rak-v-mal={sp['v_ref']}", f"--v-eval={sp['v_ref']}",
    ]
    if ar_fyr:
        cmd += ["--fyrbent-flyg-kostnad=40.0", "--fyrbent-rygg-stod", "--fyrbent-rak-w=12.0"]
    else:
        cmd += ["--p01-alla-arter", "--tvabent-glid-ledbroms", "--yaw-lar-kp=0.20", "--yaw-lar-kd=0.03", "--yaw-lar-cos=0.030"]
        if "Pachy" in art:
            cmd += ["--arm-skarp"]

    t0 = time.time()
    print(f"\n================ [{idx}/5 ALT 6767B BEBIS: {art} (L={sp['L_bebis_m']}m, m={sp['massa_kg']}kg, v={sp['v_ref']}m/s, T={sp['cykel_s']}s)] ================", flush=True)
    with open(lp, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            lf.write(line)
            if any(k in line for k in ("=== ", "[K1 ", "[AUDIT ", "[alt6767", "TRÄNING KLAR", "KLAR_", "rak20s=", "C-GRIND VINNARE", "Error", "Traceback")):
                print(line, end="", flush=True)
        rc = p.wait()
    status[art] = {"rc": rc, "min": round((time.time() - t0) / 60.0, 1)}
    print(f"--- KLAR {art}: rc={rc} ({status[art]['min']} min) ---", flush=True)

summary_p = Path("/content/alt6767b_bebisar_status.json")
summary_p.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
tar_p = Path("/content/alt6767b_big5_bebisar_resultat.tar.gz")
with tarfile.open(tar_p, "w:gz") as tf:
    tf.add(summary_p, arcname=summary_p.name)
    for d in out_dirs:
        if d.is_dir():
            tf.add(d, arcname=d.name)
    for lf in logs:
        if lf.is_file():
            tf.add(lf, arcname=lf.name)
sha = hashlib.sha256(tar_p.read_bytes()).hexdigest()
print(f"\nALT 6767B ALLA 5 BEBISAR KLARA ({(time.time()-t_tot)/60:.1f} min) | {status} | {tar_p.name} ({tar_p.stat().st_size/1e6:.2f} MB) sha256={sha}", flush=True)
try:
    from google.colab import files
    files.download(str(tar_p))
except Exception as e:
    print(f"files.download ej tillgänglig: {e}", flush=True)
'''

    def skriv_ipynb(path: pathlib.Path, title: str, code: str):
        nb = {
            "nbformat": 4, "nbformat_minor": 0,
            "metadata": {
                "colab": {"provenance": [], "gpuType": "L4"},
                "kernelspec": {"name": "python3", "display_name": "Python 3"},
                "accelerator": "GPU",
            },
            "cells": [
                {"cell_type": "markdown", "metadata": {}, "source": [f"# {title}\n"]},
                {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                 "source": [ln + "\n" for ln in code.strip().splitlines()]},
            ],
        }
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"NOTEBOOK SKRIVEN: {path}", flush=True)

    skriv_ipynb(REPO / "Alt6767A_Triceratops_V3O_Uppratt_L4_Warp.ipynb",
                "Alt 6767A — Triceratops horridus V3O (höga bakben, upprätt start/gång/sväng/stopp, 50 Hz hals-PD, L4 Warp)", nb1_src)
    skriv_ipynb(REPO / "Alt6767B_Big5_Bebisar_L4_Warp.ipynb",
                "Alt 6767B — Samtliga 5 Big Five-bebisar (T. rex, Triceratops, Edmontosaurus, Ankylosaurus, Pachycephalosaurus, Froude-skalad fysik, L4 Warp)", nb2_src)


if __name__ == "__main__":
    bygg_alt6767a_tric_v3o()
    bygg_alt6767b_fem_bebisar()
    skapa_notebooks()
    print("ALT6767_ALLA_PAKET_OCH_NOTEBOOKS_GRONA", flush=True)
