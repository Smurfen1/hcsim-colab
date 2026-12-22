#!/usr/bin/env python3
"""Alt 6256 Våg 2 (Astra 6.3 spec, 2026-12-22): 100 % fuskfri tvåkroppars dynamisk strids-XML-byggare.

Skapar en MuJoCo-scen med TVÅ helt självständiga, dynamiska djurkroppar (freejoint på båda,
nmocap=0, exakta låsta segmentmassor och tröghetstensorer, 0 initial överlappning, 0 dolda krafter):
  - Mark:    contype=1, conaffinity=6 (kolliderar med A och B)
  - Djur A:  contype=2, conaffinity=5 (kolliderar med mark och B; vänder mot +X)
  - Djur B:  contype=4, conaffinity=3 (kolliderar med mark och A; roterad 180° mot -X, prefix "b_")
"""
from __future__ import annotations

import copy
import json
import math
import pathlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def _prefix_elem(elem: ET.Element, prefix: str, body_names: set[str], joint_names: set[str],
                 geom_names: set[str], site_names: set[str], act_names: set[str]) -> None:
    """Prefixar alla namn och namnreferenser rekursivt för djur B så inget krockar med djur A."""
    tag = elem.tag
    if "name" in elem.attrib:
        old = elem.attrib["name"]
        elem.attrib["name"] = prefix + old
    for ref_attr in ("joint", "joint1", "joint2", "body", "body1", "body2", "geom", "geom1", "geom2", "site", "site1", "site2", "actuator", "objname", "tendon"):
        if ref_attr in elem.attrib:
            val = elem.attrib[ref_attr]
            if val in body_names or val in joint_names or val in geom_names or val in site_names or val in act_names:
                elem.attrib[ref_attr] = prefix + val
    for child in list(elem):
        _prefix_elem(child, prefix, body_names, joint_names, geom_names, site_names, act_names)


def _collect_names(root: ET.Element):
    bodies, joints, geoms, sites, acts = set(), set(), set(), set(), set()
    for e in root.iter():
        n = e.attrib.get("name")
        if not n:
            continue
        if e.tag == "body": bodies.add(n)
        elif e.tag in ("joint", "freejoint"): joints.add(n)
        elif e.tag == "geom": geoms.add(n)
        elif e.tag == "site": sites.add(n)
        elif e.tag in ("position", "motor", "general", "velocity"): acts.add(n)
    return bodies, joints, geoms, sites, acts


def _dela_ankylo_svansklubba(body_elem: ET.Element) -> bool:
    """Astra Omg3 §2.3: Dela Ankylosaurus 2,15 m distala geom_svans_spets i smalt skaft + fysisk
    0,25 m klubbsfär exakt vid vapen_svansklubba — med orörd <inertial> (bevarad massa 425,303 kg och tröghetsmoment)."""
    for b in body_elem.iter("body"):
        if b.attrib.get("name") != "svans_spets":
            continue
        site_kl = None
        geom_sp = None
        for ch in list(b):
            if ch.tag == "site" and ch.attrib.get("name") == "vapen_svansklubba":
                site_kl = ch
            elif ch.tag == "geom" and ch.attrib.get("name") == "geom_svans_spets":
                geom_sp = ch
        if site_kl is None or geom_sp is None:
            return False
        assert b.find("inertial") is not None, "svans_spets saknar <inertial> — kan ej garantera bevarad massa!"
        spos = [float(x) for x in site_kl.attrib["pos"].split()]
        srad = float(site_kl.attrib.get("size", "0.25"))
        # Skaft från (0,0,0) fram till klubbans framkant (avstånd |spos| - srad längs samma axel)
        slen = math.sqrt(sum(v * v for v in spos))
        f_skaft = max(0.50, (slen - srad) / max(1e-6, slen))
        sk_end = [v * f_skaft for v in spos]
        ct = geom_sp.attrib.get("contype", "2")
        ca = geom_sp.attrib.get("conaffinity", "5")
        mat = geom_sp.attrib.get("material", "kropp_mat")
        sref = geom_sp.attrib.get("solref", "0.008 1.0")
        idx_g = list(b).index(geom_sp)
        b.remove(geom_sp)
        g_skaft = ET.Element("geom", {
            "name": "geom_svans_skaft",
            "type": "capsule",
            "fromto": f"0 0 0 {sk_end[0]:.5f} {sk_end[1]:.5f} {sk_end[2]:.5f}",
            "size": "0.1550",
            "mass": "0.0",
            "material": mat,
            "contype": ct,
            "conaffinity": ca,
            "solref": sref,
        })
        g_klubba = ET.Element("geom", {
            "name": "geom_svans_klubba",
            "type": "sphere",
            "pos": f"{spos[0]:.5f} {spos[1]:.5f} {spos[2]:.5f}",
            "size": f"{srad:.4f}",
            "mass": "0.0",
            "material": mat,
            "contype": ct,
            "conaffinity": ca,
            "solref": sref,
        })
        b.insert(idx_g, g_skaft)
        b.insert(idx_g + 1, g_klubba)
        return True
    return False


def _lagg_till_fysiska_horn(body_elem: ET.Element, m_single: mujoco.MjModel) -> bool:
    """Astra Omg5 §3.2: Lägg till två riktiga kolliderande hornkapslar (geom_horn_V, geom_horn_H) på
    Torosaurus/ceratopsid-huvudet ut till vapen_horn_V/H — med exakt bevarad huvudmassa och tröghetstensor!"""
    for b in body_elem.iter("body"):
        if b.attrib.get("name") != "huvud":
            continue
        site_v = None
        site_h = None
        geom_huv = None
        har_horn = False
        for ch in list(b):
            if ch.tag == "site" and ch.attrib.get("name") == "vapen_horn_V":
                site_v = ch
            elif ch.tag == "site" and ch.attrib.get("name") == "vapen_horn_H":
                site_h = ch
            elif ch.tag == "geom" and ch.attrib.get("name") == "geom_huvud":
                geom_huv = ch
            elif ch.tag == "geom" and ch.attrib.get("name") in ("geom_horn_V", "geom_horn_H"):
                har_horn = True
        if site_v is None or site_h is None or geom_huv is None or har_horn:
            return False
        bid = mujoco.mj_name2id(m_single, mujoco.mjtObj.mjOBJ_BODY, "huvud")
        assert bid >= 0, "Kunde inte hitta body 'huvud' i m_single!"
        # Lås exakt huvudets ursprungliga massa och tröghetstensor via explicit <inertial> innan masslösa hornkapslar läggs in!
        if b.find("inertial") is None:
            ipos = m_single.body_ipos[bid]
            iquat = m_single.body_iquat[bid]
            imass = float(m_single.body_mass[bid])
            idiag = m_single.body_inertia[bid]
            inert = ET.Element("inertial", {
                "pos": f"{ipos[0]:.8f} {ipos[1]:.8f} {ipos[2]:.8f}",
                "quat": f"{iquat[0]:.8f} {iquat[1]:.8f} {iquat[2]:.8f} {iquat[3]:.8f}",
                "mass": f"{imass:.8f}",
                "diaginertia": f"{idiag[0]:.8f} {idiag[1]:.8f} {idiag[2]:.8f}",
            })
            b.insert(0, inert)
        pv = [float(x) for x in site_v.attrib["pos"].split()]
        ph = [float(x) for x in site_h.attrib["pos"].split()]
        rad_v = float(site_v.attrib.get("size", "0.0700"))
        rad_h = float(site_h.attrib.get("size", "0.0700"))
        # Pannbas vid (0.32, ±0.24, 0.08) -> ut till exakta hornspetsarna vapen_horn_V/H (~1,18 m långa ögonbrynshorn)
        bas_v = [0.32, 0.24 if pv[1] >= 0 else -0.24, 0.08]
        bas_h = [0.32, -0.24 if ph[1] <= 0 else 0.24, 0.08]
        ct = geom_huv.attrib.get("contype", "2")
        ca = geom_huv.attrib.get("conaffinity", "5")
        mat = geom_huv.attrib.get("material", "kropp_mat")
        sref = geom_huv.attrib.get("solref", "0.008 1.0")
        idx_g = list(b).index(geom_huv) + 1
        g_hv = ET.Element("geom", {
            "name": "geom_horn_V",
            "type": "capsule",
            "fromto": f"{bas_v[0]:.5f} {bas_v[1]:.5f} {bas_v[2]:.5f} {pv[0]:.5f} {pv[1]:.5f} {pv[2]:.5f}",
            "size": f"{rad_v:.4f}",
            "mass": "0.0",
            "material": mat,
            "contype": ct,
            "conaffinity": ca,
            "solref": sref,
        })
        g_hh = ET.Element("geom", {
            "name": "geom_horn_H",
            "type": "capsule",
            "fromto": f"{bas_h[0]:.5f} {bas_h[1]:.5f} {bas_h[2]:.5f} {ph[0]:.5f} {ph[1]:.5f} {ph[2]:.5f}",
            "size": f"{rad_h:.4f}",
            "mass": "0.0",
            "material": mat,
            "contype": ct,
            "conaffinity": ca,
            "solref": sref,
        })
        b.insert(idx_g, g_hv)
        b.insert(idx_g + 1, g_hh)
        return True
    return False


def _set_masks_on_body(body_elem: ET.Element, contype: int, conaffinity: int) -> None:
    for e in body_elem.iter("geom"):
        # Behåll endast kolliderande geometrier aktiva (rör inte rena visuella geoms med contype=0 & conaffinity=0)
        ct = int(e.attrib.get("contype", "1"))
        ca = int(e.attrib.get("conaffinity", "1"))
        if ct == 0 and ca == 0:
            continue
        e.attrib["contype"] = str(contype)
        e.attrib["conaffinity"] = str(conaffinity)
        # Mjukare elastisk stöt (solref 0.008 1.0) enbart på övre kropps-/huvudkollisioner (rör EJ fötternas styva markkontakt!)
        gn = e.attrib.get("name", "")
        if "fot" not in gn:
            e.attrib["solref"] = "0.008 1.0"


def bygg_tvakropps_xml(
    xml_a_path: str | pathlib.Path,
    xml_b_path: str | pathlib.Path,
    out_xml_path: str | pathlib.Path,
    min_ytavstand_m: float = 1.80,
) -> dict:
    """Slår samman två låsta art-XML:er till en fuskfri dynamisk tvåkroppars strids-XML."""
    tree_a = ET.parse(xml_a_path)
    root_a = tree_a.getroot()
    tree_b = ET.parse(xml_b_path)
    root_b = tree_b.getroot()

    wb_a = root_a.find("worldbody")
    wb_b = root_b.find("worldbody")
    assert wb_a is not None and wb_b is not None

    # 1. Markgeometri: contype=1, conaffinity=6 (kolliderar med både A=2 och B=4)
    for g in wb_a.findall("geom"):
        g.attrib["contype"] = "1"
        g.attrib["conaffinity"] = "6"

    # Hitta rotkropp för A (första <body> i worldbody)
    body_a = wb_a.find("body")
    body_b_orig = wb_b.find("body")
    assert body_a is not None and body_b_orig is not None
    m_a_tmp = mujoco.MjModel.from_xml_path(str(xml_a_path))
    _set_masks_on_body(body_a, contype=2, conaffinity=5)
    _dela_ankylo_svansklubba(body_a)
    har_nya_horn = _lagg_till_fysiska_horn(body_a, m_a_tmp)

    # Mät A:s främsta och B:s främsta x-utsträckning i neutral pose (inkl. ev. nya fysiska horn!)
    d_a_tmp = mujoco.MjData(m_a_tmp)
    d_a_tmp.qpos[:] = m_a_tmp.key_qpos[0] if m_a_tmp.nkey > 0 else m_a_tmp.qpos0
    mujoco.mj_forward(m_a_tmp, d_a_tmp)
    max_x_a = float(max(d_a_tmp.geom_xpos[i, 0] + m_a_tmp.geom_rbound[i] for i in range(m_a_tmp.ngeom) if m_a_tmp.geom_bodyid[i] > 0))
    if har_nya_horn:
        for s_nm in ("vapen_horn_V", "vapen_horn_H"):
            sid = mujoco.mj_name2id(m_a_tmp, mujoco.mjtObj.mjOBJ_SITE, s_nm)
            if sid >= 0:
                max_x_a = max(max_x_a, float(d_a_tmp.site_xpos[sid, 0] + m_a_tmp.site_size[sid, 0]))

    m_b_tmp = mujoco.MjModel.from_xml_path(str(xml_b_path))
    d_b_tmp = mujoco.MjData(m_b_tmp)
    d_b_tmp.qpos[:] = m_b_tmp.key_qpos[0] if m_b_tmp.nkey > 0 else m_b_tmp.qpos0
    mujoco.mj_forward(m_b_tmp, d_b_tmp)
    max_x_b = float(max(d_b_tmp.geom_xpos[i, 0] + m_b_tmp.geom_rbound[i] for i in range(m_b_tmp.ngeom) if m_b_tmp.geom_bodyid[i] > 0))

    # Efter 180° Z-rotation av B hamnar B:s nos på (start_x_b - max_x_b).
    # Kräver: (start_x_b - max_x_b) - max_x_a >= min_ytavstand_m
    start_x_b = round(max_x_a + max_x_b + min_ytavstand_m, 3)

    # 2. Klona B:s rotkropp, actuatorer, contact/exclude och prefixa med "b_"
    bodies_b, joints_b, geoms_b, sites_b, acts_b = _collect_names(root_b)
    body_b = copy.deepcopy(body_b_orig)
    _prefix_elem(body_b, "b_", bodies_b, joints_b, geoms_b, sites_b, acts_b)
    _set_masks_on_body(body_b, contype=4, conaffinity=3)

    # Placera B på x = start_x_b och rotera 180° kring Z (quat="0 0 0 1")
    pos_b = [float(x) for x in body_b.attrib.get("pos", "0 0 0.5").split()]
    body_b.attrib["pos"] = f"{start_x_b:.4f} {pos_b[1]:.4f} {pos_b[2]:.4f}"
    body_b.attrib["quat"] = "0 0 0 1"
    wb_a.append(body_b)

    # Actuatorer
    act_a = root_a.find("actuator")
    act_b = root_b.find("actuator")
    if act_a is not None and act_b is not None:
        for ch in list(act_b):
            c2 = copy.deepcopy(ch)
            _prefix_elem(c2, "b_", bodies_b, joints_b, geoms_b, sites_b, acts_b)
            act_a.append(c2)

    # Contact-excludes för B:s inre leder (så B har exakt samma självkollisionsregler som A)
    con_a = root_a.find("contact")
    con_b = root_b.find("contact")
    if con_b is not None:
        if con_a is None:
            con_a = ET.SubElement(root_a, "contact")
        for ch in list(con_b):
            c2 = copy.deepcopy(ch)
            _prefix_elem(c2, "b_", bodies_b, joints_b, geoms_b, sites_b, acts_b)
            con_a.append(c2)

    # Ta bort gamla keyframes (nu dubbelt nq/nu) och skapa ren stand-keyframe för båda!
    for kf in list(root_a.findall("keyframe")):
        root_a.remove(kf)

    # Säkerställ tillräcklig size/memory för 2 dynamiska kroppar
    sz = root_a.find("size")
    if sz is None:
        sz = ET.SubElement(root_a, "size")
    sz.attrib["nconmax"] = str(max(int(sz.attrib.get("nconmax", "200")), 512))
    sz.attrib["njmax"] = str(max(int(sz.attrib.get("njmax", "400")), 1200))

    out_xml_path = pathlib.Path(out_xml_path)
    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    tree_a.write(out_xml_path, encoding="utf-8", xml_declaration=False)

    # 3. Obligatorisk fysisk verifiering med MuJoCo C (0 mocap, 0 initial penetration, exakt dubbla massan!)
    m = mujoco.MjModel.from_xml_path(str(out_xml_path))
    d = mujoco.MjData(m)
    qa0 = m_a_tmp.key_qpos[0] if m_a_tmp.nkey > 0 else m_a_tmp.qpos0
    qb0 = (m_b_tmp.key_qpos[0] if m_b_tmp.nkey > 0 else m_b_tmp.qpos0).copy()
    qb0[0] = start_x_b
    # Rotera B:s basorientering 180° kring Z: q_rot(pi, z) = [0, 0, 0, 1] * qb0[3:7]
    q_z180 = np.array([0.0, 0.0, 0.0, 1.0])
    q_b_rot = np.zeros(4)
    mujoco.mju_mulQuat(q_b_rot, q_z180, qb0[3:7])
    qb0[3:7] = q_b_rot

    d.qpos[:m_a_tmp.nq] = qa0
    d.qpos[m_a_tmp.nq:] = qb0
    mujoco.mj_forward(m, d)

    # Räkna kontakter mellan A och B vid t=0 (MÅSTE vara 0!)
    ncon_ab = 0
    for ci in range(d.ncon):
        c = d.contact[ci]
        ct1, ct2 = int(m.geom_contype[c.geom1]), int(m.geom_contype[c.geom2])
        if (ct1 == 2 and ct2 == 4) or (ct1 == 4 and ct2 == 2):
            ncon_ab += 1

    mass_a = float(np.sum(m_a_tmp.body_mass))
    mass_b = float(np.sum(m_b_tmp.body_mass))
    mass_tot = float(np.sum(m.body_mass))
    assert m.nmocap == 0, f"FUSK-SPÄRR: nmocap={m.nmocap} != 0!"
    assert ncon_ab == 0, f"PENETRATIONSSPÄRR: {ncon_ab} A-B-kontakter vid t=0!"
    assert abs(mass_tot - (mass_a + mass_b)) < 1e-2, f"Massafel: {mass_tot} vs {mass_a}+{mass_b}"
    if har_nya_horn:
        h_orig = mujoco.mj_name2id(m_a_tmp, mujoco.mjtObj.mjOBJ_BODY, "huvud")
        h_ny = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "huvud")
        assert abs(float(m.body_mass[h_ny]) - float(m_a_tmp.body_mass[h_orig])) < 1e-4, "Huvudmassa ändrades av horn!"
        assert float(np.max(np.abs(m.body_inertia[h_ny] - m_a_tmp.body_inertia[h_orig]))) < 1e-3, "Huvudtröghet ändrades av horn!"
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "geom_horn_V") >= 0
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "geom_horn_H") >= 0

    return {
        "xml": str(out_xml_path),
        "nmocap": int(m.nmocap),
        "nq": int(m.nq),
        "nv": int(m.nv),
        "nu": int(m.nu),
        "nq_a": int(m_a_tmp.nq),
        "nu_a": int(m_a_tmp.nu),
        "start_x_b": float(start_x_b),
        "ncon_ab_t0": int(ncon_ab),
        "massa_a_kg": round(mass_a, 2),
        "massa_b_kg": round(mass_b, 2),
        "massa_tot_kg": round(mass_tot, 2),
        "qpos_init": d.qpos.tolist(),
    }


if __name__ == "__main__":
    repo = pathlib.Path("/home/hakan/varelser-arb/alt3471-traningslager/alt4128_hcsim_colab")
    out_dir = repo / "alt6256_fysisk_strid_v2" / "xml"
    par = [
        ("Pachycephalosaurus_vs_Pachy",
         repo / "alt6060_16arter_last/arter/Pachycephalosaurus_wyomingensis/Pachycephalosaurus_wyomingensis_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Pachycephalosaurus_wyomingensis/Pachycephalosaurus_wyomingensis_alt3471.xml"),
        ("Dakotaraptor_vs_Dakotaraptor",
         repo / "alt6060_16arter_last/arter/Dakotaraptor_steini/Dakotaraptor_steini_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Dakotaraptor_steini/Dakotaraptor_steini_alt3471.xml"),
        ("Nanotyrannus_lancensis_vs_Nano",
         repo / "alt6060_16arter_last/arter/Nanotyrannus_lancensis/Nanotyrannus_lancensis_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Nanotyrannus_lancensis/Nanotyrannus_lancensis_alt3471.xml"),
        ("Trex_vs_Trex",
         repo / "alt6042_trex_last/arter/Tyrannosaurus_rex/Tyrannosaurus_rex_alt5847_p0.xml",
         repo / "alt6042_trex_last/arter/Tyrannosaurus_rex/Tyrannosaurus_rex_alt5847_p0.xml"),
        ("Ankylosaurus_vs_Trex",
         repo / "alt6060_16arter_last/arter/Ankylosaurus_magniventris/Ankylosaurus_magniventris_alt3471.xml",
         repo / "alt6042_trex_last/arter/Tyrannosaurus_rex/Tyrannosaurus_rex_alt5847_p0.xml"),
        ("Torosaurus_vs_Trex",
         repo / "alt6060_16arter_last/arter/Torosaurus_latus/Torosaurus_latus_alt3471.xml",
         repo / "alt6042_trex_last/arter/Tyrannosaurus_rex/Tyrannosaurus_rex_alt5847_p0.xml"),
        ("Edmontosaurus_vs_Trex",
         repo / "alt6060_16arter_last/arter/Edmontosaurus/Edmontosaurus_alt3471.xml",
         repo / "alt6042_trex_last/arter/Tyrannosaurus_rex/Tyrannosaurus_rex_alt5847_p0.xml", 2.00),
        # Alt 6256 Våg 4-6: övriga 11 låsta arter (samtliga 18/18 arter täckta i fuskfri tvåkroppars fysik!)
        ("Acheroraptor_vs_Acheroraptor",
         repo / "alt6060_16arter_last/arter/Acheroraptor_temertyorum/Acheroraptor_temertyorum_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Acheroraptor_temertyorum/Acheroraptor_temertyorum_alt3471.xml", 1.20),
        ("Nanotyrannus_lethaeus_vs_NanoL",
         repo / "alt6060_16arter_last/arter/Nanotyrannus_lethaeus/Nanotyrannus_lethaeus_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Nanotyrannus_lethaeus/Nanotyrannus_lethaeus_alt3471.xml", 1.80),
        ("Anzu_vs_Anzu",
         repo / "alt6060_16arter_last/arter/Anzu_wyliei/Anzu_wyliei_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Anzu_wyliei/Anzu_wyliei_alt3471.xml", 1.50),
        ("Dromaeosaurus_vs_Dromaeosaurus",
         repo / "alt6060_16arter_last/arter/Dromaeosaurus_albertensis/Dromaeosaurus_albertensis_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Dromaeosaurus_albertensis/Dromaeosaurus_albertensis_alt3471.xml", 1.20),
        ("Saurornitholestes_vs_Saurornith",
         repo / "alt6060_16arter_last/arter/Saurornitholestes_langstoni/Saurornitholestes_langstoni_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Saurornitholestes_langstoni/Saurornitholestes_langstoni_alt3471.xml", 1.20),
        ("Richardoestesia_gilmorei_vs_Rg",
         repo / "alt6060_16arter_last/arter/Richardoestesia_gilmorei/Richardoestesia_gilmorei_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Richardoestesia_gilmorei/Richardoestesia_gilmorei_alt3471.xml", 1.20),
        ("Richardoestesia_isosceles_vs_Ri",
         repo / "alt6060_16arter_last/arter/Richardoestesia_isosceles/Richardoestesia_isosceles_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Richardoestesia_isosceles/Richardoestesia_isosceles_alt3471.xml", 1.20),
        ("Thescelosaurus_vs_Thescelosaurus",
         repo / "alt6060_16arter_last/arter/Thescelosaurus_neglectus/Thescelosaurus_neglectus_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Thescelosaurus_neglectus/Thescelosaurus_neglectus_alt3471.xml", 1.40),
        ("Didelphodon_vs_Didelphodon",
         repo / "alt6060_16arter_last/arter/Didelphodon_vorax/Didelphodon_vorax_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Didelphodon_vorax/Didelphodon_vorax_alt3471.xml", 0.60),
        ("Borealosuchus_vs_Borealosuchus",
         repo / "alt6060_16arter_last/arter/Borealosuchus_sternbergii/Borealosuchus_sternbergii_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Borealosuchus_sternbergii/Borealosuchus_sternbergii_alt3471.xml", 1.40),
        ("Infernodrakon_vs_Infernodrakon",
         repo / "alt6060_16arter_last/arter/Infernodrakon_hastacollis/Infernodrakon_hastacollis_alt3471.xml",
         repo / "alt6060_16arter_last/arter/Infernodrakon_hastacollis/Infernodrakon_hastacollis_alt3471.xml", 1.20),
    ]
    for item in par:
        namn, xa, xb = item[0], item[1], item[2]
        min_d = item[3] if len(item) > 3 else 2.00
        info = bygg_tvakropps_xml(xa, xb, out_dir / f"{namn}_fysisk.xml", min_ytavstand_m=min_d)
        print(f"OK {namn:34s} | nmocap={info['nmocap']} ncon_AB_t0={info['ncon_ab_t0']} start_x_b={info['start_x_b']:.2f}m massa={info['massa_a_kg']}+{info['massa_b_kg']}={info['massa_tot_kg']}kg nu={info['nu']}")
