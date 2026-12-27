#!/usr/bin/env python3
"""Alt 6838 + Alt 6842 (Rorelser): Samlad fast skyddsstandard (7 skyddsspärrar) för ALL
Google Colab-träning och export (tvåbenta, fyrbenta, bebisar, halvvuxna och vuxna).

De sju spärrarna enligt Håkans beslut 2026-12-27 (Alt 6838 + Alt 6842):
  1. Tramp-spärr mot korta steg på stället (< 0,35 m för vuxna, höftskalad för ungdjur)
     — speglar exakt GRAFIK:s `validera_inga_tramp_pa_stallet_alt6838` i hektar-pt/src/sekvens.rs.
  2. Fotglidnings-spärr i viktbärande markkontakt (p90-fart & max glid per stödfas).
  3. Ryck- och gummibens-spärr i svinget (max fothastighet mellan 2 rutor & max ledvinkelövertramp).
  4. Svävande fotsula vid jordlast + hinderklippning (stock/markgenomslag).
  5. Vertikal huvudnickningsdämpning (pitch-spann) + spärr mot plötslig höftsänkning per bildruta.
  6. 5-sekunders automatisk modellkoll FÖRE Colab-start (benkoppling, 0 oviktade hörn, fotsulehöjd).
  7. Vikt-anpassad ledstyvhet, dämpning och solref för bebisar och lätta djur (t.ex. 5 kg Pachy-bebis).
"""
from __future__ import annotations

import json
import math
import pathlib
import struct
from typing import Any

import mujoco
import numpy as np


# ============================================================================
# 1. TRAMP-SPÄRR MOT KORTA STEG PÅ STÄLLET (Alt 6838)
# ============================================================================
def berakna_min_steglangd_m(hoft_m: float) -> float:
    """Exakt 0,35 m för vuxna stora dinosaurier (hoft >= 1,60 m), proportionellt skalad för ungdjur/bebisar."""
    if hoft_m >= 1.60:
        return 0.35
    return round(max(0.06, min(0.35, 0.22 * float(hoft_m))), 4)


def validera_inga_tramp_pa_stallet_alt6838(
    kontakter: list[dict[str, Any]],
    min_stegl_m: float = 0.35,
    max_tillatna_tramp: int = 0,
    plan_axlar: tuple[int, int] = (0, 2),
) -> dict[str, Any]:
    """Speglar exakt `validera_inga_tramp_pa_stallet_alt6838` i hektar-pt/src/sekvens.rs (commit 684e8fb1b).

    Varje kontaktpost ska ha:
      - fot_id (eller 'foot')
      - sim_tid_s (eller 't_s' / 'time_s')
      - ruta_idx (eller 'frame')
      - kontakt_pos_varld (eller 'pos_world' / 'pos') som [x, y, z] eller [x, y]
    Standard `plan_axlar=(0, 2)` matchar Hektar (X, Z horisontellt, Y upp).
    För MuJoCo-koordinater (X, Y horisontellt, Z upp), skicka `plan_axlar=(0, 1)`.
    """
    if not math.isfinite(min_stegl_m) or min_stegl_m <= 0.0:
        return {"godkand": False, "fel": f"STOPP Alt 6838: ogiltig min_stegl_m={min_stegl_m}"}

    per_fot: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for k in kontakter:
        individ = int(k.get("individ_id", 0))
        fot_id = str(k.get("fot_id", k.get("foot", "okand")))
        per_fot.setdefault((individ, fot_id), []).append(k)

    antal_steg_totalt = 0
    antal_tramp = 0
    kortaste_steg_m = float("inf")
    varsta_beskrivning = None
    tramp_poster = []

    ax0, ax1 = plan_axlar
    for (_, fot_id), lista in per_fot.items():
        lista.sort(key=lambda r: float(r.get("sim_tid_s", r.get("t_s", r.get("time_s", 0.0)))))
        for i in range(len(lista) - 1):
            a, b = lista[i], lista[i + 1]
            pa = a.get("kontakt_pos_varld", a.get("pos_world", a.get("pos")))
            pb = b.get("kontakt_pos_varld", b.get("pos_world", b.get("pos")))
            d_plan = math.hypot(float(pb[ax0]) - float(pa[ax0]), float(pb[ax1]) - float(pa[ax1]))
            ta = float(a.get("sim_tid_s", a.get("t_s", a.get("time_s", 0.0))))
            tb = float(b.get("sim_tid_s", b.get("t_s", b.get("time_s", 0.0))))
            ra = int(a.get("ruta_idx", a.get("frame", i)))
            rb = int(b.get("ruta_idx", b.get("frame", i + 1)))
            dt_s = tb - ta
            antal_steg_totalt += 1
            if d_plan < kortaste_steg_m:
                kortaste_steg_m = d_plan
                varsta_beskrivning = f"{fot_id} ruta {ra}->{rb} ({d_plan:.3f} m på {dt_s:.2f} s)"
            if d_plan < min_stegl_m:
                antal_tramp += 1
                tramp_poster.append({
                    "fot_id": fot_id,
                    "ruta_a": ra,
                    "ruta_b": rb,
                    "steg_m": round(d_plan, 4),
                    "dt_s": round(dt_s, 3),
                })

    if not math.isfinite(kortaste_steg_m):
        kortaste_steg_m = 0.0

    godkand = antal_tramp <= max_tillatna_tramp
    res = {
        "sparr": "1_tramp_pa_stallet_alt6838",
        "godkand": godkand,
        "antal_steg_totalt": antal_steg_totalt,
        "antal_tramp": antal_tramp,
        "min_stegl_m": round(min_stegl_m, 4),
        "max_tillatna_tramp": int(max_tillatna_tramp),
        "kortaste_steg_m": round(kortaste_steg_m, 4),
        "varsta_beskrivning": varsta_beskrivning,
        "tramp_exempel": tramp_poster[:10],
    }
    if not godkand:
        res["fel"] = (
            f"STOPP Alt 6838: tramp på stället upptäckt ({antal_tramp}/{antal_steg_totalt} steg "
            f"< {min_stegl_m:.2f} m, max tillåtet {max_tillatna_tramp}, värsta: {varsta_beskrivning})"
        )
    return res


def extrahera_fotkontakter_fran_bana(
    fot_pos_xyz: np.ndarray,
    fot_namn: list[str],
    dt_s: float,
    kontakt_z_m: float,
    min_luft_s: float = 0.08,
) -> list[dict[str, Any]]:
    """Extraherar isättningshändelser (ny kontakt efter luftfas) ur en fotpositionstabell [T, n_fot, 3] (MuJoCo Z-upp)."""
    T, n_fot, _ = fot_pos_xyz.shape
    kontakter: list[dict[str, Any]] = []
    min_luft_steg = max(1, int(round(min_luft_s / max(1e-6, dt_s))))
    for fi in range(n_fot):
        i_kontakt = False
        luft_raknare = min_luft_steg
        for t in range(T):
            k_nu = bool(fot_pos_xyz[t, fi, 2] <= kontakt_z_m)
            if k_nu:
                if (not i_kontakt) and luft_raknare >= min_luft_steg:
                    p = fot_pos_xyz[t, fi]
                    kontakter.append({
                        "individ_id": 0,
                        "fot_id": fot_namn[fi],
                        "sim_tid_s": round(t * dt_s, 4),
                        "ruta_idx": t,
                        "kontakt_pos_varld": [float(p[0]), float(p[1]), float(p[2])],
                    })
                i_kontakt = True
                luft_raknare = 0
            else:
                i_kontakt = False
                luft_raknare += 1
    return kontakter


# ============================================================================
# 2. FOTGLIDNINGS-SPÄRR I MARKKONTAKT (Alt 6842 #2)
# ============================================================================
def validera_fotglid_stod(
    fot_pos_xyz: np.ndarray,
    dt_s: float,
    hoft_m: float,
    kontakt_z_m: float | None = None,
    max_glid_p90_m_s: float | None = None,
    max_stod_glid_m: float | None = None,
) -> dict[str, Any]:
    """Kontrollerar både p90-glidhastighet och sammanlagt horisontellt glid per stödfas."""
    kz = float(kontakt_z_m) if kontakt_z_m is not None else max(0.0035, 0.0035 * hoft_m)
    sk_f = math.sqrt(max(0.15, hoft_m / 2.0))
    grans_p90 = float(max_glid_p90_m_s) if max_glid_p90_m_s is not None else round(0.14 * sk_f, 4)
    grans_stod = float(max_stod_glid_m) if max_stod_glid_m is not None else round(max(0.015, 0.030 * (hoft_m / 2.0)), 4)

    T, n_fot, _ = fot_pos_xyz.shape
    glid_v = []
    max_stod_m = 0.0
    for fi in range(n_fot):
        stod_start_xy = None
        for t in range(1, T):
            k_nu = bool(fot_pos_xyz[t, fi, 2] <= kz)
            k_fo = bool(fot_pos_xyz[t - 1, fi, 2] <= kz)
            if k_nu and k_fo:
                dxy = float(np.hypot(fot_pos_xyz[t, fi, 0] - fot_pos_xyz[t - 1, fi, 0],
                                     fot_pos_xyz[t, fi, 1] - fot_pos_xyz[t - 1, fi, 1]))
                glid_v.append(dxy / max(1e-6, dt_s))
                if stod_start_xy is None:
                    stod_start_xy = fot_pos_xyz[t - 1, fi, :2]
                tot_d = float(np.hypot(fot_pos_xyz[t, fi, 0] - stod_start_xy[0],
                                       fot_pos_xyz[t, fi, 1] - stod_start_xy[1]))
                max_stod_m = max(max_stod_m, tot_d)
            else:
                stod_start_xy = None

    p90 = float(np.percentile(glid_v, 90)) if glid_v else 0.0
    godkand = (p90 <= grans_p90) and (max_stod_m <= grans_stod)
    res = {
        "sparr": "2_fotglid_stod_alt6842",
        "godkand": godkand,
        "glid_p90_m_s": round(p90, 4),
        "grans_p90_m_s": grans_p90,
        "max_stod_glid_m": round(max_stod_m, 4),
        "grans_stod_glid_m": grans_stod,
        "n_stod_prov": len(glid_v),
    }
    if not godkand:
        res["fel"] = (
            f"STOPP Alt 6842 (#2 fotglid): p90={p90:.3f} m/s (gräns {grans_p90:.3f}) "
            f"eller stödfasglid={max_stod_m*100:.1f} cm (gräns {grans_stod*100:.1f} cm)"
        )
    return res


# ============================================================================
# 3. RYCK- OCH GUMMIBENS-SPÄRR I SVINGET (Alt 6842 #3)
# ============================================================================
def validera_sving_ryck_och_leder(
    fot_pos_xyz: np.ndarray,
    dt_s: float,
    hoft_m: float,
    max_fot_v_m_s: float | None = None,
    led_overtramp_max_grad: float = 0.0,
    max_tillatet_overtramp_grad: float = 3.5,
) -> dict[str, Any]:
    """Hårt tak på max 3D-fothastighet mellan två bildrutor + ledvinkelövertramp (fångar 18,05 m/s-ryck)."""
    sk_f = math.sqrt(max(0.15, hoft_m / 2.0))
    grans_v = float(max_fot_v_m_s) if max_fot_v_m_s is not None else round(10.0 * sk_f, 3)

    diffs = np.diff(fot_pos_xyz, axis=0)
    v3d = np.linalg.norm(diffs, axis=-1) / max(1e-6, dt_s)  # [T-1, n_fot]
    max_v = float(np.max(v3d)) if v3d.size else 0.0
    varsta_idx = np.unravel_index(int(np.argmax(v3d)), v3d.shape) if v3d.size else (0, 0)

    godkand = (max_v <= grans_v) and (led_overtramp_max_grad <= max_tillatet_overtramp_grad)
    res = {
        "sparr": "3_sving_ryck_och_leder_alt6842",
        "godkand": godkand,
        "max_fot_v_m_s": round(max_v, 3),
        "grans_fot_v_m_s": grans_v,
        "varsta_ruta": int(varsta_idx[0]),
        "varsta_fot_idx": int(varsta_idx[1]),
        "led_overtramp_max_grad": round(float(led_overtramp_max_grad), 2),
        "grans_overtramp_grad": float(max_tillatet_overtramp_grad),
    }
    if not godkand:
        res["fel"] = (
            f"STOPP Alt 6842 (#3 svingryck/gummiben): max fothastighet={max_v:.2f} m/s vid ruta {varsta_idx[0]} "
            f"(gräns {grans_v:.2f} m/s) eller ledövertramp={led_overtramp_max_grad:.2f}° (gräns {max_tillatet_overtramp_grad:.1f}°)"
        )
    return res


# ============================================================================
# 4. SVÄVANDE FOTSULA VID JORDLAST + HINDERKLIPPNING (Alt 6842 #4)
# ============================================================================
def validera_sula_och_hinder(
    sula_hojd_vid_jordlast_mm: list[float] | np.ndarray,
    hinder_intrangning_mm: list[float] | np.ndarray,
    max_svav_mm: float = 25.0,
    max_hinder_mm: float = 1.0,
) -> dict[str, Any]:
    """Stoppar svävande fotsula vid registrerad jordlast (fångar 150,97 mm) samt hinderklippning (fångar 2,36 mm)."""
    svav_arr = np.asarray(sula_hojd_vid_jordlast_mm, dtype=np.float64)
    hind_arr = np.asarray(hinder_intrangning_mm, dtype=np.float64)
    max_svav = float(np.max(svav_arr)) if svav_arr.size else 0.0
    max_hind = float(np.max(hind_arr)) if hind_arr.size else 0.0
    godkand = (max_svav <= max_svav_mm) and (max_hind <= max_hinder_mm)
    res = {
        "sparr": "4_sula_och_hinder_alt6842",
        "godkand": godkand,
        "max_svav_vid_jordlast_mm": round(max_svav, 2),
        "grans_svav_mm": float(max_svav_mm),
        "max_hinder_intrangning_mm": round(max_hind, 2),
        "grans_hinder_mm": float(max_hinder_mm),
    }
    if not godkand:
        res["fel"] = (
            f"STOPP Alt 6842 (#4 sula/hinder): svävande sula={max_svav:.2f} mm (gräns {max_svav_mm:.1f} mm) "
            f"eller hinderklippning={max_hind:.2f} mm (gräns {max_hinder_mm:.1f} mm)"
        )
    return res


# ============================================================================
# 5. VERTIKAL HUVUDNICKNING (PITCH) + PLÖTSLIG HÖFTSÄNKNING (Alt 6842 #5)
# ============================================================================
def validera_huvud_och_hoft(
    huvud_pitch_grad: np.ndarray,
    hoft_z_m: np.ndarray,
    hoft_m: float,
    max_pitch_spann_grad: float = 14.0,
    max_hoft_sankning_ruta_mm: float | None = None,
) -> dict[str, Any]:
    """Stoppar kraftig vertikal huvudnickning (fångar 27,1°) och plötslig höftsänkning per bildruta (fångar 220 mm)."""
    hp = np.asarray(huvud_pitch_grad, dtype=np.float64)
    hz = np.asarray(hoft_z_m, dtype=np.float64)
    pitch_spann = float(np.max(hp) - np.min(hp)) if hp.size else 0.0
    dz_mm = np.diff(hz) * 1000.0 if hz.size >= 2 else np.array([0.0])
    max_sank_mm = float(np.max(-dz_mm)) if dz_mm.size else 0.0
    varsta_r = int(np.argmax(-dz_mm)) if dz_mm.size else 0
    grans_sank = float(max_hoft_sankning_ruta_mm) if max_hoft_sankning_ruta_mm is not None else round(max(12.0, 50.0 * (hoft_m / 2.2)), 1)

    godkand = (pitch_spann <= max_pitch_spann_grad) and (max_sank_mm <= grans_sank)
    res = {
        "sparr": "5_huvud_pitch_och_hoft_alt6842",
        "godkand": godkand,
        "huvud_pitch_spann_grad": round(pitch_spann, 2),
        "grans_pitch_spann_grad": float(max_pitch_spann_grad),
        "max_hoft_sankning_ruta_mm": round(max_sank_mm, 2),
        "varsta_hoft_ruta": varsta_r,
        "grans_hoft_sankning_ruta_mm": grans_sank,
    }
    if not godkand:
        res["fel"] = (
            f"STOPP Alt 6842 (#5 huvud/höft): pitch-spann={pitch_spann:.2f}° (gräns {max_pitch_spann_grad:.1f}°) "
            f"eller höftsänkning={max_sank_mm:.1f} mm på ruta {varsta_r} (gräns {grans_sank:.1f} mm)"
        )
    return res


# ============================================================================
# 6. 5-SEKUNDERS AUTOMATISK MODELLKOLL FÖRE COLAB-START (Alt 6842 #6)
# ============================================================================
def _las_glb_accessor(g: dict, bin_chunk: bytes, acc_idx: int) -> np.ndarray:
    acc = g["accessors"][acc_idx]
    bv = g["bufferViews"][acc["bufferView"]]
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    count = int(acc["count"])
    comp_map = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    ncomp_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    dtype = comp_map[int(acc["componentType"])]
    ncomp = ncomp_map[acc["type"]]
    stride = int(bv.get("byteStride", 0))
    item_sz = np.dtype(dtype).itemsize * ncomp
    if stride == 0 or stride == item_sz:
        arr = np.frombuffer(bin_chunk, dtype=dtype, count=count * ncomp, offset=offset).reshape(count, ncomp)
    else:
        raw = np.frombuffer(bin_chunk, dtype=np.uint8, count=count * stride, offset=offset).reshape(count, stride)
        arr = np.frombuffer(raw[:, :item_sz].tobytes(), dtype=dtype).reshape(count, ncomp)
    return arr


def forprov_modell_5s(
    glb_path: pathlib.Path | str,
    map_doc: dict[str, Any] | None = None,
    max_sula_avvik_mm: float = 35.0,
    max_fot_ben_avvik_cm: float = 25.0,
) -> dict[str, Any]:
    """< 1 s binär kontroll av 3D-modellen FÖRE Colab-start (benkoppling, 0 oviktade hörn, fotsulehöjd)."""
    p = pathlib.Path(glb_path)
    if not p.is_file():
        return {"sparr": "6_modellkoll_5s_alt6842", "godkand": False, "fel": f"STOPP Alt 6842 (#6): saknar GLB {p}"}

    raw = p.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        return {"sparr": "6_modellkoll_5s_alt6842", "godkand": False, "fel": f"STOPP Alt 6842 (#6): ogiltig GLB-header i {p.name}"}
    clen0, ctype0 = struct.unpack_from("<II", raw, 12)
    g = json.loads(raw[20 : 20 + clen0].decode("utf-8"))
    pos1 = 20 + clen0
    bin_chunk = b""
    if pos1 + 8 <= len(raw):
        clen1, ctype1 = struct.unpack_from("<II", raw, pos1)
        if ctype1 == 0x004E4942:
            bin_chunk = raw[pos1 + 8 : pos1 + 8 + clen1]

    nodes = g.get("nodes", [])
    skins = g.get("skins", [])
    if not skins:
        return {"sparr": "6_modellkoll_5s_alt6842", "godkand": False, "fel": f"STOPP Alt 6842 (#6): {p.name} saknar skin/skelett"}
    joint_names = {nodes[ji].get("name", "") for ji in skins[0].get("joints", [])}

    # 1) Benkoppling mot rigg_108_mappning + kärnben
    karnben = ("backen", "bak_lar_H", "bak_lar_V", "bak_skank_H", "bak_skank_V", "bak_fot_H", "bak_fot_V")
    saknade_karnben = [b for b in karnben if b not in joint_names]
    mappade_ok = 0
    mappade_tot = 0
    if map_doc and "rigg_108_mappning" in map_doc:
        rm = map_doc["rigg_108_mappning"]
        mappade_tot = len(rm)
        mappade_ok = sum(1 for bn in rm.keys() if bn in joint_names)

    # 2) Huvudmesh: 0 oviktade hörn + fotsulehöjd (Y i glTF = Z upp i värld)
    oviktade_horn = 0
    tot_horn = 0
    y_min_world = float("inf")
    # Hitta största meshen
    best_mesh = None
    best_nv = -1
    for mesh in g.get("meshes", []):
        nv = sum(int(g["accessors"][pr["attributes"]["POSITION"]]["count"]) for pr in mesh.get("primitives", []) if "POSITION" in pr.get("attributes", {}))
        if nv > best_nv:
            best_nv = nv
            best_mesh = mesh

    if best_mesh is None:
        return {"sparr": "6_modellkoll_5s_alt6842", "godkand": False, "fel": f"STOPP Alt 6842 (#6): {p.name} saknar mesh"}

    all_pos, all_j0, all_w0 = [], [], []
    for pr in best_mesh.get("primitives", []):
        attrs = pr.get("attributes", {})
        if "POSITION" not in attrs:
            continue
        pos = _las_glb_accessor(g, bin_chunk, attrs["POSITION"])
        tot_horn += len(pos)
        y_min_world = min(y_min_world, float(np.min(pos[:, 1])))
        if "WEIGHTS_0" not in attrs:
            oviktade_horn += len(pos)
        else:
            w0 = _las_glb_accessor(g, bin_chunk, attrs["WEIGHTS_0"]).astype(np.float64)
            wsum = np.sum(w0, axis=1)
            oviktade_horn += int(np.sum(wsum < 1e-4))
            if "JOINTS_0" in attrs:
                all_pos.append(pos.astype(np.float64))
                all_j0.append(_las_glb_accessor(g, bin_chunk, attrs["JOINTS_0"]).astype(np.int64))
                all_w0.append(w0)

    # 3) Skelett-mot-hud-passform (Alt 6857-grind): fotbenet måste ligga inuti hudens verkliga fotsula!
    max_fot_ben_avvik_m = 0.0
    varsta_fot_ben = ""
    if all_pos and "inverseBindMatrices" in skins[0]:
        P = np.concatenate(all_pos, axis=0)
        J = np.concatenate(all_j0, axis=0)
        W = np.concatenate(all_w0, axis=0)
        j_list = [nodes[ji].get("name", "") for ji in skins[0].get("joints", [])]
        ibms = _las_glb_accessor(g, bin_chunk, skins[0]["inverseBindMatrices"]).reshape(-1, 4, 4)
        j_pos = {nm: np.linalg.inv(ibms[ji].T)[:3, 3] for ji, nm in enumerate(j_list)}
        hojd_m = float(P[:, 1].max() - P[:, 1].min())
        for fn in ("fram_fot_V", "fram_fot_H", "bak_fot_V", "bak_fot_H"):
            if fn not in j_pos:
                continue
            sida = fn[-1]
            pref = "fram_ta" if fn.startswith("fram") else "bak_ta"
            rel = [i for i, n in enumerate(j_list) if n == fn or n == f"{fn}_spets" or (n.startswith(pref) and f"_{sida}_" in n)]
            if not rel:
                continue
            wv = np.where(np.isin(J, rel), W, 0.0).sum(axis=1)
            sel = (wv > 0.25) & (P[:, 1] < y_min_world + max(0.15, 0.08 * hojd_m))
            if int(np.sum(sel)) < 5:
                continue
            cent_xz = P[sel][:, [0, 2]].mean(axis=0)
            b0 = j_pos[fn][[0, 2]]
            b1 = j_pos[f"{fn}_spets"][[0, 2]] if f"{fn}_spets" in j_pos else b0
            ab = b1 - b0
            denom = float(np.dot(ab, ab))
            t = float(np.clip(float(np.dot(cent_xz - b0, ab)) / denom, 0.0, 1.0)) if denom > 1e-8 else 0.0
            err = float(np.linalg.norm(cent_xz - (b0 + t * ab)))
            if err > max_fot_ben_avvik_m:
                max_fot_ben_avvik_m = err
                varsta_fot_ben = fn

    sula_avvik_mm = abs(y_min_world) * 1000.0 if math.isfinite(y_min_world) else 9999.0
    fot_ben_avvik_cm = max_fot_ben_avvik_m * 100.0
    fel_lista = []
    if saknade_karnben:
        fel_lista.append(f"saknar kärnben: {saknade_karnben}")
    if mappade_tot > 0 and mappade_ok < min(12, mappade_tot):
        fel_lista.append(f"för få mappade ben ({mappade_ok}/{mappade_tot})")
    if oviktade_horn > 0:
        fel_lista.append(f"{oviktade_horn}/{tot_horn} oviktade hörn")
    if sula_avvik_mm > max_sula_avvik_mm:
        fel_lista.append(f"fotsulehöjd avviker {sula_avvik_mm:.1f} mm från 0 (gräns {max_sula_avvik_mm:.1f} mm)")
    if fot_ben_avvik_cm > max_fot_ben_avvik_cm:
        fel_lista.append(
            f"skelettben ligger utanför hudens fotsula: {varsta_fot_ben} avviker {fot_ben_avvik_cm:.1f} cm "
            f"(gräns {max_fot_ben_avvik_cm:.1f} cm)"
        )

    godkand = len(fel_lista) == 0
    res = {
        "sparr": "6_modellkoll_5s_alt6842",
        "godkand": godkand,
        "glb": p.name,
        "antal_ben": len(joint_names),
        "mappade_ben": f"{mappade_ok}/{mappade_tot}" if mappade_tot else "n/a",
        "tot_horn": tot_horn,
        "oviktade_horn": oviktade_horn,
        "sula_avvik_mm": round(sula_avvik_mm, 2),
        "fot_ben_avvik_cm": round(fot_ben_avvik_cm, 1),
        "varsta_fot_ben": varsta_fot_ben,
        "saknade_karnben": saknade_karnben,
    }
    if not godkand:
        res["fel"] = f"STOPP Alt 6842 (#6 modellkoll {p.name}): " + "; ".join(fel_lista)
    return res


# ============================================================================
# 7. VIKT-ANPASSAD LEDSTYVHET & DÄMPNING FÖR BEBISAR OCH LÄTTA DJUR (Alt 6842 #7)
# ============================================================================
def berakna_vikt_anpassad_fysik(massa_kg: float, s_L: float, s_M: float) -> dict[str, float]:
    """Ger fysikaliskt anpassade styr- och kontaktramverk för lätta djur och bebisar (Regel 19 + Alt 6842 #7)."""
    if massa_kg < 80.0:
        hill_fac = 1.45
        sim_dt = 0.001
        solref_t = 0.004
    elif massa_kg < 500.0:
        hill_fac = 1.25
        sim_dt = 0.002
        solref_t = 0.005
    else:
        hill_fac = 1.15
        sim_dt = 0.002
        solref_t = 0.006
    return {
        "s_I": float(s_M * (s_L ** 2)),
        "s_kp": float(s_M * s_L * hill_fac),
        "s_kv": float(s_M * (s_L ** 1.5) * (0.92 * hill_fac + 0.08)),
        "sim_dt": sim_dt,
        "solref_t": solref_t,
    }


def validera_vikt_anpassad_xml(xml_path: pathlib.Path | str) -> dict[str, Any]:
    """Verifierar att en MuJoCo-XML har rimlig vikt-anpassad ledstyvhet, dämpning och tidsteg (fångar vuxen-kp på bebis)."""
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    massa_kg = float(np.sum(m.body_mass))
    sim_dt = float(m.opt.timestep)
    hoft_m = float(m.key_qpos[0, 2]) if m.nkey > 0 else float(m.body_pos[1, 2])
    mgh = max(1.0, massa_kg * 9.81 * max(0.15, hoft_m))

    kp = np.asarray(m.actuator_gainprm[:, 0], dtype=np.float64)
    kv = np.asarray(-m.actuator_biasprm[:, 2], dtype=np.float64)
    kp_med_kvot = float(np.median(kp)) / mgh
    kp_max_kvot = float(np.max(kp)) / mgh
    kv_med = float(np.median(kv))

    fel = []
    if massa_kg < 80.0 and sim_dt > 0.00105:
        fel.append(f"lätt djur ({massa_kg:.1f} kg) har för stort tidsteg sim_dt={sim_dt:.4f}s (kräver <=0.001s)")
    if kp_max_kvot > 35.0:
        fel.append(f"överstyva leder kp_max/mgh={kp_max_kvot:.1f} (>35, risk för numerisk explosion på lätt kropp)")
    if kp_med_kvot < 0.15:
        fel.append(f"understyva leder kp_med/mgh={kp_med_kvot:.2f} (<0.15, djuret kan inte bära sin vikt)")
    if kv_med <= 0.01:
        fel.append(f"saknar dämpning kv_med={kv_med:.4f}")

    godkand = len(fel) == 0
    res = {
        "sparr": "7_vikt_anpassad_fysik_alt6842",
        "godkand": godkand,
        "massa_kg": round(massa_kg, 2),
        "hoft_m": round(hoft_m, 3),
        "sim_dt": sim_dt,
        "kp_med_per_mgh": round(kp_med_kvot, 3),
        "kp_max_per_mgh": round(kp_max_kvot, 3),
        "kv_med": round(kv_med, 3),
    }
    if not godkand:
        res["fel"] = f"STOPP Alt 6842 (#7 vikt-fysik {pathlib.Path(xml_path).name}): " + "; ".join(fel)
    return res


# ============================================================================
# 8. TRYGG ELEFANT-/NOSHÖRNINGSGÅNG FÖR TUNGA FYRBENTA (Alt 6867 — Håkan 2026-12-27)
# ============================================================================
def validera_trygg_fyrbent_gang_alt6867(
    t_500: np.ndarray,
    fz_bw_500: np.ndarray,
    qpos_500: np.ndarray,
    t_start_s: float = 1.5,
    t_start_slut_s: float = 3.5,
    t_gang_slut_s: float = 18.0,
    max_enfot_pct: float = 0.0,
    min_trefot_start_pct: float = 75.0,
    max_fz_sum_bw: float = 1.65,
    max_snuddar_50ms: int = 25,
    max_roll_span_deg: float = 5.0,
) -> dict[str, Any]:
    """Hård slutspärr för tunga fyrbenta (Alt 6867): 0,0 % 1-fotsstöd, >= 3-fotsstöd i start,
    mjuka nedslag <= 1,65 BW, minimala <50 ms marksnuddar och rak lugn bål utan sidokrängning.
    """
    t = np.asarray(t_500, dtype=np.float64)
    fz = np.asarray(fz_bw_500, dtype=np.float64)
    q = np.asarray(qpos_500[:, 3:7], dtype=np.float64)
    assert fz.ndim == 2 and fz.shape[1] == 4, f"Förväntade 4 fötter i fz_bw_500, fick {fz.shape}"

    n_stod = np.sum(fz > 0.02, axis=1)
    m_start = (t >= t_start_s) & (t <= t_start_slut_s)
    m_gang = (t >= t_start_s) & (t <= t_gang_slut_s)

    en_eller_noll_pct = float(np.mean(n_stod[m_gang] <= 1) * 100.0) if np.any(m_gang) else 0.0
    trefot_start_pct = float(np.mean(n_stod[m_start] >= 3) * 100.0) if np.any(m_start) else 100.0
    max_fz_start = float(np.max(np.sum(fz[m_start], axis=1))) if np.any(m_start) else 0.0
    max_fz_gang = float(np.max(np.sum(fz[m_gang], axis=1))) if np.any(m_gang) else 0.0

    # Räkna korta <50 ms marksnuddar (dt ~ 2 ms -> <25 delsteg)
    dt_med = float(np.median(np.diff(t))) if len(t) > 1 else 0.002
    steg_50ms = max(2, int(round(0.050 / max(1e-5, dt_med))))
    snuddar = 0
    for fi in range(4):
        c = fz[:, fi] > 0.01
        i = 0
        n_c = len(c)
        while i < n_c:
            if c[i]:
                j = i
                while j < n_c and c[j]:
                    j += 1
                if (j - i) < steg_50ms:
                    snuddar += 1
                i = j
            else:
                i += 1

    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll_deg = np.degrees(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    roll_span = float(np.ptp(roll_deg[m_gang])) if np.any(m_gang) else 0.0

    fel = []
    if en_eller_noll_pct > max_enfot_pct + 1e-6:
        fel.append(f"1-/0-fotsstöd {en_eller_noll_pct:.2f} % (> {max_enfot_pct:.1f} %)")
    if trefot_start_pct < min_trefot_start_pct:
        fel.append(f">=3-fotsstöd i start bara {trefot_start_pct:.1f} % (< {min_trefot_start_pct:.1f} %)")
    if max_fz_start > max_fz_sum_bw:
        fel.append(f"hård start-nedslagstopp {max_fz_start:.2f} BW (> {max_fz_sum_bw:.2f} BW)")
    if snuddar > max_snuddar_50ms:
        fel.append(f"{snuddar} korta <50 ms marksnuddar (> {max_snuddar_50ms})")
    if roll_span > max_roll_span_deg:
        fel.append(f"bål-roll-spann {roll_span:.2f}° (> {max_roll_span_deg:.1f}°)")

    godkand = len(fel) == 0
    res = {
        "sparr": "8_trygg_fyrbent_gang_alt6867",
        "godkand": godkand,
        "en_eller_noll_stod_pct": round(en_eller_noll_pct, 2),
        "trefot_start_pct": round(trefot_start_pct, 1),
        "max_fz_start_bw": round(max_fz_start, 3),
        "max_fz_gang_bw": round(max_fz_gang, 3),
        "marksnuddar_50ms": int(snuddar),
        "bal_roll_span_deg": round(roll_span, 2),
    }
    if not godkand:
        res["fel"] = "STOPP Alt 6867 (#8 trygg fyrbent gång): " + "; ".join(fel)
    return res

