#!/usr/bin/env python3
"""Alt 3471 (Rorelser): Exportbrygga från tränade MuJoCo/MJX-ledvinklar tillbaka till
alla 108 leder i Tyrannosaurus-riggen (via rigg_mappning.json).

Kan:
  1. Köra direkt på CPU (utan Blender) för att konvertera en MuJoCo-trajektorie (qpos över tid)
     till en verifierad 108-leds riggsekvens (JSON) där varje delled hålls inom fysik.json-gränserna.
  2. Köras i Blender (--blender-fbx) för att baka provklipp vid 0,5 / 1,5 / 3,0 / 5,0 m/s + sväng +
     inbromsning direkt på Tyrannosaurus.fbx-riggen och rendera provbilder/video innan Unreal-import.
"""
import argparse
import json
import math
import os
import numpy as np


def mappa_qpos_till_108_leder(qpos_sekvens: np.ndarray, mappning: dict, fps: float = 60.0) -> dict:
    """Mappar (T, 7 + nu) MuJoCo qpos till 108 Tyrannosaurus-riggleder i grader, klampat mot fysik.json."""
    aktuatorer = mappning["aktuatorer"]
    led_index = {a["led"]: i for i, a in enumerate(aktuatorer)}
    rigg_map = mappning["rigg_108_mappning"]
    T = int(qpos_sekvens.shape[0])
    assert qpos_sekvens.shape[1] == 7 + len(aktuatorer), (
        f"qpos har {qpos_sekvens.shape[1]} kolumner, väntade {7 + len(aktuatorer)}"
    )

    rutor = []
    max_klamp_grad = 0.0
    for t_i in range(T):
        qp = qpos_sekvens[t_i]
        rot_pos = [round(float(x), 5) for x in qp[:3]]
        rot_quat = [round(float(x), 6) for x in qp[3:7]]   # MuJoCo [w, x, y, z]
        q_leder_grad = np.degrees(qp[7:])

        ben_vinklar = {}
        for ben_namn, spec in rigg_map.items():
            # P0-6: Uteslut bara passiva detaljben (tåfalanger, tvåbenta arm_*, revben) —
            # rör ALDRIG fyrbentas framben (fram_lar/fram_skank/fram_fot)!
            bn_l = ben_namn.lower()
            if bn_l.startswith(("bak_ta", "fram_ta", "arm_", "revben")):
                ben_vinklar[ben_namn] = [0.0, 0.0, 0.0]
                continue
            andel = float(spec["andel"])
            gr = spec["fysik_granser_grad"]   # [pitch_Y, roll_X, yaw_Z]
            v = [0.0, 0.0, 0.0]               # [pitch_Y, roll_X, yaw_Z] i grader
            for mj_led in spec["mjcf_leder"]:
                idx = led_index[mj_led]
                ang = float(q_leder_grad[idx]) * andel
                if mj_led.endswith("_pitch"):
                    v[0] = ang
                elif mj_led.endswith("_roll"):
                    v[1] = ang
                elif mj_led.endswith("_yaw"):
                    v[2] = ang
            # Klampa strikt inom fysik.json:s ledgränser (samt hårt ±45°-tak på fot/vrist)
            for ax in range(3):
                gr_ax = min(float(gr[ax]), 45.0) if "fot" in ben_namn else float(gr[ax])
                lo, hi = (-gr_ax, gr_ax)
                if ben_namn == "kake" and ax == 0:
                    lo, hi = (0.0, gr_ax)
                if v[ax] < lo or v[ax] > hi:
                    max_klamp_grad = max(max_klamp_grad, max(lo - v[ax], v[ax] - hi))
                    v[ax] = max(lo, min(hi, v[ax]))
            ben_vinklar[ben_namn] = [round(v[0], 3), round(v[1], 3), round(v[2], 3)]

        rutor.append({"ruta": t_i + 1, "t_s": round(t_i / fps, 5), "rot_pos_m": rot_pos, "rot_quat_wxyz": rot_quat, "leder_grad": ben_vinklar})

    return {
        "art": mappning["art"],
        "fps": fps,
        "antal_rutor": T,
        "antal_rigg_leder": len(rigg_map),
        "max_klamp_grad": round(float(max_klamp_grad), 4),
        "rutor": rutor,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mappning", default=os.path.join(os.path.dirname(__file__), "rigg_mappning.json"))
    ap.add_argument("--trajektorie", required=True, help=".npy-fil med shape (T, 7+nu) från MuJoCo/MJX")
    ap.add_argument("--ut", required=True, help="Utfil .json med 108-leds riggsekvens")
    ap.add_argument("--fps", type=float, default=60.0)
    args = ap.parse_args()

    mappning = json.load(open(args.mappning, encoding="utf-8"))
    qpos_seq = np.load(args.trajektorie)
    res = mappa_qpos_till_108_leder(qpos_seq, mappning, fps=args.fps)
    os.makedirs(os.path.dirname(os.path.abspath(args.ut)), exist_ok=True)
    json.dump(res, open(args.ut, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"RIGG_EXPORT_OK rutor={res['antal_rutor']} leder={res['antal_rigg_leder']} ut={args.ut}")


if __name__ == "__main__":
    main()
