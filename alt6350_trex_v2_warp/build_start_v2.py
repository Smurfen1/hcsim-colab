#!/usr/bin/env python3
"""Alt 6350 (Rorelser): Bygg fristående v2-paket (`trex_d58_sd3_p01_solref006_j20_zfix_v2`)
med Astras Omgång 9-korrigering av geometrisk starthöjd efter ledbrus + käkstart
i både JAX/Warp reset och CPU kor_utvardering_p0ef!
Indata: resultat av build_reset.py (`pkg_j20`).
"""
from pathlib import Path
import shutil
import sys

src, dst = map(lambda x: Path(x).resolve(), sys.argv[1:])
assert not dst.exists() and src not in dst.parents

p = Path("kod/pilot_playground_alt3716.py")
c = Path("kod/colab_trana_alt4890_trex_p0_omg2.py")


def patch_once(rel: Path, old: str, new: str) -> str:
    txt = (src / rel).read_text(encoding="utf-8")
    assert txt.count(old) == 1, f"Hittade inte unik match i {rel}"
    out = txt.replace(old, new)
    compile(out, str(rel), "exec")
    return out


# 1. I JAX/Warp reset: efter mjx.forward, höj qpos[2] för tvåbent T. rex D58 om lägsta fotmarkör < 0.002 m
old_p = """        data = mjx.forward(self._mjx_model, data)
        if self._ar_fyrbent and self._fot_kapsel_ids.size > 0:"""
new_p = """        data = mjx.forward(self._mjx_model, data)
        if (not self._ar_fyrbent) and self._map_doc.get("art") == "Tyrannosaurus_rex" and getattr(self._config, "trex_d58_motor", False):
            _z_low_trex = jp.minimum(
                jp.min(data.site_xpos[self._foot_site_ids, 2]),
                jp.min(data.site_xpos[self._foot_hal_ids, 2]),
            )
            _lift_trex = jp.maximum(jp.float32(0.0), jp.float32(0.002) - _z_low_trex)
            qpos = qpos.at[2].add(_lift_trex)
            data = data.replace(qpos=qpos)
            data = mjx.forward(self._mjx_model, data)
        if self._ar_fyrbent and self._fot_kapsel_ids.size > 0:"""

# 2. I CPU kor_utvardering_p0ef: exakt Astras Omg9 3-raders starthöjdskorrigering efter mj_forward
old_c = """        d.ctrl[:] = c0
        mujoco.mj_forward(m, d)"""
new_c = """        d.ctrl[:] = c0
        mujoco.mj_forward(m, d)
        if env._map_doc.get("art") == "Tyrannosaurus_rex" and getattr(env._config, "trex_d58_motor", False):
            _z_low_c = min(float(d.site_xpos[spets_ids, 2].min()), float(d.site_xpos[hal_ids, 2].min()))
            _lift_c = max(0.0, 0.002 - _z_low_c)
            if _lift_c > 0.0:
                d.qpos[2] += _lift_c
                mujoco.mj_forward(m, d)"""

tp = patch_once(p, old_p, new_p)
tc = patch_once(c, old_c, new_c)

shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
(dst / p).write_text(tp, encoding="utf-8")
(dst / c).write_text(tc, encoding="utf-8")
print(f"OK: byggde {dst}")
