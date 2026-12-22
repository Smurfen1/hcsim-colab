"""Kör på utdata från bygg_p3.py --motor. Skapar en ny, fristående testkatalog."""
import sys,shutil,hashlib
from pathlib import Path
src,dst=map(lambda f:Path(f).resolve(),sys.argv[1:])
assert not dst.exists() and src not in dst.parents
p=Path('kod/pilot_playground_alt3716.py')
assert hashlib.sha256((src/p).read_bytes()).hexdigest()=='8af171a1cf3f979bf811881cb9ad3a93d3387226180dcfa11c4f71f45df0322e'
assert hashlib.sha256((src/'kod/trex_motor.py').read_bytes()).hexdigest()=='cbedd77f8a304b90a7dc8a360a325ee9bcb931a16874d1d6ec8ed2a4dedc116f'
a=(src/p).read_text()
old='''        if self._ar_fyrbent:
            m = self._mj_model
            h_dt = float(m.opt.timestep)'''
new='''        # Alt6327 CPU-försök i separat paket med fryst sd3.
        _trex = (map_doc.get("art") == "Tyrannosaurus_rex"
                 and bool(getattr(config, "trex_d58_motor", False)))
        if _trex:
            m = self._mj_model
            if (m.nu, m.nv, m.opt.timestep) != (47, 53, .002) or self._ar_fyrbent:
                raise ValueError("Fel modell för P0.1")
            _ids = [m.geom(g).id for g in ("mark_plan", "geom_bak_fot_H_sula",
                    "geom_bak_fot_H_bredd", "geom_bak_fot_V_sula", "geom_bak_fot_V_bredd")]
            if not np.all(m.geom_solref[_ids] == np.array([.004, 1.])):
                raise ValueError("Oväntad solref")
            m.geom_solref[_ids, 0] = .006
        if self._ar_fyrbent or _trex:
            m = self._mj_model
            h_dt = float(m.opt.timestep)'''
assert a.count(old)==1
a=a.replace(old,new)
compile(a,str(p),'exec')
shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__'))
(dst/p).write_text(a)
