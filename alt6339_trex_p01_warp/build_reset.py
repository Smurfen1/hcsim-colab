"""Separat försök för käkens startläge. Indata är resultat av build_p01.py."""
from pathlib import Path
import sys, shutil
src,dst=map(lambda x:Path(x).resolve(),sys.argv[1:])
assert not dst.exists() and src not in dst.parents
p=Path('kod/pilot_playground_alt3716.py')
c=Path('kod/colab_trana_alt4890_trex_p0_omg2.py')
def insert(f,old,add):
    a=(src/f).read_text()
    assert a.count(old)==1
    a=a.replace(old,add+old)
    compile(a,str(f),'exec')
    return a
assert 'm.geom_solref[_ids, 0] = .006' in (src/p).read_text()
t=insert(p,'        if self._mjx_impl == "warp":\n            data = mjx.make_data(','''        if self._map_doc.get("art")=="Tyrannosaurus_rex" and getattr(self._config, "trex_d58_motor", False):
            k = int(self._p0a_idx["kake"])
            qpos = qpos.at[7+k].set(jp.maximum(qpos[7+k], self._jnt_lo[k]+.020))
''')
u=insert(c,'        d.qvel[:] = 0.0\n        v_start =', '''        if env._map_doc.get("art")=="Tyrannosaurus_rex" and getattr(env._config, "trex_d58_motor", False):
            k = int(env._p0a_idx["kake"])
            d.qpos[7+k] = max(d.qpos[7+k], jnt_lo[k]+.020)
''')
shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__'))
(dst/p).write_text(t)
(dst/c).write_text(u)
