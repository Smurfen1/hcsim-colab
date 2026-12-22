"""Mellangrind efter en träningskörning. Exit 1 om ingen NY kandidat kvalificerar sig."""
from pathlib import Path
import math, json, sys
def check(u):
    r=u['rak']['fron']
    k=u['knuff']['fron']
    if (len(r),len(k))!=(10,5):return False
    if not all(f['ok'] for f in k):return False
    for f in r+k:
        d=f['diag_p0e']
        if f['steg']!=1000 or d['led_overtramp_pct']!=0:return False
        if not (isinstance(f['z_min_sub_mm'],(int,float)) and math.isfinite(f['z_min_sub_mm']) and f['z_min_sub_mm']>=-8.1):return False
        if not (0 < d['fz_peak_bw'] <= 6.42):return False
    for f in r:
        if not (f['grind11']['godkand'] and 1.25<=f['v_snitt']<=1.35 and
                f['flyg_pct']<=.5 and min(f['stod_andel'])>=.40 and f['huv_pct']>=90
                and f['arm_max_spann_grad']<=12 and f['kake_max_grad']<=-13):return False
    jac=[max(f['diag_p0e']['p90_kontakt_jac_m_s']) for f in r]
    return (all(0<=v<=.20 for f in r for v in f['p90_m_s']) and
            all(math.isfinite(x) and x>=0 for x in jac) and sum(jac)/10<=.295)
if __name__=='__main__':
    data=json.loads(Path(sys.argv[1]).read_text())
    qualified=[]
    for name,u in data.items():
        if not name.startswith('snap_'):continue
        ok=check(u)
        print(name, 'vidare till 40+5' if ok else 'stopp')
        if ok:qualified.append(name)
    sys.exit(0 if qualified else 1)
