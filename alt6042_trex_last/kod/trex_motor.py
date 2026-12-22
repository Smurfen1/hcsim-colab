"""Försök på T. rex D58, vid rak gång 1,30 m/s före P0-A."""
X = [0.009570505888545515, 0.009173367698613218, -0.022335988314760254, 0.003315200849041012, 0.027741936428198215, 0.009888647716196713, 0.007107581397134855, 0.013016651253578515, -0.057254907872306256, 0.041078438444103346, -0.016446677576461028, -0.028775677984489358, -0.3242323664777252, -0.023990704402568206, 0.1735962660293607, -0.15298626653263053]

def korrigera(q, scale, fas, tid, grav, qpos, xp, gain=1.5, brake=10.0, threshold=.055):
    """Använd numpy eller jax.numpy som xp. Kräver D58:s ledordning."""
    x = X
    t = xp.clip(tid / .40, 0., 1.)
    r = t*t*(3.-2.*t)
    tilt = xp.sign(grav[1]) * xp.maximum(0., xp.abs(grav[1]) - .04)
    def add(a,i,v):
        if hasattr(a,'at'):
            return a.at[i].add(v)
        a[i] += v
        return a
    q, scale = q.copy(), scale.copy()
    for i, u in ((6,fas),(0,(fas+.5)%1.)):
        def puls(mu, sigma):
            return xp.exp(-.5*((((u-mu+.5)%1.)-.5)/sigma)**2)
        p,w,h = puls(.865,.05), puls(.965,.054), puls(.55,.055)
        q = add(q,i,  r*(x[0]*p+x[1]*w+x[2]*h+x[3]))
        q = add(q,i+3,r*(x[4]*p+x[5]*w+x[6]*h))
        q = add(q,i+4,r*(x[7]*p+x[8]*w+x[9]*h))
        sl = slice(i,i+6)
        mult = 1.+r*xp.asarray(x[10:16])
        if hasattr(scale,'at'):
            scale = scale.at[sl].multiply(mult)
        else:
            scale[sl] *= mult
        q = add(q,i+1,xp.clip(-gain*xp.cos(2*xp.pi*(u-.76))*tilt,-.095,.095))
        j = qpos[7+i+5]
        q = add(q,i+5,-xp.sign(j)*xp.minimum(.09,brake*xp.maximum(0.,xp.abs(j)-threshold)))
    return q,scale
