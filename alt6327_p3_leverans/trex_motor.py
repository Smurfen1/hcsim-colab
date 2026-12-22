"""Försök på T. rex D58, vid rak gång 1,30 m/s före P0-A."""
X = [0.009570505888545515, 0.009173367698613218, -0.022335988314760254, 0.003315200849041012, 0.027741936428198215, 0.009888647716196713, 0.007107581397134855, 0.013016651253578515, -0.057254907872306256, 0.041078438444103346, -0.016446677576461028, -0.028775677984489358, -0.3242323664777252, -0.023990704402568206, 0.1735962660293607, -0.15298626653263053]

def _p2a(q, scale, fas, tid, grav, qpos, xp, gain=1.5, brake=10.0, threshold=.055):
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

# Alt 6318 försök P3 på fryst snap_06. Radianer för fem leder per ben.
CENTRUM = [.80,.875,.94,.01,.095,.33,.41,.53,.585]
BREDD = [.056,.044,.04,.05,.058,.06,.048,.045,.04]
PULSER = [[-0.00011113689736807293, 0.00012647426864643963, -0.003496367075837789, 0.0026633203827473163, -0.006189551767060834, -0.004101281115328722, -0.0051467961797381015, -0.001988860643408348, 0.007436342135031001],
          [-0.001053396482032279, -0.008605197096563601, 0.006355620714274536, -0.01736346182348229, 0.007646199448615538, -0.002549556554935192, 0.0033376266526171493, 0.023960974776902223, -0.016302052726338816],
          [0.01392451889855434, 0.00011550238371669025, 0.014289487614533594, -0.006368906588472118, -0.013737583204637839, 0.01608447596390598, -0.02158397195269724, -0.00763242655345525, 0.00731114122948999],
          [0.0020481174629601484, 0.0013622169097194652, -0.0007119308939489976, -0.0028475906327648025, 0.0037777992878512278, -0.00036463412828734756, -0.002956722408624932, 0.004936763700818822, 0.0002238883494561469],
          [-0.0004791121674165117, -0.002052320457443408, 0.00024378292920027405, 0.0012339774341006162, -0.0057404923790260924, -0.0014118489962440391, 0.002220341511809259, 0.0014339310697675995, 0.00022624062637710486]]
SKALA = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
LUTNING = [1.1130993535490112, -0.7843173997240958, -0.4900573747717038, 1.0473797911651694, 0.3960260791940294, 0.44372415410358534, 0.7009668977244492, -0.10329827960646504, 0.07703932630933975]

def korrigera(q, scale, fas, tid, grav, qpos, xp, gain=1.5, brake=10., threshold=.055):
    """Samma indata som P2a. Bäckenroll och gångfas styr korrigeringen."""
    q, scale = _p2a(q, scale, fas, tid, grav, qpos, xp, gain, brake, threshold)
    t = xp.clip(tid / .4, 0., 1.)
    r = t*t*(3.-2.*t)
    u = xp.sign(grav[1]) * xp.clip(xp.abs(grav[1])-.032, 0., .075)
    x = LUTNING
    for i, z, sign in ((6,fas,1.), (0,(fas+.5)%1.,-1.)):
        dist = ((z-xp.asarray(CENTRUM)+.5)%1.-.5)/xp.asarray(BREDD)
        a = r*(xp.asarray(PULSER) @ xp.exp(-.5*dist**2))
        c = xp.cos(2*xp.pi*(z-.76))
        s = xp.sin(2*xp.pi*(z-.76))
        def justera(j, dv):
            if hasattr(q, 'at'):
                return q.at[i+j].add(dv)
            q[i+j] += dv
            return q
        q = justera(0,a[0])
        q = justera(3,a[1])
        q = justera(4,a[2])
        q = justera(1,sign*a[3])
        q = justera(5,sign*a[4])
        q = justera(1,xp.clip(u*(x[0]+x[1]*c+x[2]*s),-.065,.065))
        q = justera(5,xp.clip(u*(x[3]+x[4]*c+x[5]*s),-.055,.055))
        q = justera(3,xp.clip(u*sign*(x[6]+x[7]*c+x[8]*s),-.04,.04))
        mult = 1.+r*xp.asarray(SKALA)
        if hasattr(scale, 'at'):
            scale = scale.at[i:i+6].multiply(mult)
        else:
            scale[i:i+6] *= mult
    return q,scale
