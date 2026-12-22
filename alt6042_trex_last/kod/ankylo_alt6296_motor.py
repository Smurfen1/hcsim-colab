"""Speglad faskorrigering för Ankylosaurus vid rak gång 1 m/s, efter P0A, före klippning."""
import math
def korrigera(ctrl, fas_01, idx, x, tid, ramp=0.0, xp=math):
    """ctrl är en kopia av ctrl_oklippt. idx mappar aktuatornamn till index."""
    def satt(namn, varde):
        nonlocal ctrl
        i = idx['act_' + namn]
        mal = ctrl[i] + mix * (varde - ctrl[i])
        if hasattr(ctrl, 'at'):
            ctrl = ctrl.at[i].set(mal)
        else:
            ctrl[i] = mal

    def las(namn):
        return ctrl[idx['act_' + namn]]

    mix = 1.
    if ramp:
        u = xp.clip(tid / ramp, 0., 1.) if xp != math else min(1.,max(0.,tid/ramp))
        mix = u*u*(3.-2.*u)
    for sida, tecken in [('H',1),('V',-1)]:
        q = fas_01 if sida == 'H' else (fas_01 + .5) % 1.
        def puls(mu, sigma):
            return xp.exp(-.5 * ((((q - mu + .5) % 1.) - .5) / sigma)**2)
        lar = 'fram_lar_' + sida
        fot = 'fram_fot_' + sida
        skank = 'fram_skank_' + sida
        yaw = x[0]*las(lar+'_yaw') + tecken*(x[8]*puls(.96,.055)+x[9]*puls(.13,.06))
        yaw += tecken*(x[10]*puls(.045,.047)+x[11]*puls(.19,.063)+x[12]*puls(.35,.07))
        satt(lar+'_yaw', yaw)
        satt(lar+'_roll', x[1]*las(lar+'_roll') + tecken*(x[13]*puls(.97,.06)+x[14]*puls(.094,.057)+x[15]*puls(.23,.075)))
        satt(fot+'_roll', x[2]*las(fot+'_roll'))
        lp = las(lar+'_pitch') + (x[3]*puls(.92,.047)+x[4]*puls(.99,.04))
        satt(lar+'_pitch',lp+(x[16]*puls(.39,.06)+x[17]*puls(.12,.06)))
        satt(skank+'_pitch', las(skank+'_pitch') + x[5]*puls(.94,.06))
        fp = las(fot+'_pitch') + (x[6]*puls(.97,.08)+x[7]*puls(.35,.10))
        satt(fot+'_pitch',fp+(x[18]*puls(.415,.04)+x[19]*puls(.07,.08)))
        w = xp.exp(-.5*((q-x[23])/x[24])**2)
        for seg, delta in zip(('lar','skank','fot'),x[20:23]):
            led = 'bak_'+seg+'_'+sida+'_pitch'
            satt(led,las(led)+delta*w)
    return ctrl
