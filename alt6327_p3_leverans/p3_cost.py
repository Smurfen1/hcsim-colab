"""Kostnader i net_2 före softplus och multiplikation med dt."""
def extra(fas, vbar, speed, contact, zsub, xp):
    # Samma ordning som env._foot_site_ids, V och H.
    u = (fas + xp.asarray([0., .5])) % 1.
    landing = (u >= .85) | (u < .15)
    middle = (u >= .35) & (u < .45)
    weight = 1. + .50 * landing + .25 * middle
    excess = xp.where(contact, xp.maximum(0., speed - .105), 0.)
    # Mjuk övergång från kvadratisk till linjär kostnad, även utanför fasfönstren.
    hub = xp.where(excess < .04, 12.5*excess**2, excess - .02)
    tail = 16. * xp.max(weight*hub) + 8. * xp.sum(weight*hub) / xp.maximum(1, xp.sum(contact))
    # Maximalt sjunk per styrintervall, inga extra poäng för lyft fot.
    depth = xp.maximum(0., -zsub - .004)
    sink = 1100.*depth + 2500.*xp.maximum(0., depth-.003)
    # Symmetrisk, utan move_gate. Basens fartbelöning behålls.
    velocity = 24. * xp.maximum(0., xp.abs(vbar - 1.30) - .045)
    return velocity, tail, sink
