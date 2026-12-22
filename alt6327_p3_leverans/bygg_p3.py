"""Bygg en fristående kopia med P3-kostnad, loggning och valfri ny motor."""
from pathlib import Path
import hashlib, sys, shutil
here=Path(__file__).resolve().parent
src, dst=map(lambda x:Path(x).resolve(),sys.argv[1:3])
if dst.exists() or src in dst.parents:
    raise ValueError("Ange en ny katalog utanför originalet")
expected={
 'pilot_playground_alt3716.py':'e9e53b8cea9b1015bb3fd9637188815a71462a600364f9a61ab83bb72fe849ea',
 'colab_trana_alt5847_art.py':'52fe31dccec5dc6dec267b5b01a9aca820a5d78ceb6b68024502084c62e01cef',
 'trex_motor.py':'3f15133b3234323b12ccf291473f04b9bcccea121e6020ebc83d56eb2b5ed2d5',
 'alt4759_art_miljo.py':'6ccd165b7a133affb7e1e4e1ce6339eaffa4cbdcf1b58f61a428951624510ffe',
 'colab_trana_alt4890_trex_p0_omg2.py':'ccc0615d33f72f3058ec36a6ead6a22679467b8770869e0178dffb0884755d86'}
for fn,digest in expected.items():
    if hashlib.sha256((src/'kod'/fn).read_bytes()).hexdigest()!=digest:
        raise ValueError("Källversion avviker "+fn)
def change(t,old,new):
    if t.count(old)!=1: raise ValueError(old)
    return t.replace(old,new)
pilot='pilot_playground_alt3716.py'
trainer='colab_trana_alt5847_art.py'
p=(src/'kod'/pilot).read_text()
t=(src/'kod'/trainer).read_text()
p=change(p,'        obs = self._get_obs(data, info)\n        return mjx_env.State', '''        if getattr(self._config, "trex_p3", False):
            for name in ("velocity", "tail", "sink", "vbar", "target", "net", "z_violation"):
                metrics["p3_" + name] = jp.zeros(())
        obs = self._get_obs(data, info)
        return mjx_env.State''')
p=change(p,'        data = mjx_env.step(self._mjx_model, state.data, ctrl, self.n_substeps)', '''        use_p3 = bool(getattr(self._config, "trex_p3", False))
        if use_p3:
            def single_step(d, _):
                d = mjx.step(self._mjx_model, d.replace(ctrl=ctrl))
                z = jp.minimum(d.site_xpos[self._foot_site_ids, 2], d.site_xpos[self._foot_hal_ids, 2])
                return d, jp.min(z)
            data, depths = jax.lax.scan(single_step, state.data, (), self.n_substeps)
            zsub = jp.min(depths)
        else:
            data = mjx_env.step(self._mjx_model, state.data, ctrl, self.n_substeps)''')
p=change(p,'                    pos_sum = 5.0 * jp.logaddexp(0.0, net_2 / 5.0)', '''                    if use_p3:
                        import p3_cost
                        dv3, slip3, sink3 = p3_cost.extra(fas_01, vbar, foot_v_xy, C_kon_2, zsub, jp)
                        net_2 = net_2 - jp.where(rak, dv3 + slip3 + sink3, 0.)
                    pos_sum = 5.0 * jp.logaddexp(0.0, net_2 / 5.0)''')
p=change(p,'        metrics_ny = dict(state.metrics)', '''        metrics_ny = dict(state.metrics)
        if use_p3:
            for name, val in (("velocity", dv3), ("tail", slip3), ("sink", sink3),
                              ("target", 1.), ("vbar", vbar), ("net", net_2),
                              ("z_violation", (zsub < -.0081).astype(jp.float32))):
                metrics_ny["p3_" + name] = jp.where(rak, val, 0.)''')
t=change(t,'    env = am.Alt4759ArtEnv(','''    if "--p3-cost" in sys.argv:
        if not (getattr(cfg_train, "trex_d58_motor", False) and tvabent_glid_ledbroms
                and not ar_fyrbent and sim_dt == .002):
            raise ValueError("P3 kräver T. rex D58, 500 Hz, Steg 2 och tvabent-glid-ledbroms")
        cfg_train.trex_p3 = cfg_eval.trex_p3 = True
    env = am.Alt4759ArtEnv(''')
t=change(t,'        if rew >= best_rew[0]', '''        hist[-1]["diag"] = {k:float(v) for k,v in metrics.items()
            if k.startswith("eval/episode_p3_") or k in ("training/kl_mean", "training/v_loss",
                "training/policy_loss", "training/entropy_loss", "training/policy_dist_mean_std",
                "eval/episode_reward_std")}
        if rew >= best_rew[0]''')
t=change(t,'    if c_kand:', '''    # P3 rangordnas separat efter kontroll av alla spärrar.
    if c_kand and "--no-cbest" not in sys.argv:''')
for fn,txt in ((pilot,p),(trainer,t)):compile(txt,fn,'exec')
shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__'))
(dst/'kod'/pilot).write_text(p)
(dst/'kod'/trainer).write_text(t)
shutil.copy2(here/'p3_cost.py',dst/'kod')
if '--motor' in sys.argv:shutil.copy2(here/'trex_motor.py',dst/'kod')
