#!/usr/bin/env python3
"""Alt 6366 (Rorelser): Fullständig 500 Hz Warp-vs-CPU slutverifiering för fryst
T. rex Arm D snap_04 (`trex_d58_sd3_p01_solref006_j20_zfix_v2`) enligt Astra 6.3 Omgång 11 Del 2:
1. ENDA fysikförloppet i GPU Warp (`10 x 20 s = 100 000` delsteg, 0 dubbla fysikförlopp).
2. Verkligen parade 200-stegs A/B-prov (alla 5 armar kör fulla 200 kontrollsteg x 10 delsteg = 2 000 delsteg):
   - env.step (warmstart PÅ) vs scan_10 (warmstart PÅ)
   - env.step (warmstart AV, via hook i env.step) vs scan_10 (warmstart AV)
   - scan_10 (warmstart AV) vs unroll_10 (warmstart AV)
   - scan_10 (warmstart PÅ) vs unroll_10 (warmstart PÅ)
   - scan_10 (warmstart PÅ) vs scan_10 (warmstart AV)
   Varje enskilt fysikdelsteg 0..9 jämförs för exakt första avvikande (steg, delsteg),
   qvel-skillnad, warmstart-norm och verkliga aktiva kontaktpar (geom-id + geom-namn).
3. Separata, oavrundade maxima oberoende för trans_mm, rot_grad och led_max_rad i samtliga A/B-armar
   och över samtliga 1 000 steg i både öppen- och sluten-slinga CPU-paritet.
4. Förlåsta acceptansgränser i slutspärrarna för både huvudprov, alla A/B-armar och öppen/sluten CPU-paritet!
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import pathlib
import pickle
import subprocess
import sys
import tarfile
import tempfile
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

REPO_DIR = pathlib.Path(__file__).resolve().parent.parent
D04_SHA256 = "468c58fa56b671dbb6254d1a5eb3c032e0736bc31820dfcf07d24925e80f4cdb"
REF_SHA256 = "8a0e98d23bf196b1ed8fa7afbd9e8fb4c80101e4d5d0d11e5a220d433aaea9b2"
FROZEN_COMMIT = "9b6ceb9"

# ==============================================================================
# FÖRLÅSTA ACCEPTANSGRÄNSER (fastställda före körning enligt Astra Omgång 11)
# ==============================================================================
GRANS_WARP_V_LO = 1.25
GRANS_WARP_V_HI = 1.36
GRANS_WARP_P90_MAX = 0.090
GRANS_WARP_Z500_MM = -8.1
GRANS_INF_PARITET = 1e-5
GRANS_PARITET_V_DIFF = 0.03
GRANS_PARITET_P90_MAX = 0.090

# A/B 200-stegs gränser (förlåsta före Alt 6376-körning; oberoende max över alla 200 steg x 10 delsteg = 2 000 delsteg)
# Warm AV: empirisk Warp 4.1-gränskontaktsvans (nacon 2 vs 4 vid steg 117 gav 0.0958 mm / 0.0059° / 0.0012 rad) -> låst före körning till 0.15 mm / 0.015° / 0.002 rad
GRANS_AB_WARM_AV_TRANS_MM = 0.15
GRANS_AB_WARM_AV_ROT_GRAD = 0.015
GRANS_AB_WARM_AV_LED_RAD = 2.0e-3

GRANS_AB_WARM_PA_TRANS_MM = 0.50
GRANS_AB_WARM_PA_ROT_GRAD = 0.05
GRANS_AB_WARM_PA_LED_RAD = 2e-3

GRANS_AB_WARM_PA_VS_AV_TRANS_MM = 1.00
GRANS_AB_WARM_PA_VS_AV_ROT_GRAD = 0.10
GRANS_AB_WARM_PA_VS_AV_LED_RAD = 5e-3

# Öppen- & sluten-slinga CPU-paritetsgränser (separata komponenter, oavrundade)
GRANS_PARITET_STEG1_TRANS_MM = 0.05
GRANS_PARITET_STEG1_ROT_GRAD = 0.005
GRANS_PARITET_STEG1_LED_RAD = 1e-4

GRANS_PARITET_STEG100_TRANS_MM = 15.0
GRANS_PARITET_STEG100_ROT_GRAD = 0.50
GRANS_PARITET_STEG100_LED_RAD = 0.01

GRANS_PARITET_20S_TRANS_MM = 250.0
GRANS_PARITET_20S_ROT_GRAD = 1.00
GRANS_PARITET_20S_LED_RAD = 0.02


def _separerade_fel_raw(q_a: np.ndarray, q_b: np.ndarray, led_namn: list[str]) -> dict:
    """Beräknar oavrundade separerade fel mellan två qpos-vektorer."""
    trans_mm = float(np.linalg.norm(q_a[:3] - q_b[:3]) * 1000.0)
    qa_n = q_a[3:7] / max(1e-12, float(np.linalg.norm(q_a[3:7])))
    qb_n = q_b[3:7] / max(1e-12, float(np.linalg.norm(q_b[3:7])))
    dot_q = float(np.clip(abs(np.dot(qa_n, qb_n)), 0.0, 1.0))
    rot_grad = float(math.degrees(2.0 * math.acos(dot_q)))
    led_diff = np.abs(q_a[7:] - q_b[7:])
    worst_i = int(np.argmax(led_diff))
    return {
        "trans_mm": trans_mm,
        "rot_grad": rot_grad,
        "led_max_rad": float(led_diff[worst_i]),
        "varsta_led": led_namn[worst_i] if worst_i < len(led_namn) else f"led_{worst_i}",
    }


class _MaxSparare:
    """Håller tre helt oberoende oavrundade maxvärden (trans_mm, rot_grad, led_max_rad)."""

    def __init__(self) -> None:
        self.trans_mm: float = -1.0
        self.trans_steg: int = -1
        self.trans_delsteg: int = -1
        self.rot_grad: float = -1.0
        self.rot_steg: int = -1
        self.rot_delsteg: int = -1
        self.led_max_rad: float = -1.0
        self.led_steg: int = -1
        self.led_delsteg: int = -1
        self.led_namn: str = ""

    def uppdatera(self, fel: dict, steg: int, delsteg: int) -> None:
        if fel["trans_mm"] > self.trans_mm:
            self.trans_mm = fel["trans_mm"]
            self.trans_steg = steg
            self.trans_delsteg = delsteg
        if fel["rot_grad"] > self.rot_grad:
            self.rot_grad = fel["rot_grad"]
            self.rot_steg = steg
            self.rot_delsteg = delsteg
        if fel["led_max_rad"] > self.led_max_rad:
            self.led_max_rad = fel["led_max_rad"]
            self.led_steg = steg
            self.led_delsteg = delsteg
            self.led_namn = fel["varsta_led"]

    def till_dict(self) -> dict:
        return {
            "max_trans_mm": self.trans_mm,
            "max_trans_vid": {"steg": self.trans_steg, "delsteg": self.trans_delsteg},
            "max_rot_grad": self.rot_grad,
            "max_rot_vid": {"steg": self.rot_steg, "delsteg": self.rot_delsteg},
            "max_led_max_rad": self.led_max_rad,
            "max_led_vid": {"steg": self.led_steg, "delsteg": self.led_delsteg, "varsta_led": self.led_namn},
        }


def _extrakt_warp_kontakt_sub(d, max_k: int = 64):
    """Extraherar (nacon, geom[max_k, 2], dist[max_k]) direkt inne i JAX/Warp-scan för varje delsteg 0..9."""
    impl = getattr(d, "_impl", None)
    if impl is None:
        return jp.int32(-1), jp.full((max_k, 2), -1, dtype=jp.int32), jp.zeros((max_k,), dtype=jp.float32)
    nacon = getattr(impl, "nacon", None)
    if nacon is None:
        nacon = getattr(impl, "ncon", None)
    nacon_s = jp.reshape(nacon, (-1,))[0].astype(jp.int32) if nacon is not None else jp.int32(-1)
    # Stöd både platta `contact__geom`/`contact__dist` (mjx-warp 4.1) och nästlade `contact.geom`/`contact.dist`
    g_arr = getattr(impl, "contact__geom", None)
    d_arr = getattr(impl, "contact__dist", None)
    if g_arr is None:
        con = getattr(impl, "contact", None)
        if con is not None:
            g_arr = getattr(con, "geom", None)
            d_arr = getattr(con, "dist", None)
    if g_arr is None:
        return nacon_s, jp.full((max_k, 2), -1, dtype=jp.int32), jp.full((max_k,), jp.nan, dtype=jp.float32)
    g_all = jp.reshape(g_arr, (-1, 2)).astype(jp.int32)
    d_all = jp.reshape(d_arr, (-1,)).astype(jp.float32) if d_arr is not None else jp.full((g_all.shape[0],), jp.nan, dtype=jp.float32)
    g_flat = g_all[:max_k]
    d_flat = d_all[:max_k]
    return nacon_s, g_flat, d_flat


def _kontaktpar_vid_tillstand(
    mj_model: mujoco.MjModel,
    qpos: np.ndarray,
    qvel: np.ndarray,
    warp_sub: tuple[int, np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Läser ut verkliga aktiva kontaktpar (geom-id + geom-namn + avstånd i mm) på både CPU och Warp."""
    d_tmp = mujoco.MjData(mj_model)
    d_tmp.qpos[:] = qpos
    d_tmp.qvel[:] = qvel
    mujoco.mj_forward(mj_model, d_tmp)
    cpu_par = []
    for ci in range(int(d_tmp.ncon)):
        c = d_tmp.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        n1 = mj_model.geom(g1).name or f"geom_{g1}"
        n2 = mj_model.geom(g2).name or f"geom_{g2}"
        cpu_par.append({
            "g1_id": g1, "g1_namn": n1,
            "g2_id": g2, "g2_namn": n2,
            "dist_mm": float(c.dist) * 1000.0,
        })

    warp_info = {"nacon": -1, "par": []}
    if warp_sub is not None:
        nacon, g_flat, d_flat = warp_sub
        nacon_i = int(nacon)
        warp_info["nacon"] = nacon_i
        assert 0 <= nacon_i <= int(g_flat.shape[0]), (
            f"Warp nacon={nacon_i} utanför extraherad buffertkapacitet {int(g_flat.shape[0])} — beskärning ej tillåten!"
        )
        for ci in range(nacon_i):
            g1, g2 = int(g_flat[ci, 0]), int(g_flat[ci, 1])
            dist_mm = float(d_flat[ci]) * 1000.0
            assert 0 <= g1 < mj_model.ngeom and 0 <= g2 < mj_model.ngeom, f"Ogiltigt Warp geom-id ({g1}, {g2}) i kontakt {ci}/{nacon_i}"
            assert math.isfinite(dist_mm), f"Icke-ändligt Warp-kontaktavstånd {dist_mm} i kontakt {ci}/{nacon_i}"
            n1 = mj_model.geom(g1).name or f"geom_{g1}"
            n2 = mj_model.geom(g2).name or f"geom_{g2}"
            warp_info["par"].append({
                "g1_id": g1, "g1_namn": n1,
                "g2_id": g2, "g2_namn": n2,
                "dist_mm": dist_mm,
            })
    return {"cpu_ncon": len(cpu_par), "cpu_kontaktpar": cpu_par, "warp": warp_info}


def _bygg_fryst_v2(tmp: pathlib.Path):
    frozen_src = tmp / "src_frozen"
    frozen_src.mkdir()
    tar_p = tmp / "frozen_alt6042.tar"
    subprocess.run(
        ["git", "-C", str(REPO_DIR), "archive", "--format=tar", "-o", str(tar_p), FROZEN_COMMIT, "alt6042_trex_last"],
        check=True,
    )
    with tarfile.open(tar_p, "r") as tf:
        tf.extractall(frozen_src)
    subprocess.run(
        [sys.executable, str(REPO_DIR / "alt6327_p3_leverans/bygg_p3.py"), str(frozen_src / "alt6042_trex_last"), str(tmp / "pkg"), "--motor"],
        check=True,
    )
    subprocess.run([sys.executable, str(REPO_DIR / "alt6339_trex_p01_warp/build_p01.py"), str(tmp / "pkg"), str(tmp / "pkg_p01")], check=True)
    subprocess.run([sys.executable, str(REPO_DIR / "alt6339_trex_p01_warp/build_reset.py"), str(tmp / "pkg_p01"), str(tmp / "pkg_j20")], check=True)
    subprocess.run([sys.executable, str(REPO_DIR / "alt6350_trex_v2_warp/build_start_v2.py"), str(tmp / "pkg_j20"), str(tmp / "pkg_v2")], check=True)
    pkg_v2 = tmp / "pkg_v2"
    sys.path.insert(0, str(pkg_v2 / "kod"))

    import alt4759_art_miljo as am
    import colab_trana_alt4890_trex_p0_omg2 as b2
    import pilot_playground_alt3716 as pp
    import trex_motor as tm
    assert pathlib.Path(tm.__file__).resolve() == (pkg_v2 / "kod" / "trex_motor.py").resolve()

    spec = json.loads((pkg_v2 / "spec_alt6042_trex.json").read_text(encoding="utf-8"))["Tyrannosaurus_rex"]
    art_dir = pkg_v2 / "arter" / "Tyrannosaurus_rex"
    map_doc = json.loads((art_dir / "Tyrannosaurus_rex_mappning.json").read_text(encoding="utf-8"))
    map_doc["xml"] = str(art_dir / "Tyrannosaurus_rex_alt5847_p0.xml")
    ref_p = art_dir / "Tyrannosaurus_rex_ref_ga_130_alt6303_kandidat.npz"
    assert hashlib.sha256(ref_p.read_bytes()).hexdigest() == REF_SHA256

    cfg = am.make_alt4759_art_config(
        ar_fyrbent=False, v_min=spec["v_min"], v_max=spec["v_max"], sim_dt=float(spec["sim_dt"]),
        ctrl_dt=0.02, wz_max=0.35, cmd_v_norm=spec["cmd_v_norm"], aktivera_knuff=False,
        v_rask_cmd=spec["v_rask"], mjx_impl="warp", naconmax=32768, njmax=180,
        tvabent_glid_ledbroms=True, alt6058_rak_andel=0.75, rak_v_mal=1.30,
        kake_marginal_rad=0.012, yaw_lar_kp=0.20, yaw_lar_kd=0.03, yaw_lar_cos=0.030,
        hals_lyft_rad=-0.040, bevara_xml_forcerange=True,
    )
    cfg.trex_d58_motor = True
    env = am.Alt4759ArtEnv(map_doc, cfg, ref_ga_path=str(ref_p), anvand_ref_residual=True)
    return env, spec, pp, b2, tm


def _bygg_policy(env, b2, pkl_path: pathlib.Path):
    assert hashlib.sha256(pkl_path.read_bytes()).hexdigest() == D04_SHA256
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    params = pickle.load(open(pkl_path, "rb"))
    o_perm, o_sign, a_perm, a_sign = b2.bygg_obs_spegel_karta(env)
    net = b2.make_symmetric_ppo_networks(
        observation_size=int(env.observation_size),
        action_size=int(env.action_size),
        preprocess_observations_fn=running_statistics.normalize,
        o_perm=o_perm, o_sign=o_sign, a_perm=a_perm, a_sign=a_sign,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )
    p_inf = (params[0], params[1]) if isinstance(params, (tuple, list)) and len(params) >= 2 else params
    make_inf = ppo_networks.make_inference_fn(net)
    inf_jit = jax.jit(make_inf(p_inf, deterministic=True))

    norm_p = params[0]
    pol_p = params[1]["params"] if "params" in params[1] else params[1]
    mean = np.asarray(norm_p.mean, dtype=np.float32)
    std = np.asarray(norm_p.std, dtype=np.float32)
    lager = []
    idx = 0
    while f"hidden_{idx}" in pol_p:
        d = pol_p[f"hidden_{idx}"]
        lager.append((np.asarray(d["kernel"], dtype=np.float32), np.asarray(d["bias"], dtype=np.float32)))
        idx += 1

    def inf_np(o_np: np.ndarray) -> np.ndarray:
        def raw(x):
            y = (x.astype(np.float32) - mean) / std
            for w, b in lager[:-1]:
                z = y @ w + b
                y = z / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
            return (y @ lager[-1][0] + lager[-1][1])[:47]
        o = np.asarray(o_np, dtype=np.float32)
        a1 = raw(o)
        a2 = raw(o[o_perm] * o_sign.astype(np.float32))
        return np.tanh(0.5 * (a1 + a2[a_perm] * a_sign.astype(np.float32)))

    return inf_jit, inf_np


def _hamta_forsta_rak_start(env, reset_jit, fro_bas: int):
    seed_i = 0
    while True:
        rng = jax.random.PRNGKey(fro_bas + seed_i)
        fro = fro_bas + seed_i
        seed_i += 1
        st = reset_jit(rng)
        cmd0 = np.asarray(st.info["command"], dtype=np.float64)
        if abs(cmd0[0] - 1.30) <= 1e-3 and abs(cmd0[2]) <= 1e-4:
            info = dict(st.info)
            info["command"] = jp.array([1.30, 0.0, 0.0], dtype=jp.float32)
            info["cmd_dur"] = jp.int32(999999)
            st = st.replace(info=info)
            st = st.replace(obs=env._get_obs(st.data, st.info))
            return fro, st


def kor_ab_warmstart_diagnos_200(env, inf_jit, st0, fro: int, led_namn: list[str], n_steps: int = 200) -> dict:
    """Kontrollerat 200-stegs A/B-prov över ALLA 5 armar och ALLA 10 delsteg (2 000 delsteg per arm):
    1) env.step (warmstart PÅ, produktionsväg + hooked delsteg) vs scan_10 (warmstart PÅ)
    2) env.step (warmstart AV, hooked inuti env.step) vs scan_10 (warmstart AV)
    3) scan_10 (warmstart AV) vs unroll_10 (warmstart AV)
    4) scan_10 (warmstart PÅ) vs unroll_10 (warmstart PÅ)
    5) scan_10 (warmstart PÅ) vs scan_10 (warmstart AV) (1-stegs warmstart-effekt)
    Loggar exakt första avvikande (steg, delsteg) + verkliga kontaktpar (CPU & Warp geom-namn)."""
    from mujoco_playground._src import mjx_env as _mjx_env
    orig_mjx_step = _mjx_env.step
    n_sub = int(env.n_substeps)
    assert n_sub == 10
    mj_model = env.mj_model

    step_env_orig_jit = jax.jit(env.step)

    def _bygg_hooked_env_step(clear_warmstart: bool):
        def _fn(st, act):
            fanga = {}

            def _hooked_step(model, data, ctrl, n_substeps=1):
                def sub_body(d, _):
                    if clear_warmstart:
                        d = d.replace(qacc_warmstart=jp.zeros_like(d.qacc_warmstart))
                    d2 = mjx.step(model, d.replace(ctrl=ctrl))
                    return d2, (d2.qpos, d2.qvel, d2.qacc_warmstart)
                d_end, traces = jax.lax.scan(sub_body, data, (), n_substeps)
                fanga["traces"] = traces
                return d_end

            _mjx_env.step = _hooked_step
            try:
                st_ny = env.step(st, act)
            finally:
                _mjx_env.step = orig_mjx_step
            return st_ny, fanga["traces"]

        return jax.jit(_fn)

    step_env_hook_on = _bygg_hooked_env_step(False)
    step_env_hook_off = _bygg_hooked_env_step(True)

    @functools.partial(jax.jit, static_argnums=(2,))
    def scan_10(data_in, ctrl, clear_warmstart: bool):
        def body(d, _):
            if clear_warmstart:
                d = d.replace(qacc_warmstart=jp.zeros_like(d.qacc_warmstart))
            d2 = mjx.step(env._mjx_model, d.replace(ctrl=ctrl))
            nc, cg, cd = _extrakt_warp_kontakt_sub(d2, 64)
            return d2, (d2.qpos, d2.qvel, d2.qacc_warmstart, nc, cg, cd)
        d_end, traces = jax.lax.scan(body, data_in, (), n_sub)
        return d_end, traces

    @functools.partial(jax.jit, static_argnums=(2,))
    def unroll_10(data_in, ctrl, clear_warmstart: bool):
        d = data_in
        qps, qvs, qws = [], [], []
        for _ in range(n_sub):
            if clear_warmstart:
                d = d.replace(qacc_warmstart=jp.zeros_like(d.qacc_warmstart))
            d = mjx.step(env._mjx_model, d.replace(ctrl=ctrl))
            qps.append(d.qpos)
            qvs.append(d.qvel)
            qws.append(d.qacc_warmstart)
        return d, (jp.stack(qps, axis=0), jp.stack(qvs, axis=0), jp.stack(qws, axis=0))

    max_env_orig_vs_scan_on = _MaxSparare()
    max_env_hook_vs_scan_on = _MaxSparare()
    max_env_hook_vs_scan_off = _MaxSparare()
    max_scan_vs_unroll_off = _MaxSparare()
    max_scan_vs_unroll_on = _MaxSparare()
    max_warm_on_vs_off = _MaxSparare()
    max_scan_off_rep1_vs_rep2 = _MaxSparare()

    forsta_avv_env_on = None
    forsta_avv_env_off = None
    forsta_avv_scan_vs_unroll_on = None
    forsta_avv_warm_on_vs_off = None
    rep_max_trans_kontakter = None
    rep_max_led_kontakter = None
    rep_best_trans = -1.0
    rep_best_led = -1.0

    def _ar_avv(fel: dict) -> bool:
        return fel["trans_mm"] > 0.01 or fel["rot_grad"] > 0.01 or fel["led_max_rad"] > 1e-4

    st = st0
    for s in range(n_steps):
        act, _ = inf_jit(st.obs, jax.random.PRNGKey(0))
        st_orig = step_env_orig_jit(st, act)
        ctrl = st_orig.data.ctrl

        st_hon, (qp_hon, qv_hon, qw_hon) = step_env_hook_on(st, act)
        st_hoff, (qp_hoff, qv_hoff, qw_hoff) = step_env_hook_off(st, act)
        d_sc_on, (qp_scon, qv_scon, qw_scon, nc_scon, cg_scon, cd_scon) = scan_10(st.data, ctrl, False)
        d_sc_off, (qp_scoff, qv_scoff, qw_scoff, nc_scoff, cg_scoff, cd_scoff) = scan_10(st.data, ctrl, True)
        d_sc_off2, (qp_scoff2, qv_scoff2, _, nc_scoff2, cg_scoff2, cd_scoff2) = scan_10(st.data, ctrl, True)
        d_un_on, (qp_unon, qv_unon, qw_unon) = unroll_10(st.data, ctrl, False)
        d_un_off, (qp_unoff, qv_unoff, qw_unoff) = unroll_10(st.data, ctrl, True)

        # Slutdelsteg 9: o-hookad env.step (warm PÅ) vs scan_10 (warm PÅ)
        qa_orig = np.asarray(st_orig.data.qpos, dtype=np.float64)
        qb_scon9 = np.asarray(d_sc_on.qpos, dtype=np.float64)
        fel_orig = _separerade_fel_raw(qa_orig, qb_scon9, led_namn)
        max_env_orig_vs_scan_on.uppdatera(fel_orig, s, n_sub - 1)

        # Konvertera 10 delsteg till numpy en gång
        qp_hon_np = np.asarray(qp_hon, dtype=np.float64)
        qv_hon_np = np.asarray(qv_hon, dtype=np.float64)
        qp_hoff_np = np.asarray(qp_hoff, dtype=np.float64)
        qp_scon_np = np.asarray(qp_scon, dtype=np.float64)
        qv_scon_np = np.asarray(qv_scon, dtype=np.float64)
        qw_scon_np = np.asarray(qw_scon, dtype=np.float64)
        nc_scon_np = np.asarray(nc_scon, dtype=np.int32)
        cg_scon_np = np.asarray(cg_scon, dtype=np.int32)
        cd_scon_np = np.asarray(cd_scon, dtype=np.float64)
        qp_scoff_np = np.asarray(qp_scoff, dtype=np.float64)
        qv_scoff_np = np.asarray(qv_scoff, dtype=np.float64)
        nc_scoff_np = np.asarray(nc_scoff, dtype=np.int32)
        cg_scoff_np = np.asarray(cg_scoff, dtype=np.int32)
        cd_scoff_np = np.asarray(cd_scoff, dtype=np.float64)
        qp_scoff2_np = np.asarray(qp_scoff2, dtype=np.float64)
        qv_scoff2_np = np.asarray(qv_scoff2, dtype=np.float64)
        nc_scoff2_np = np.asarray(nc_scoff2, dtype=np.int32)
        cg_scoff2_np = np.asarray(cg_scoff2, dtype=np.int32)
        cd_scoff2_np = np.asarray(cd_scoff2, dtype=np.float64)
        qp_unon_np = np.asarray(qp_unon, dtype=np.float64)
        qv_unon_np = np.asarray(qv_unon, dtype=np.float64)
        qp_unoff_np = np.asarray(qp_unoff, dtype=np.float64)

        ws_in_l2 = float(np.linalg.norm(np.asarray(st.data.qacc_warmstart, dtype=np.float64)))

        for sub in range(n_sub):
            wsub_on = (int(nc_scon_np[sub]), cg_scon_np[sub], cd_scon_np[sub])
            wsub_off = (int(nc_scoff_np[sub]), cg_scoff_np[sub], cd_scoff_np[sub])
            wsub_off2 = (int(nc_scoff2_np[sub]), cg_scoff2_np[sub], cd_scoff2_np[sub])
            for w_et, (w_nc, w_cg, w_cd) in (("on", wsub_on), ("off1", wsub_off), ("off2", wsub_off2)):
                assert 0 <= w_nc <= int(w_cg.shape[0]), (
                    f"Ogiltig eller beskuren Warp nacon={w_nc} (buffert={int(w_cg.shape[0])}) vid steg={s} delsteg={sub} ({w_et})"
                )
                for ci in range(w_nc):
                    g1, g2 = int(w_cg[ci, 0]), int(w_cg[ci, 1])
                    assert 0 <= g1 < mj_model.ngeom and 0 <= g2 < mj_model.ngeom, (
                        f"Ogiltigt Warp geom-id ({g1}, {g2}) i par {ci}/{w_nc} vid steg={s} delsteg={sub} ({w_et})"
                    )
                    assert math.isfinite(float(w_cd[ci])), (
                        f"Icke-ändligt Warp-avstånd i par {ci}/{w_nc} vid steg={s} delsteg={sub} ({w_et})"
                    )

            f_hon = _separerade_fel_raw(qp_hon_np[sub], qp_scon_np[sub], led_namn)
            f_hoff = _separerade_fel_raw(qp_hoff_np[sub], qp_scoff_np[sub], led_namn)
            f_su_off = _separerade_fel_raw(qp_scoff_np[sub], qp_unoff_np[sub], led_namn)
            f_su_on = _separerade_fel_raw(qp_scon_np[sub], qp_unon_np[sub], led_namn)
            f_w_diff = _separerade_fel_raw(qp_scon_np[sub], qp_scoff_np[sub], led_namn)
            f_rep = _separerade_fel_raw(qp_scoff_np[sub], qp_scoff2_np[sub], led_namn)

            max_env_hook_vs_scan_on.uppdatera(f_hon, s, sub)
            max_env_hook_vs_scan_off.uppdatera(f_hoff, s, sub)
            max_scan_vs_unroll_off.uppdatera(f_su_off, s, sub)
            max_scan_vs_unroll_on.uppdatera(f_su_on, s, sub)
            max_warm_on_vs_off.uppdatera(f_w_diff, s, sub)
            max_scan_off_rep1_vs_rep2.uppdatera(f_rep, s, sub)

            if f_rep["trans_mm"] > rep_best_trans:
                rep_best_trans = f_rep["trans_mm"]
                rep_max_trans_kontakter = {
                    "fro": fro, "steg": s, "delsteg": sub, **f_rep,
                    "qvel_max_diff": float(np.max(np.abs(qv_scoff_np[sub] - qv_scoff2_np[sub]))),
                    "kontakter_rep1": _kontaktpar_vid_tillstand(mj_model, qp_scoff_np[sub], qv_scoff_np[sub], wsub_off),
                    "kontakter_rep2": _kontaktpar_vid_tillstand(mj_model, qp_scoff2_np[sub], qv_scoff2_np[sub], wsub_off2),
                }
            if f_rep["led_max_rad"] > rep_best_led:
                rep_best_led = f_rep["led_max_rad"]
                rep_max_led_kontakter = {
                    "fro": fro, "steg": s, "delsteg": sub, **f_rep,
                    "qvel_max_diff": float(np.max(np.abs(qv_scoff_np[sub] - qv_scoff2_np[sub]))),
                    "kontakter_rep1": _kontaktpar_vid_tillstand(mj_model, qp_scoff_np[sub], qv_scoff_np[sub], wsub_off),
                    "kontakter_rep2": _kontaktpar_vid_tillstand(mj_model, qp_scoff2_np[sub], qv_scoff2_np[sub], wsub_off2),
                }

            if forsta_avv_env_off is None and _ar_avv(f_hoff):
                forsta_avv_env_off = {
                    "fro": fro, "steg": s, "delsteg": sub, **f_hoff,
                    "qvel_max_diff": float(np.max(np.abs(np.asarray(qv_hoff[sub], dtype=np.float64) - qv_scoff_np[sub]))),
                    "rep1_vs_rep2_samma_delsteg": f_rep,
                    "kontakter": _kontaktpar_vid_tillstand(mj_model, qp_scoff_np[sub], qv_scoff_np[sub], wsub_off),
                }

            if forsta_avv_scan_vs_unroll_on is None and _ar_avv(f_su_on):
                forsta_avv_scan_vs_unroll_on = {
                    "fro": fro, "steg": s, "delsteg": sub, **f_su_on,
                    "qvel_max_diff": float(np.max(np.abs(qv_scon_np[sub] - qv_unon_np[sub]))),
                    "warmstart_l2_in": ws_in_l2,
                    "warmstart_l2_delsteg": float(np.linalg.norm(qw_scon_np[sub])),
                    "kontakter": _kontaktpar_vid_tillstand(mj_model, qp_scon_np[sub], qv_scon_np[sub], wsub_on),
                }
            if forsta_avv_warm_on_vs_off is None and _ar_avv(f_w_diff):
                forsta_avv_warm_on_vs_off = {
                    "fro": fro, "steg": s, "delsteg": sub, **f_w_diff,
                    "qvel_max_diff": float(np.max(np.abs(qv_scon_np[sub] - qv_scoff_np[sub]))),
                    "warmstart_l2_in": ws_in_l2,
                    "warmstart_l2_delsteg": float(np.linalg.norm(qw_scon_np[sub])),
                    "kontakter": _kontaktpar_vid_tillstand(mj_model, qp_scon_np[sub], qv_scon_np[sub], wsub_on),
                }

        if forsta_avv_env_on is None and _ar_avv(fel_orig):
            delsteg_profil = []
            forsta_sub_detalj = None
            for sub in range(n_sub):
                wsub_on = (int(nc_scon_np[sub]), cg_scon_np[sub], cd_scon_np[sub])
                f_sub_h = _separerade_fel_raw(qp_hon_np[sub], qp_scon_np[sub], led_namn)
                f_sub_u = _separerade_fel_raw(qp_unon_np[sub], qp_scon_np[sub], led_namn)
                f_sub_w = _separerade_fel_raw(qp_scon_np[sub], qp_scoff_np[sub], led_namn)
                post = {
                    "delsteg": sub,
                    "hook_vs_scan": f_sub_h,
                    "unroll_vs_scan": f_sub_u,
                    "warm_on_vs_off": f_sub_w,
                    "warmstart_l2_delsteg": float(np.linalg.norm(qw_scon_np[sub])),
                }
                if _ar_avv(f_sub_h) or _ar_avv(f_sub_u) or _ar_avv(f_sub_w) or sub in (0, n_sub - 1):
                    post["kontakter"] = _kontaktpar_vid_tillstand(
                        mj_model, qp_scon_np[sub], qv_scon_np[sub], wsub_on
                    )
                delsteg_profil.append(post)
                if forsta_sub_detalj is None and (_ar_avv(f_sub_h) or _ar_avv(f_sub_u)):
                    forsta_sub_detalj = post
            wsub_on9 = (int(nc_scon_np[n_sub - 1]), cg_scon_np[n_sub - 1], cd_scon_np[n_sub - 1])
            forsta_avv_env_on = {
                "fro": fro, "steg": s, "delsteg_slut": n_sub - 1, **fel_orig,
                "qvel_max_diff": float(np.max(np.abs(np.asarray(st_orig.data.qvel, dtype=np.float64) - np.asarray(d_sc_on.qvel, dtype=np.float64)))),
                "warmstart_l2_in": ws_in_l2,
                "warmstart_l2_end": float(np.linalg.norm(np.asarray(d_sc_on.qacc_warmstart, dtype=np.float64))),
                "kontakter_vid_slutdelsteg": _kontaktpar_vid_tillstand(mj_model, qb_scon9, np.asarray(d_sc_on.qvel, dtype=np.float64), wsub_on9),
                "forsta_avvikande_delsteg_pa_steget": forsta_sub_detalj,
                "delsteg_profil_0_9": delsteg_profil,
            }

        st = st_orig

    return {
        "n_steps_ab": n_steps,
        "n_substeps_per_step": n_sub,
        "delsteg_per_arm": n_steps * n_sub,
        "env_step_orig_vs_scan_warm_pa_max": max_env_orig_vs_scan_on.till_dict(),
        "env_step_hook_vs_scan_warm_pa_max": max_env_hook_vs_scan_on.till_dict(),
        "env_step_hook_vs_scan_warm_av_max": max_env_hook_vs_scan_off.till_dict(),
        "scan_vs_unroll_warm_av_max": max_scan_vs_unroll_off.till_dict(),
        "scan_vs_unroll_warm_pa_max": max_scan_vs_unroll_on.till_dict(),
        "warm_pa_mot_warm_av_1steg_max": max_warm_on_vs_off.till_dict(),
        "scan_warm_av_rep1_vs_rep2_max": max_scan_off_rep1_vs_rep2.till_dict(),
        "rep1_vs_rep2_max_trans_kontakter": rep_max_trans_kontakter,
        "rep1_vs_rep2_max_led_kontakter": rep_max_led_kontakter,
        "forsta_avvikelse_env_orig_vs_scan_warm_pa": forsta_avv_env_on,
        "forsta_avvikelse_env_hook_vs_scan_warm_av": forsta_avv_env_off,
        "forsta_avvikelse_scan_vs_unroll_warm_pa": forsta_avv_scan_vs_unroll_on,
        "forsta_avvikelse_warm_pa_mot_warm_av": forsta_avv_warm_on_vs_off,
    }


def kor_enda_scan_warp_500hz(env, inf_jit, inf_np, n_trials: int = 10, n_steps: int = 1000, fro_bas: int = 4858):
    """ENDA fysikförloppet i GPU Warp: 10 x 20 s = 100 000 delsteg, sparar alla 1 000 qpos för frö 4858."""
    kontakt_m = max(0.0035, 0.003 * float(env._hoft_m))
    assert abs(kontakt_m - float(env._contact_z)) < 1e-7
    jnt_lo_jp = jp.asarray(env._jnt_lo, dtype=jp.float32)
    jnt_hi_jp = jp.asarray(env._jnt_hi, dtype=jp.float32)
    fot_ids_jp = env._foot_site_ids
    hal_ids_jp = env._foot_hal_ids
    fot_ids = [int(i) for i in env._foot_site_ids]
    hal_ids = [int(i) for i in env._foot_hal_ids]
    kake_i = int(env._p0a_idx["kake"])
    jnt_lo = np.asarray(env._jnt_lo, dtype=np.float64)
    n_sub = int(env.n_substeps)
    assert n_sub == 10

    from mujoco_playground._src import mjx_env as _mjx_env
    orig_mjx_step = _mjx_env.step

    def _step_med_500hz_telemetri(st, act):
        fanga = {}

        def _hooked_step(model, data, ctrl, n_substeps=1):
            def sub_body(d, _):
                d2 = mjx.step(model, d.replace(ctrl=ctrl))
                z_sub = jp.minimum(jp.min(d2.site_xpos[fot_ids_jp, 2]), jp.min(d2.site_xpos[hal_ids_jp, 2]))
                q_over = jp.maximum(jp.max(d2.qpos[7:] - jnt_hi_jp), jp.max(jnt_lo_jp - d2.qpos[7:]))
                return d2, (z_sub, q_over)
            d_end, (zs, qovers) = jax.lax.scan(sub_body, data, (), n_substeps)
            fanga["z_min"] = jp.min(zs)
            fanga["q_max"] = jp.max(qovers)
            fanga["v_cnt"] = jp.sum(qovers > 1e-4)
            return d_end

        _mjx_env.step = _hooked_step
        try:
            st_ny = env.step(st, act)
        finally:
            _mjx_env.step = orig_mjx_step
        return st_ny, fanga["z_min"], fanga["q_max"], fanga["v_cnt"]

    step_single_jit = jax.jit(_step_med_500hz_telemetri)
    reset_jit = jax.jit(env.reset)

    trials = []
    max_inf_parity = 0.0
    seed_i = 0
    forsta_trial_trace = None

    while len(trials) < n_trials:
        fro, st = _hamta_forsta_rak_start(env, reset_jit, fro_bas + seed_i)
        seed_i = (fro - fro_bas) + 1
        st0_spara = st

        q0 = np.asarray(st.data.qpos, dtype=np.float64)
        kake_start_margin = float(q0[7 + kake_i] - jnt_lo[kake_i])
        assert kake_start_margin >= 0.0199
        sx0 = np.asarray(st.data.site_xpos, dtype=np.float64)
        z0_min = float(min(np.min(sx0[fot_ids, 2]), np.min(sx0[hal_ids, 2])))
        assert z0_min >= 0.0019
        prev_fot = 0.5 * (sx0[fot_ids] + sx0[hal_ids])

        slips = [[], []]
        v_lok_vals = []
        z500_all_min = z0_min
        z500_post_min = 1e9
        qmax_500 = -1e9
        viol500 = 0
        steg_klara = 0
        done_last = False
        spara_trace = (len(trials) == 0)
        ctrls_for_paritet = [] if spara_trace else None
        qpos_alla_steg = [] if spara_trace else None

        for s in range(n_steps):
            obs_s = st.obs
            act, _ = inf_jit(obs_s, jax.random.PRNGKey(0))
            if s in (0, 50, 500):
                d_inf = float(np.max(np.abs(np.asarray(act, dtype=np.float32) - inf_np(np.asarray(obs_s)))))
                max_inf_parity = max(max_inf_parity, d_inf)

            st, z_sub_min, q_sub_max, v_sub_cnt = step_single_jit(st, act)
            if spara_trace:
                ctrls_for_paritet.append(np.asarray(st.data.ctrl, dtype=np.float64).copy())
                qpos_alla_steg.append(np.asarray(st.data.qpos, dtype=np.float64).copy())

            z_sub_f = float(z_sub_min)
            z500_all_min = min(z500_all_min, z_sub_f)
            if s >= 50:
                z500_post_min = min(z500_post_min, z_sub_f)
            qmax_500 = max(qmax_500, float(q_sub_max))
            viol500 += int(v_sub_cnt)

            sx_now = np.asarray(st.data.site_xpos, dtype=np.float64)
            sp_now = sx_now[fot_ids]
            ha_now = sx_now[hal_ids]
            fot_now = 0.5 * (sp_now + ha_now)
            if s >= 50:
                mat = np.asarray(st.data.xmat[int(env._backen_id)], dtype=np.float64).reshape(3, 3)
                qv0 = np.asarray(st.data.qvel[:3], dtype=np.float64)
                v_lok_vals.append(float((mat.T @ qv0)[0]))
                for fi in range(2):
                    if min(float(sp_now[fi, 2]), float(ha_now[fi, 2])) <= kontakt_m:
                        slips[fi].append(float(np.linalg.norm((fot_now[fi, :2] - prev_fot[fi, :2]) / 0.02)))
            prev_fot = fot_now
            steg_klara = s + 1
            done_last = float(st.done) > 0.5
            if done_last:
                break

        p90 = [float(np.percentile(sl, 90)) if len(sl) >= 10 else 9.99 for sl in slips]
        tr = {
            "fro": fro, "steg": steg_klara, "uppe": (steg_klara == n_steps) and (not done_last),
            "v_lok_snitt": float(np.mean(v_lok_vals)),
            "p90_m_s": [p90[0], p90[1]],
            "p90_max": max(p90),
            "z500_inkl_start_mm": z500_all_min * 1000.0,
            "z500_efter_uppv_mm": z500_post_min * 1000.0,
            "viol500": viol500,
            "qmax500_rad": qmax_500,
            "z0_min_mm": z0_min * 1000.0,
            "kake_start_margin_rad": kake_start_margin,
        }
        trials.append(tr)
        if forsta_trial_trace is None:
            forsta_trial_trace = {
                "fro": fro, "st0": st0_spara, "ctrls": ctrls_for_paritet,
                "qpos_alla_steg": qpos_alla_steg, "warp_tr": tr,
            }
        print(
            f"  [ENDA-SCAN WARP500 fro={fro}] uppe={tr['uppe']} v={tr['v_lok_snitt']:.4f} "
            f"p90={[round(x, 4) for x in tr['p90_m_s']]} z500={tr['z500_inkl_start_mm']:.2f}mm viol500={tr['viol500']}",
            flush=True,
        )

    return {
        "n": n_trials,
        "delsteg_tot": sum(t["steg"] * n_sub for t in trials),
        "enda_fysikforlopp": True,
        "uppe": sum(int(t["uppe"]) for t in trials),
        "kontakt_m_mm": kontakt_m * 1000.0,
        "v_lok_mean": float(np.mean([t["v_lok_snitt"] for t in trials])),
        "p90_mean": float(np.mean([t["p90_max"] for t in trials])),
        "p90_max": float(max(t["p90_max"] for t in trials)),
        "z500_inkl_start_mm": float(min(t["z500_inkl_start_mm"] for t in trials)),
        "viol500_tot": sum(t["viol500"] for t in trials),
        "inferens_paritet_max_diff": max_inf_parity,
        "trials": trials,
    }, forsta_trial_trace


def kor_paritet_oppen_och_sluten_cpu(env, inf_np, tm, spec, trace: dict, led_namn: list[str]) -> dict:
    """Öppen- och sluten-slinga CPU-paritet från identisk start över ALLA 1 000 kontrollsteg,
    med helt separata oavrundade maxima för trans_mm, rot_grad och led_max_rad."""
    import miljo_gemensam as mg
    m = env.mj_model
    st0 = trace["st0"]
    q0 = np.asarray(st0.data.qpos, dtype=np.float64)
    v0 = np.asarray(st0.data.qvel, dtype=np.float64)
    phase0 = np.asarray(st0.info["phase"], dtype=np.float64)
    fot_ids = [int(i) for i in env._foot_site_ids]
    hal_ids = [int(i) for i in env._foot_hal_ids]
    kontakt_m = float(env._contact_z)
    n_sub = int(env.n_substeps)
    ckpts = {1, 5, 10, 50, 100, 500, 1000}

    # 1. Öppen-slinga CPU (samma ctrl som Warp)
    d_o = mujoco.MjData(m)
    d_o.qpos[:] = q0
    d_o.qvel[:] = v0
    mujoco.mj_forward(m, d_o)
    prev_o = 0.5 * (d_o.site_xpos[fot_ids].copy() + d_o.site_xpos[hal_ids].copy())
    slips_o, vo_lok = [[], []], []
    oppen_ckpts = {}
    oppen_max_100 = _MaxSparare()
    oppen_max_1000 = _MaxSparare()
    for s, ctrl in enumerate(trace["ctrls"], start=1):
        d_o.ctrl[:] = ctrl
        for _ in range(n_sub):
            mujoco.mj_step(m, d_o)
        fel = _separerade_fel_raw(trace["qpos_alla_steg"][s - 1], d_o.qpos, led_namn)
        if s <= 100:
            oppen_max_100.uppdatera(fel, s, n_sub - 1)
        oppen_max_1000.uppdatera(fel, s, n_sub - 1)
        if s in ckpts:
            oppen_ckpts[str(s)] = fel
        fo = 0.5 * (d_o.site_xpos[fot_ids].copy() + d_o.site_xpos[hal_ids].copy())
        if s >= 50:
            mo = d_o.xmat[int(env._backen_id)].reshape(3, 3)
            vo_lok.append(float((mo.T @ d_o.qvel[:3])[0]))
            for fi in range(2):
                if min(float(d_o.site_xpos[fot_ids[fi], 2]), float(d_o.site_xpos[hal_ids[fi], 2])) <= kontakt_m:
                    slips_o[fi].append(float(np.linalg.norm((fo[fi, :2] - prev_o[fi, :2]) / 0.02)))
        prev_o = fo

    # 2. Verklig SLUTEN-SLINGA CPU (helt egen återkoppling från identisk start)
    d_c = mujoco.MjData(m)
    d_c.qpos[:] = q0
    d_c.qvel[:] = v0
    mujoco.mj_forward(m, d_c)
    q_ref_tab = np.asarray(env._q_ref_tab, dtype=np.float64)
    n_ref = q_ref_tab.shape[0]
    ref_v = float(env._ref_v)
    cykel_s = float(env._ref_cykel_s)
    grav_ff = np.asarray(env._q_grav_ff_np, dtype=np.float64)
    act_scale_base = np.asarray(env._act_scale, dtype=np.float64)
    act_off = np.asarray(env._default_pose, dtype=np.float64)
    lo = np.asarray(env._lowers, dtype=np.float64)
    hi = np.asarray(env._uppers, dtype=np.float64)
    jnt_lo = np.asarray(env._jnt_lo, dtype=np.float64)
    jnt_hi = np.asarray(env._jnt_hi, dtype=np.float64)
    arm_ids = [i for i in range(m.nu) if (m.actuator(i).name or "").startswith("act_arm_")]
    hals_idx = [int(env._hals_bas_idx)] if int(getattr(env, "_hals_bas_idx", -1)) >= 0 else []
    phase = phase0.copy()
    act_filt = np.zeros(m.nu, dtype=np.float64)
    prev_c = 0.5 * (d_c.site_xpos[fot_ids].copy() + d_c.site_xpos[hal_ids].copy())
    slips_c, vc_lok = [[], []], []
    sluten_ckpts = {}
    sluten_max_100 = _MaxSparare()
    sluten_max_1000 = _MaxSparare()
    z_c_min = min(float(d_c.site_xpos[fot_ids, 2].min()), float(d_c.site_xpos[hal_ids, 2].min()))
    viol_c = 0
    for s in range(len(trace["ctrls"])):
        tid_s = s * 0.02
        rmat = d_c.xmat[int(env._backen_id)].reshape(3, 3).copy()
        grav = rmat[2, :].copy()
        lin_lok = rmat.T @ d_c.qvel[:3]
        ang_lok = d_c.qvel[3:6].copy()
        yaw_nu = math.atan2(float(rmat[1, 0]), float(rmat[0, 0]))
        yaw_err = (yaw_nu + math.pi) % (2.0 * math.pi) - math.pi
        obs = np.clip(
            np.concatenate([
                grav, 0.5 * lin_lok, 0.25 * ang_lok,
                d_c.qpos[7:] - act_off, 0.2 * d_c.qvel[6:], act_filt,
                np.sin(phase), np.cos(phase), [1.30 / float(spec["cmd_v_norm"]), yaw_err, 0.0],
            ]),
            -10.0, 10.0,
        )
        act = inf_np(obs.astype(np.float32)).astype(np.float64)
        act_filt = 0.5 * np.clip(act, -1.0, 1.0) + 0.5 * act_filt
        fas_01 = ((float(phase[0]) + math.pi) / (2.0 * math.pi)) % 1.0
        fi = fas_01 * n_ref
        i0 = int(math.floor(fi)) % n_ref
        i1 = (i0 + 1) % n_ref
        w = fi - math.floor(fi)
        q_base = (1.0 - w) * q_ref_tab[i0] + w * q_ref_tab[i1]
        for hi_i in hals_idx:
            q_base[hi_i] += -0.040
        sc_now = act_scale_base.copy()
        for ai in arm_ids:
            sc_now[ai] = min(sc_now[ai], 0.050)
        q_base, sc_now = tm.korrigera(q_base, sc_now, fas_01, tid_s, grav, d_c.qpos, np)
        ctrl_kl, _, _, _ = mg.berakna_p0a_styrning(
            q_base, grav_ff, act_filt, sc_now, lo, hi, fas_01, 0.0, yaw_err, grav, 1.30,
            env._p0a_idx, np, ar_fyrbent=False,
            kake_marginal_rad=0.012, angvel_z=float(d_c.qvel[5]),
            yaw_lar_kp=0.20, yaw_lar_kd=0.03, yaw_lar_cos=0.030,
        )
        ctrl_kl = np.clip(ctrl_kl, lo, hi)
        d_c.ctrl[:] = ctrl_kl
        for _ in range(n_sub):
            mujoco.mj_step(m, d_c)
            zc = min(float(d_c.site_xpos[fot_ids, 2].min()), float(d_c.site_xpos[hal_ids, 2].min()))
            if zc < z_c_min:
                z_c_min = zc
            if float(max(np.max(d_c.qpos[7:] - jnt_hi), np.max(jnt_lo - d_c.qpos[7:]))) > 1e-4:
                viol_c += 1
        steg1 = s + 1
        fel = _separerade_fel_raw(trace["qpos_alla_steg"][s], d_c.qpos, led_namn)
        if steg1 <= 100:
            sluten_max_100.uppdatera(fel, steg1, n_sub - 1)
        sluten_max_1000.uppdatera(fel, steg1, n_sub - 1)
        if steg1 in ckpts:
            sluten_ckpts[str(steg1)] = fel
        fc = 0.5 * (d_c.site_xpos[fot_ids].copy() + d_c.site_xpos[hal_ids].copy())
        if steg1 >= 50:
            mc = d_c.xmat[int(env._backen_id)].reshape(3, 3)
            vc_lok.append(float((mc.T @ d_c.qvel[:3])[0]))
            for fi_i in range(2):
                if min(float(d_c.site_xpos[fot_ids[fi_i], 2]), float(d_c.site_xpos[hal_ids[fi_i], 2])) <= kontakt_m:
                    slips_c[fi_i].append(float(np.linalg.norm((fc[fi_i, :2] - prev_c[fi_i, :2]) / 0.02)))
        prev_c = fc
        freq = float(mg.berakna_fas_frekvensskala(1.30, ref_v, np)) / cykel_s
        phase = ((phase + 2.0 * math.pi * 0.02 * freq + math.pi) % (2.0 * math.pi)) - math.pi

    return {
        "fro": trace["fro"],
        "kontakt_m_mm": kontakt_m * 1000.0,
        "warp_huvudprov_v_lok": trace["warp_tr"]["v_lok_snitt"],
        "warp_huvudprov_p90": trace["warp_tr"]["p90_m_s"],
        "oppen_slinga_cpu_v_lok": float(np.mean(vo_lok)),
        "oppen_slinga_cpu_p90": [float(np.percentile(sl, 90)) for sl in slips_o],
        "oppen_slinga_max_steg_1_100": oppen_max_100.till_dict(),
        "oppen_slinga_max_steg_1_1000": oppen_max_1000.till_dict(),
        "oppen_slinga_checkpoints": oppen_ckpts,
        "sluten_slinga_cpu_v_lok": float(np.mean(vc_lok)),
        "sluten_slinga_cpu_p90": [float(np.percentile(sl, 90)) for sl in slips_c],
        "sluten_slinga_cpu_z500_mm": z_c_min * 1000.0,
        "sluten_slinga_cpu_viol500": viol_c,
        "sluten_slinga_max_steg_1_100": sluten_max_100.till_dict(),
        "sluten_slinga_max_steg_1_1000": sluten_max_1000.till_dict(),
        "sluten_slinga_checkpoints": sluten_ckpts,
    }


def _kontrollera_max_granser(namn: str, max_dict: dict, t_lim: float, r_lim: float, l_lim: float) -> None:
    assert max_dict["max_trans_mm"] <= t_lim, f"{namn} max_trans_mm={max_dict['max_trans_mm']} > {t_lim}"
    assert max_dict["max_rot_grad"] <= r_lim, f"{namn} max_rot_grad={max_dict['max_rot_grad']} > {r_lim}"
    assert max_dict["max_led_max_rad"] <= l_lim, f"{namn} max_led_max_rad={max_dict['max_led_max_rad']} > {l_lim}"


def main():
    t0 = time.time()
    out_dir = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else pathlib.Path("/content/alt6366_trex_warp_ab200")
    out_dir.mkdir(parents=True, exist_ok=True)
    granser_lasta_fore_korning = {
        "warp_v_lo": GRANS_WARP_V_LO, "warp_v_hi": GRANS_WARP_V_HI,
        "warp_p90_max": GRANS_WARP_P90_MAX, "warp_z500_mm": GRANS_WARP_Z500_MM,
        "inf_paritet": GRANS_INF_PARITET, "paritet_v_diff": GRANS_PARITET_V_DIFF,
        "paritet_p90_max": GRANS_PARITET_P90_MAX,
        "ab_warm_av": [GRANS_AB_WARM_AV_TRANS_MM, GRANS_AB_WARM_AV_ROT_GRAD, GRANS_AB_WARM_AV_LED_RAD],
        "ab_warm_pa": [GRANS_AB_WARM_PA_TRANS_MM, GRANS_AB_WARM_PA_ROT_GRAD, GRANS_AB_WARM_PA_LED_RAD],
        "ab_warm_pa_vs_av": [GRANS_AB_WARM_PA_VS_AV_TRANS_MM, GRANS_AB_WARM_PA_VS_AV_ROT_GRAD, GRANS_AB_WARM_PA_VS_AV_LED_RAD],
        "paritet_steg1": [GRANS_PARITET_STEG1_TRANS_MM, GRANS_PARITET_STEG1_ROT_GRAD, GRANS_PARITET_STEG1_LED_RAD],
        "paritet_steg100": [GRANS_PARITET_STEG100_TRANS_MM, GRANS_PARITET_STEG100_ROT_GRAD, GRANS_PARITET_STEG100_LED_RAD],
        "paritet_20s": [GRANS_PARITET_20S_TRANS_MM, GRANS_PARITET_20S_ROT_GRAD, GRANS_PARITET_20S_LED_RAD],
    }
    print("[GRANSER LASTA FORE KORNING]", json.dumps(granser_lasta_fore_korning, ensure_ascii=False), flush=True)
    with tempfile.TemporaryDirectory(prefix="alt6366_v2_") as tmpd:
        env, spec, pp, b2, tm = _bygg_fryst_v2(pathlib.Path(tmpd))
        led_namn = [env.mj_model.actuator(i).name.replace("act_", "") for i in range(env.mj_model.nu)]
        pkl_p = REPO_DIR / "alt6256_fysisk_strid_v2" / "varmstart" / "trex_6327_D04.pkl"
        inf_jit, inf_np = _bygg_policy(env, b2, pkl_p)

        # Audit P0.1 + Warp + solref + K1
        m = env.mj_model
        kv = -m.actuator_biasprm[:, 2]
        exp_arm = env._orig_armature[6:] + float(m.opt.timestep) * kv
        assert int(m.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_EULER)
        assert float(np.max(np.abs(m.dof_armature[6:] - exp_arm))) < 1e-6
        assert int(np.asarray(env.mjx_model.opt.integrator).reshape(-1)[0]) == int(mujoco.mjtIntegrator.mjINT_EULER)
        assert float(np.max(np.abs(np.asarray(env.mjx_model.dof_armature).reshape(-1)[6:] - exp_arm))) < 1e-4
        assert pp.k1_cpu_nollprov(env, "Trex_Alt6366_v2", 1.30)

        print("=== Steg 1: ENDA fysikförloppet — 10x20s GPU Warp 500 Hz (100 000 delsteg) ===", flush=True)
        warp_res, trace0 = kor_enda_scan_warp_500hz(env, inf_jit, inf_np, n_trials=10, n_steps=1000, fro_bas=4858)

        print("=== Steg 2: 200-stegs parade A/B warmstart- & delstegsprov (2 000 delsteg/arm) ===", flush=True)
        ab_res = kor_ab_warmstart_diagnos_200(env, inf_jit, trace0["st0"], trace0["fro"], led_namn, n_steps=200)
        print("[AB 200]", json.dumps(ab_res, ensure_ascii=False), flush=True)

        print("=== Steg 3: Öppen- och sluten-slinga CPU-paritet över alla 1 000 steg ===", flush=True)
        par_res = kor_paritet_oppen_och_sluten_cpu(env, inf_np, tm, spec, trace0, led_namn)
        print("[PARITET OPPEN+SLUTEN]", json.dumps(par_res, ensure_ascii=False), flush=True)

        out = {
            "alt": "Alt 6366",
            "fysik_variant": "trex_d58_sd3_p01_solref006_j20_zfix_v2",
            "d04_sha256": D04_SHA256,
            "ref_sha256": REF_SHA256,
            "mujoco_version": mujoco.__version__,
            "jax_devices": [str(d) for d in jax.devices()],
            "tid_s": round(time.time() - t0, 1),
            "granser_lasta_fore_korning": granser_lasta_fore_korning,
            "warp_10_rak_enda_scan_500hz": warp_res,
            "ab_warmstart_diagnos_200": ab_res,
            "paritet_oppen_och_sluten_cpu": par_res,
        }
        (out_dir / "alt6366_trex_warp500_ab200_resultat.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Hårda slutspärrar (samtliga förlåsta före körning — kräver rent rc=0!)
        assert warp_res["uppe"] == 10, f"Warp uppe={warp_res['uppe']}/10"
        assert GRANS_WARP_V_LO <= warp_res["v_lok_mean"] <= GRANS_WARP_V_HI, f"Warp v={warp_res['v_lok_mean']}"
        assert warp_res["p90_max"] < GRANS_WARP_P90_MAX, f"Warp p90_max={warp_res['p90_max']}"
        assert warp_res["z500_inkl_start_mm"] >= GRANS_WARP_Z500_MM, f"Warp z500={warp_res['z500_inkl_start_mm']}"
        assert warp_res["viol500_tot"] == 0, f"Warp viol500={warp_res['viol500_tot']}"
        assert warp_res["inferens_paritet_max_diff"] < GRANS_INF_PARITET, f"Inf diff={warp_res['inferens_paritet_max_diff']}"

        # A/B 200-stegs spärrar (alla 5 armar, separata komponenter!)
        assert ab_res["n_steps_ab"] == 200 and ab_res["delsteg_per_arm"] == 2000
        # Slutspärr: verifiera SAMTLIGA loggade Warp-kontaktposter rekursivt i hela ab_res (inkl. rep1, rep2 och forsta_avvikande_delsteg_pa_steget!)
        def _validera_warp_kontaktpost(etikett_k: str, kobj: dict | None) -> None:
            assert isinstance(kobj, dict), f"Saknar kontaktpost {etikett_k}"
            w_info = kobj.get("warp")
            assert isinstance(w_info, dict), f"{etikett_k} saknar warp-objekt"
            assert set(w_info.keys()) == {"nacon", "par"}, f"{etikett_k} oväntade nycklar i warp: {set(w_info.keys())}"
            nacon_raw = w_info.get("nacon")
            assert type(nacon_raw) is int, f"{etikett_k} nacon måste vara exakt int, fick {type(nacon_raw).__name__}={nacon_raw!r}"
            par_v = w_info.get("par")
            assert isinstance(par_v, list), f"{etikett_k} par måste vara lista"
            assert nacon_raw >= 0, f"{etikett_k} nacon={nacon_raw}"
            assert len(par_v) == nacon_raw, f"{etikett_k} har nacon={nacon_raw} men len(par)={len(par_v)} (ingen beskärning tillåten)"
            for pi, pair in enumerate(par_v):
                assert isinstance(pair, dict), f"{etikett_k} par {pi} ej dict"
                assert set(pair.keys()) == {"g1_id", "g1_namn", "g2_id", "g2_namn", "dist_mm"}, (
                    f"{etikett_k} par {pi} har otillåtna/saknade nycklar: {set(pair.keys())}"
                )
                dmm = pair["dist_mm"]
                assert isinstance(dmm, (int, float)) and not isinstance(dmm, bool) and math.isfinite(float(dmm)), (
                    f"{etikett_k} par {pi} ogiltigt/icke-ändligt avstånd {dmm!r}"
                )
                for gk in ("g1", "g2"):
                    gid = pair[f"{gk}_id"]
                    assert type(gid) is int, f"{etikett_k} par {pi} {gk}_id måste vara exakt int, fick {gid!r}"
                    assert 0 <= gid < m.ngeom, f"{etikett_k} par {pi} ogiltigt {gk}_id={gid}"
                    exp_nm = m.geom(gid).name or f"geom_{gid}"
                    assert pair[f"{gk}_namn"] == exp_nm, f"{etikett_k} par {pi} namn-mismatch {pair[f'{gk}_namn']} != {exp_nm}"

        for rot_k in ("rep1_vs_rep2_max_trans_kontakter", "rep1_vs_rep2_max_led_kontakter"):
            robj = ab_res.get(rot_k)
            assert robj is not None, f"Saknar {rot_k}"
            _validera_warp_kontaktpost(f"{rot_k}.rep1", robj.get("kontakter_rep1"))
            _validera_warp_kontaktpost(f"{rot_k}.rep2", robj.get("kontakter_rep2"))
        n_rek_warp = [0]
        def _validera_alla_warp_rekursivt(obj, stig: str) -> None:
            if isinstance(obj, list):
                for idx_r, item in enumerate(obj):
                    _validera_alla_warp_rekursivt(item, f"{stig}[{idx_r}]")
            elif isinstance(obj, dict):
                if "cpu_kontaktpar" in obj or "cpu_ncon" in obj or "warp" in obj:
                    _validera_warp_kontaktpost(stig, obj)
                    n_rek_warp[0] += 1
                for k_r, v_r in obj.items():
                    if k_r != "warp":
                        _validera_alla_warp_rekursivt(v_r, f"{stig}.{k_r}")
        _validera_alla_warp_rekursivt(ab_res, "ab_res")
        assert n_rek_warp[0] >= 4, f"För få validerade Warp-kontaktposter: {n_rek_warp[0]}"
        _kontrollera_max_granser("scan_warm_av_rep1_vs_rep2", ab_res["scan_warm_av_rep1_vs_rep2_max"],
                                 GRANS_AB_WARM_AV_TRANS_MM, GRANS_AB_WARM_AV_ROT_GRAD, GRANS_AB_WARM_AV_LED_RAD)
        _kontrollera_max_granser("env_hook_vs_scan_warm_av", ab_res["env_step_hook_vs_scan_warm_av_max"],
                                 GRANS_AB_WARM_AV_TRANS_MM, GRANS_AB_WARM_AV_ROT_GRAD, GRANS_AB_WARM_AV_LED_RAD)
        _kontrollera_max_granser("scan_vs_unroll_warm_av", ab_res["scan_vs_unroll_warm_av_max"],
                                 GRANS_AB_WARM_AV_TRANS_MM, GRANS_AB_WARM_AV_ROT_GRAD, GRANS_AB_WARM_AV_LED_RAD)
        _kontrollera_max_granser("env_orig_vs_scan_warm_pa", ab_res["env_step_orig_vs_scan_warm_pa_max"],
                                 GRANS_AB_WARM_PA_TRANS_MM, GRANS_AB_WARM_PA_ROT_GRAD, GRANS_AB_WARM_PA_LED_RAD)
        _kontrollera_max_granser("env_hook_vs_scan_warm_pa", ab_res["env_step_hook_vs_scan_warm_pa_max"],
                                 GRANS_AB_WARM_PA_TRANS_MM, GRANS_AB_WARM_PA_ROT_GRAD, GRANS_AB_WARM_PA_LED_RAD)
        _kontrollera_max_granser("scan_vs_unroll_warm_pa", ab_res["scan_vs_unroll_warm_pa_max"],
                                 GRANS_AB_WARM_PA_TRANS_MM, GRANS_AB_WARM_PA_ROT_GRAD, GRANS_AB_WARM_PA_LED_RAD)
        _kontrollera_max_granser("warm_pa_vs_av_1steg", ab_res["warm_pa_mot_warm_av_1steg_max"],
                                 GRANS_AB_WARM_PA_VS_AV_TRANS_MM, GRANS_AB_WARM_PA_VS_AV_ROT_GRAD, GRANS_AB_WARM_PA_VS_AV_LED_RAD)

        # Öppen- & sluten-slinga CPU-paritet (fart, p90, viol500 + separata trans/rot/led över steg 1, 100 och 1000!)
        assert abs(par_res["warp_huvudprov_v_lok"] - par_res["sluten_slinga_cpu_v_lok"]) < GRANS_PARITET_V_DIFF
        assert abs(par_res["warp_huvudprov_v_lok"] - par_res["oppen_slinga_cpu_v_lok"]) < GRANS_PARITET_V_DIFF
        assert max(par_res["sluten_slinga_cpu_p90"]) < GRANS_PARITET_P90_MAX
        assert max(par_res["oppen_slinga_cpu_p90"]) < GRANS_PARITET_P90_MAX
        assert par_res["sluten_slinga_cpu_viol500"] == 0
        for etikett, ck in [("oppen_steg1", par_res["oppen_slinga_checkpoints"]["1"]),
                            ("sluten_steg1", par_res["sluten_slinga_checkpoints"]["1"])]:
            assert ck["trans_mm"] <= GRANS_PARITET_STEG1_TRANS_MM, f"{etikett} trans={ck['trans_mm']}"
            assert ck["rot_grad"] <= GRANS_PARITET_STEG1_ROT_GRAD, f"{etikett} rot={ck['rot_grad']}"
            assert ck["led_max_rad"] <= GRANS_PARITET_STEG1_LED_RAD, f"{etikett} led={ck['led_max_rad']}"
        _kontrollera_max_granser("oppen_steg1_100", par_res["oppen_slinga_max_steg_1_100"],
                                 GRANS_PARITET_STEG100_TRANS_MM, GRANS_PARITET_STEG100_ROT_GRAD, GRANS_PARITET_STEG100_LED_RAD)
        _kontrollera_max_granser("sluten_steg1_100", par_res["sluten_slinga_max_steg_1_100"],
                                 GRANS_PARITET_STEG100_TRANS_MM, GRANS_PARITET_STEG100_ROT_GRAD, GRANS_PARITET_STEG100_LED_RAD)
        _kontrollera_max_granser("oppen_20s", par_res["oppen_slinga_max_steg_1_1000"],
                                 GRANS_PARITET_20S_TRANS_MM, GRANS_PARITET_20S_ROT_GRAD, GRANS_PARITET_20S_LED_RAD)
        _kontrollera_max_granser("sluten_20s", par_res["sluten_slinga_max_steg_1_1000"],
                                 GRANS_PARITET_20S_TRANS_MM, GRANS_PARITET_20S_ROT_GRAD, GRANS_PARITET_20S_LED_RAD)

        print(f"=== ALT 6366 TREX WARP500 AB200 100 % GRÖN (rc=0) på {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
