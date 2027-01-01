#!/usr/bin/env python3
"""Alt 7356/4586: Kort, reproducerbar jämförelse på Google Colab mot lokal RTX 5080.

Följer REALISM:s skala.rs och metod.md (skalprov-2139) 1-till-1:
- Samma v7-profil, startvikter (step_009830400.pkl), tränare R2 och 1 024 världar.
- Alla 6 säkerhetsspärrar verifieras via --endast-grind0 --mjx-impl warp under python3 -O.
- Separata processer för:
  1) Snabb kontroll om ordinarie WARP (graph_mode=2) klarar ALL vid n=1024.
  2) REALISM:s exakta WARP_STAGED_EX-skalprov (spara -> ny process las, 8 steg med
     nytt deterministiskt styrbeslut, 7x32 växelvis tidmätning efter uppvärmning).
  3) Isolerade enkel-läges-processer för topp-VRAM (Standard respektive ALL var för sig).
  4) Kort tränaravbrott + återstart (--avbryt-efter-steg 16 -> --aterstarta -> 32).
- Inga slutprov, ingen långträning, ingen visning, inga assert.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata as importlib_meta
import json
import os
import pathlib
import pickle
import shutil
import statistics
import subprocess
import sys
import threading
import time
import tomllib


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PROFIL = (
    REPO_ROOT
    / "alt6965_universell_gang_pkg"
    / "profiler"
    / "tyrannosaurus_alt7356_v7_grundbalans_colab.toml"
)


def _krav(villkor: bool, msg: str) -> None:
    if not villkor:
        raise RuntimeError(f"KRAV BROTS: {msg}")


def _sha256_fil(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _nvidia_smi_snapshot() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "gpu_name": parts[0],
            "driver_version": parts[1],
            "vram_total_mib": int(float(parts[2])),
            "vram_free_mib": int(float(parts[3])),
            "vram_used_mib": int(float(parts[4])),
        }
    except Exception as e:
        return {"error": str(e)}


class _VramPoller:
    """Pollar faktisk GPU-minnesanvändning i MiB under en enskild subprocess."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=2,
                ).strip()
                if out:
                    self.samples.append(int(float(out.splitlines()[0].strip())))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._t.start()

    def stop(self) -> dict:
        self._stop.set()
        self._t.join(timeout=2.0)
        if not self.samples:
            return {"samples": 0, "min_mib": None, "max_mib": None}
        return {
            "samples": len(self.samples),
            "min_mib": min(self.samples),
            "max_mib": max(self.samples),
        }


def _korsub(cmd: list[str], env: dict[str, str], log_fh, etikett: str, timeout_s: int = 900) -> dict:
    t0 = time.perf_counter()
    poller = _VramPoller(0.05)
    poller.start()
    rc = -999
    stdout_txt = ""
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
        )
        rc = proc.returncode
        stdout_txt = proc.stdout
    except subprocess.TimeoutExpired as e:
        rc = -124
        stdout_txt = (e.stdout or "") if isinstance(e.stdout, str) else ""
        stdout_txt += f"\nTIMEOUT efter {timeout_s} s\n"
    finally:
        vram = poller.stop()
        dt = time.perf_counter() - t0

    header = f"\n===== [{etikett}] rc={rc} dt={dt:.2f}s peak_vram_mib={vram.get('max_mib')} =====\n"
    log_fh.write(header)
    log_fh.write(stdout_txt)
    log_fh.flush()
    print(header.strip(), flush=True)
    # Skriv bara de sista 12 raderna till live-utskrift så notebooken hålls läsbar
    tail = stdout_txt.strip().splitlines()[-12:]
    for ln in tail:
        print("  |", ln, flush=True)
    return {
        "etikett": etikett,
        "rc": rc,
        "wall_s": round(dt, 3),
        "vram_poll": vram,
        "stdout_tail": tail,
        "stdout_full": stdout_txt,
    }


def _worker_ladda_env_och_policy(profil_path: pathlib.Path, graph_mode_name: str):
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "alt6042_trex_last" / "kod"))
    import jax
    import warp as wp_lang
    import mujoco.mjx.third_party.mujoco_warp as mjw
    import trana_universell_gang as tr

    profil = tr.ug.las_gang_profil(profil_path)
    env_orig, eval_env_orig, _map_doc, xml_path, _ref_ga_path = tr._bygg_env_fran_profil(
        profil, mjx_impl="warp"
    )
    orig_gm = env_orig._mjx_model.opt._impl.graph_mode
    if graph_mode_name == "ORIGINAL":
        env_a = copy.copy(env_orig)
        gm_str = str(orig_gm)
    else:
        gm_val = getattr(wp_lang.JaxCallableGraphMode, graph_mode_name)
        env_a = copy.copy(env_orig)
        env_a._mjx_model = env_orig._mjx_model.tree_replace({"opt._impl.graph_mode": gm_val})
        _krav(env_a._mjx_model.opt._impl.graph_mode == gm_val, "fel graph_mode")
        gm_str = gm_val.name

    det_all = int(mjw.DeterminismType.ALL.value)
    _krav(det_all != 0, "DeterminismType.ALL får ej vara 0")

    def _med_det(e, mask: int):
        c = copy.copy(e)
        c._mjx_model = e._mjx_model.tree_replace({"opt._impl.deterministic": mask})
        _krav(int(c._mjx_model.opt._impl.deterministic) == mask, "oväntat determinismläge")
        return c

    env_b = _med_det(env_a, det_all)
    eval_b = _med_det(eval_env_orig, det_all)
    _krav(int(eval_b._mjx_model.opt._impl.deterministic) == det_all, "eval ALL saknas")

    ws_rel = profil["art"]["varmstart"]
    ws_path = pathlib.Path(ws_rel)
    if not ws_path.is_absolute():
        ws_path = REPO_ROOT / ws_path
    _krav(ws_path.is_file(), f"saknar varmstart {ws_path}")

    b = tr.b2
    karta = b.bygg_obs_spegel_karta(env_a)
    net = b.make_symmetric_ppo_networks(
        env_a.observation_size,
        env_a.action_size,
        karta[0],
        karta[1],
        karta[2],
        karta[3],
        preprocess_observations_fn=tr.running_statistics.normalize,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )
    make_inf = tr.ppo_losses.ppo_networks.make_inference_fn(net)
    vikter = pickle.loads(ws_path.read_bytes())
    policy_fn = jax.jit(make_inf(vikter, deterministic=True))

    return {
        "jax": jax,
        "profil": profil,
        "env_a": env_a,
        "env_b": env_b,
        "det_all": det_all,
        "policy_fn": policy_fn,
        "orig_gm": str(orig_gm),
        "gm_str": gm_str,
        "xml_path": str(xml_path),
        "ws_path": str(ws_path),
        "ws_sha256": _sha256_fil(ws_path),
    }


def _worker_kapacitet(x) -> None:
    import numpy as np

    w = x.data._impl
    nacon = int(np.max(np.asarray(w.nacon)))
    nefc = int(np.max(np.asarray(w.nefc)))
    max_con = int(w.contact__geom.shape[-2])
    max_efc = int(w.efc__force.shape[-1])
    _krav(nacon < max_con and nefc < max_efc, f"full buffert nacon={nacon}/{max_con} nefc={nefc}/{max_efc}")


def _worker_sparpunkt(st, spardir: pathlib.Path, las: bool):
    import jax
    import numpy as np

    leaves, treedef = jax.tree_util.tree_flatten(st)
    n = len(leaves)
    if not las:
        if spardir.exists():
            shutil.rmtree(spardir)
        spardir.mkdir(parents=True, exist_ok=True)
    ut = []
    for i, mall in enumerate(leaves):
        fil = spardir / f"{i}.npy"
        if not las:
            np.save(fil, np.asarray(mall))
        arr = np.load(fil)
        y = jax.device_put(arr)
        tillbaka = np.asarray(y)
        for obj in (mall, tillbaka):
            _krav(obj.shape == arr.shape and obj.dtype == arr.dtype, f"fel form/typ blad {i}")
        _krav(tillbaka.tobytes() == arr.tobytes(), f"fel byte vid läsning blad {i}")
        ut.append(y)
    _krav(n > 0 and len(list(spardir.iterdir())) == n, "fel bladantal")
    print(f"Sparpunkt {n} dynamiska blad kontrollerade", flush=True)
    if not las:
        return st, n
    return jax.tree_util.tree_unflatten(treedef, ut), n


def _worker_mat(x, a, steg: int, mask: int, stegdir: pathlib.Path, las: bool) -> int:
    import numpy as np

    _worker_kapacitet(x)
    fel = 0
    for namn in ("reward", "done", "qpos", "qvel", "sensordata", "qfrc_constraint", "action"):
        if namn == "action":
            y = a
        elif namn in ("reward", "done"):
            y = getattr(x, namn)
        else:
            y = getattr(x.data, namn)
        arr = np.asarray(y)
        _krav(bool(np.isfinite(arr).all()), f"icke ändligt fält {namn}")
        fil = stegdir / f"{mask}-{steg}-{namn}.npy"
        if las:
            ref = np.load(fil)
            if ref.shape != arr.shape or ref.dtype != arr.dtype or ref.tobytes() != arr.tobytes():
                max_diff = float(np.max(np.abs(ref.astype(np.float64) - arr.astype(np.float64)))) if ref.shape == arr.shape else -1.0
                n_diff = int(np.sum(np.any(ref != arr, axis=tuple(range(1, ref.ndim))))) if (ref.shape == arr.shape and ref.ndim >= 2) else int(np.sum(ref != arr)) if ref.shape == arr.shape else -1
                print(
                    f"AVVIKELSE mask={mask} steg={steg} fält={namn} max_abs={max_diff:.3e} varldar={n_diff}",
                    flush=True,
                )
                fel += 1
        else:
            np.save(fil, arr)
    _krav(not bool(np.any(np.asarray(x.done))), f"tidigt avslut steg={steg} mask={mask}")
    return fel


def _worker_tid(step_fn, start, act, n_calls: int = 32) -> float:
    t0 = time.perf_counter()
    for _ in range(n_calls):
        step_fn(start, act).reward.block_until_ready()
    return (time.perf_counter() - t0) * 1000.0 / n_calls


def _kor_worker_skala(args) -> None:
    import numpy as np

    ctx = _worker_ladda_env_och_policy(pathlib.Path(args.profil), args.graph_mode)
    jax = ctx["jax"]
    env_a, env_b = ctx["env_a"], ctx["env_b"]
    det_all = ctx["det_all"]
    net = ctx["policy_fn"]
    n = int(args.n)
    seed = int(ctx["profil"]["traning"]["seed"])
    las = args.fas == "las"
    workdir = pathlib.Path(args.workdir)
    spardir = workdir / "sparpunkt"
    stegdir = workdir / "steg"

    print(f"JAX {jax.__version__} devices={jax.devices()}", flush=True)
    print(f"GRAF original={ctx['orig_gm']} prov={ctx['gm_str']}", flush=True)
    print(f"SKALA läs={las} n={n} seed={seed} lägen=0 {det_all}", flush=True)
    print(f"Varmstart {ctx['ws_path']} sha256={ctx['ws_sha256'][:16]}", flush=True)

    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, n)
    reset_fn = jax.jit(jax.vmap(env_a.reset))
    step_fns = [jax.jit(jax.vmap(env_a.step)), jax.jit(jax.vmap(env_b.step))]

    def beslut(x):
        return net(x.obs, key)[0]

    t_compile0 = time.perf_counter()
    reset_st = reset_fn(keys)
    reset_st.reward.block_until_ready()

    if las:
        start, n_blad = _worker_sparpunkt(reset_st, spardir, las=True)
    else:
        if stegdir.exists():
            shutil.rmtree(stegdir)
        stegdir.mkdir(parents=True, exist_ok=True)
        x0 = step_fns[1](reset_st, beslut(reset_st))
        x0.reward.block_until_ready()
        _worker_kapacitet(x0)
        _krav(not bool(np.any(np.asarray(x0.done))), "avslut före sparning")
        start, n_blad = _worker_sparpunkt(x0, spardir, las=False)

    act0 = beslut(start)
    act0.block_until_ready()

    avvik = {}
    for i, mask in ((0, 0), (1, det_all)):
        x = start
        fel = 0
        for steg in range(1, 9):
            u = beslut(x)
            x = step_fns[i](x, u)
            fel += _worker_mat(x, u, steg, mask, stegdir, las=las)
        print(f"FÖLJD mask={mask} steg=8 läs={las} avvikande_fält={fel}", flush=True)
        avvik[str(mask)] = fel

    compile_och_foljd_s = time.perf_counter() - t_compile0
    res = {
        "fas": args.fas,
        "graph_mode": ctx["gm_str"],
        "n": n,
        "seed": seed,
        "blad": n_blad,
        "avvikande_falt": avvik,
        "compile_och_foljd_s": round(compile_och_foljd_s, 3),
    }

    if not las:
        # Uppvärmning har redan skett i 8-stegsföljden, exakt som skala.rs!
        tider = [[], []]
        for k in range(7):
            for i in (k % 2, 1 - (k % 2)):
                ms = _worker_tid(step_fns[i], start, act0, n_calls=32)
                print(f"TID varv={k} läge={i} ms={ms:.6f}", flush=True)
                tider[i].append(ms)
        ta = statistics.median(tider[0])
        tb = statistics.median(tider[1])
        res.update(
            {
                "tider_standard_ms": [round(v, 5) for v in tider[0]],
                "tider_all_ms": [round(v, 5) for v in tider[1]],
                "median_standard_ms": round(ta, 5),
                "median_all_ms": round(tb, 5),
                "faktor_all_over_standard": round(tb / ta, 3),
                "world_steps_per_s_standard": round(n * 1000.0 / ta, 1),
                "world_steps_per_s_all": round(n * 1000.0 / tb, 1),
            }
        )
        print(
            f"MEDIAN n={n} standard_ms={ta:.5f} ALL_ms={tb:.5f} faktor={tb / ta:.3f} "
            f"wps_std={n * 1000.0 / ta:.1f} wps_all={n * 1000.0 / tb:.1f}",
            flush=True,
        )

    out_json = workdir / f"resultat_{args.fas}.json"
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    _krav(avvik[str(det_all)] == 0, f"avvikelse i ALL: {avvik[str(det_all)]}")


def _kor_worker_vram_enkel(args) -> None:
    """Isolerad process som ENBART kompilerar och kör ETT läge (standard ELLER ALL) för rent topp-VRAM."""
    ctx = _worker_ladda_env_och_policy(pathlib.Path(args.profil), args.graph_mode)
    jax = ctx["jax"]
    env = ctx["env_a"] if args.lage == "standard" else ctx["env_b"]
    n = int(args.n)
    seed = int(ctx["profil"]["traning"]["seed"])
    net = ctx["policy_fn"]

    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, n)
    reset_fn = jax.jit(jax.vmap(env.reset))
    step_fn = jax.jit(jax.vmap(env.step))

    t0 = time.perf_counter()
    st = reset_fn(keys)
    st.reward.block_until_ready()
    act = net(st.obs, key)[0]
    st2 = step_fn(st, act)
    st2.reward.block_until_ready()
    _worker_kapacitet(st2)
    t_compile = time.perf_counter() - t0

    # Kör 16 steg så VRAM-pollaren garanterat fångar toppen under aktiv körning
    ms = _worker_tid(step_fn, st2, act, n_calls=16)
    print(
        f"VRAM_ENKEL graph={ctx['gm_str']} lage={args.lage} n={n} "
        f"compile_s={t_compile:.2f} step_ms={ms:.5f}",
        flush=True,
    )


def _samla_miljoinfo(profil_path: pathlib.Path) -> dict:
    pkgs = {}
    for p in ("jax", "jaxlib", "mujoco", "mujoco-mjx", "mujoco-warp", "warp-lang", "brax", "flax", "optax", "numpy"):
        try:
            pkgs[p] = importlib_meta.version(p)
        except Exception:
            pkgs[p] = None

    filer = [
        REPO_ROOT / "alt6965_universell_gang_pkg/arter/Tyrannosaurus_rex/Tyrannosaurus_rex_alt7356.xml",
        REPO_ROOT / "alt6042_trex_last/kod/universell_gang_alt6965.py",
        REPO_ROOT / "alt6042_trex_last/kod/alt4759_art_miljo.py",
        REPO_ROOT / "trana_universell_gang.py",
        REPO_ROOT / "alt6042_trex_last/kod/pilot_playground_alt3716.py",
        REPO_ROOT / "alt6042_trex_last/kod/colab_trana_alt4890_trex_p0_omg2.py",
        REPO_ROOT / "alt6965_universell_gang_pkg/varmstart/step_009830400.pkl",
        profil_path,
    ]
    shas = {str(p.relative_to(REPO_ROOT)): _sha256_fil(p) for p in filer if p.is_file()}
    disk = shutil.disk_usage(str(REPO_ROOT))
    mem_gb = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    mem_gb = round(int(ln.split()[1]) / (1024 * 1024), 2)
                    break
    except Exception:
        pass
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "ram_total_gib": mem_gb,
        "disk_free_gib": round(disk.free / (1024 ** 3), 2),
        "gpu_start": _nvidia_smi_snapshot(),
        "packages": pkgs,
        "env_flags": {
            "JAX_PLATFORMS": "cuda",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        },
        "kallor_sha256": shas,
    }


def _kor_huvud(args) -> None:
    profil_path = pathlib.Path(args.profil).resolve()
    utdir = pathlib.Path(args.ut).resolve()
    utdir.mkdir(parents=True, exist_ok=True)
    log_path = utdir / "colab_skalprov_full.log"
    res_path = utdir / "colab_skalprov_resultat.json"

    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cuda"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'alt6042_trex_last' / 'kod'}"

    samman = {
        "miljo": _samla_miljoinfo(profil_path),
        "grind0": None,
        "ordinarie_warp_all_n1024": None,
        "vram_isolerad": {},
        "skalprov": [],
        "tranare_avbrott_aterstart": None,
    }

    py_o = [sys.executable, "-O"]
    self_py = str(pathlib.Path(__file__).resolve())

    with log_path.open("w", encoding="utf-8") as log_fh:
        log_fh.write(json.dumps(samman["miljo"], indent=2, ensure_ascii=False) + "\n")
        log_fh.flush()

        # 1) Obligatorisk förkontroll (--endast-grind0 --mjx-impl warp under python3 -O)
        g0_dir = utdir / "grind0_ut"
        r_g0 = _korsub(
            py_o
            + [
                str(REPO_ROOT / "trana_universell_gang.py"),
                "--profil",
                str(profil_path),
                "--out-dir",
                str(g0_dir),
                "--endast-grind0",
                "--mjx-impl",
                "warp",
            ],
            env,
            log_fh,
            "GRIND0_WARP_PY_O",
            timeout_s=600,
        )
        samman["grind0"] = {k: r_g0[k] for k in ("rc", "wall_s", "vram_poll", "stdout_tail")}

        # 2) Testa om ordinarie WARP (graph_mode=2) klarar ALL vid n=1024 på detta kort
        r_orig_all = _korsub(
            py_o
            + [
                self_py,
                "--worker",
                "vram",
                "--profil",
                str(profil_path),
                "--graph-mode",
                "ORIGINAL",
                "--lage",
                "all",
                "--n",
                "1024",
            ],
            env,
            log_fh,
            "VRAM_ORIGINAL_WARP_ALL_1024",
            timeout_s=480,
        )
        samman["ordinarie_warp_all_n1024"] = {
            k: r_orig_all[k] for k in ("rc", "wall_s", "vram_poll", "stdout_tail")
        }

        # 3) Isolerade enkel-läges topp-VRAM-prov med WARP_STAGED_EX (och försök fallback om n=1024 OOM)
        vald_n_lista = [1024]
        for lage in ("standard", "all"):
            r_v = _korsub(
                py_o
                + [
                    self_py,
                    "--worker",
                    "vram",
                    "--profil",
                    str(profil_path),
                    "--graph-mode",
                    "WARP_STAGED_EX",
                    "--lage",
                    lage,
                    "--n",
                    "1024",
                ],
                env,
                log_fh,
                f"VRAM_WARP_STAGED_EX_{lage.upper()}_1024",
                timeout_s=480,
            )
            samman["vram_isolerad"][f"WARP_STAGED_EX_{lage}_1024"] = {
                k: r_v[k] for k in ("rc", "wall_s", "vram_poll", "stdout_tail")
            }

        # Om ordinarie WARP klarade ALL vid 1024, mät även isolerad Standard för ordinarie WARP!
        if r_orig_all["rc"] == 0:
            r_orig_std = _korsub(
                py_o
                + [
                    self_py,
                    "--worker",
                    "vram",
                    "--profil",
                    str(profil_path),
                    "--graph-mode",
                    "ORIGINAL",
                    "--lage",
                    "standard",
                    "--n",
                    "1024",
                ],
                env,
                log_fh,
                "VRAM_ORIGINAL_WARP_STANDARD_1024",
                timeout_s=480,
            )
            samman["vram_isolerad"]["ORIGINAL_standard_1024"] = {
                k: r_orig_std[k] for k in ("rc", "wall_s", "vram_poll", "stdout_tail")
            }

        # 4) REALISM:s exakta skalprov (spara + ny process las) med WARP_STAGED_EX vid n=1024
        #    (och separat reducerat n=512 / 256 ENDAST om n=1024 får minnesfel).
        n_test = 1024
        if (
            samman["vram_isolerad"]["WARP_STAGED_EX_standard_1024"]["rc"] != 0
            or samman["vram_isolerad"]["WARP_STAGED_EX_all_1024"]["rc"] != 0
        ):
            vald_n_lista = [512, 256]

        for n_cur in vald_n_lista:
            wdir = utdir / f"skalprov_staged_n{n_cur}"
            wdir.mkdir(parents=True, exist_ok=True)
            r_sp = _korsub(
                py_o
                + [
                    self_py,
                    "--worker",
                    "skala",
                    "--fas",
                    "spara",
                    "--profil",
                    str(profil_path),
                    "--graph-mode",
                    "WARP_STAGED_EX",
                    "--n",
                    str(n_cur),
                    "--workdir",
                    str(wdir),
                ],
                env,
                log_fh,
                f"SKALA_SPARA_WARP_STAGED_EX_N{n_cur}",
                timeout_s=900,
            )
            r_ls = None
            sp_json = None
            ls_json = None
            if r_sp["rc"] == 0:
                sp_f = wdir / "resultat_spara.json"
                if sp_f.is_file():
                    sp_json = json.loads(sp_f.read_text(encoding="utf-8"))
                r_ls = _korsub(
                    py_o
                    + [
                        self_py,
                        "--worker",
                        "skala",
                        "--fas",
                        "las",
                        "--profil",
                        str(profil_path),
                        "--graph-mode",
                        "WARP_STAGED_EX",
                        "--n",
                        str(n_cur),
                        "--workdir",
                        str(wdir),
                    ],
                    env,
                    log_fh,
                    f"SKALA_LAS_WARP_STAGED_EX_N{n_cur}",
                    timeout_s=600,
                )
                ls_f = wdir / "resultat_las.json"
                if ls_f.is_file():
                    ls_json = json.loads(ls_f.read_text(encoding="utf-8"))

            samman["skalprov"].append(
                {
                    "graph_mode": "WARP_STAGED_EX",
                    "n": n_cur,
                    "spara_rc": r_sp["rc"],
                    "spara_wall_s": r_sp["wall_s"],
                    "spara_vram_poll": r_sp["vram_poll"],
                    "spara_resultat": sp_json,
                    "las_rc": r_ls["rc"] if r_ls else None,
                    "las_wall_s": r_ls["wall_s"] if r_ls else None,
                    "las_vram_poll": r_ls["vram_poll"] if r_ls else None,
                    "las_resultat": ls_json,
                }
            )
            if r_sp["rc"] == 0 and r_ls is not None and r_ls["rc"] == 0:
                break

        # 5) Kort tränaravbrott + återstart (32 steg, num_envs=4, INGEN långträning)
        ck_dir = utdir / "avbrott_aterstart_32steg"
        if ck_dir.exists():
            shutil.rmtree(ck_dir)
        ck_dir.mkdir(parents=True, exist_ok=True)
        tr_base = py_o + [
            str(REPO_ROOT / "trana_universell_gang.py"),
            "--profil",
            str(profil_path),
            "--out-dir",
            str(ck_dir),
            "--mjx-impl",
            "warp",
            "--timesteps",
            "64",
            "--num-envs",
            "4",
            "--num-evals",
            "5",
            "--num-eval-envs",
            "2",
            "--batch-size",
            "4",
            "--num-minibatches",
            "2",
            "--num-updates-per-batch",
            "1",
            "--unroll-length",
            "4",
            "--episode-length",
            "16",
            "--hoppa-over-grind2",
        ]
        r_ab = _korsub(
            tr_base + ["--stoppa-efter-epoker", "1"],
            env,
            log_fh,
            "TRANARE_AVBROTT_EPOK1",
            timeout_s=600,
        )
        ck_matches = sorted(ck_dir.glob("*.aterstart.ckpt.pkl"))
        ck_file = ck_matches[-1] if ck_matches else None
        ck_bytes = ck_file.stat().st_size if (ck_file and ck_file.is_file()) else 0
        r_at = None
        if r_ab["rc"] == 130 and ck_bytes > 0:
            r_at = _korsub(
                tr_base + ["--aterstarta", "--stoppa-efter-epoker", "2"],
                env,
                log_fh,
                "TRANARE_ATERSTART_EPOK2",
                timeout_s=600,
            )
        samman["tranare_avbrott_aterstart"] = {
            "avbrott_rc": r_ab["rc"],
            "avbrott_wall_s": r_ab["wall_s"],
            "checkpoint_bytes": ck_bytes,
            "aterstart_rc": r_at["rc"] if r_at else None,
            "aterstart_wall_s": r_at["wall_s"] if r_at else None,
            "aterstart_vram_poll": r_at["vram_poll"] if r_at else None,
            "aterstart_tail": r_at["stdout_tail"] if r_at else None,
        }

    res_path.write_text(json.dumps(samman, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== KLAR! RESULTAT SPARAT I ===", res_path, flush=True)
    print(json.dumps({
        "gpu": samman["miljo"]["gpu_start"],
        "grind0_rc": samman["grind0"]["rc"],
        "ordinarie_warp_all_1024_rc": samman["ordinarie_warp_all_n1024"]["rc"],
        "vram_isolerad": {k: {"rc": v["rc"], "max_mib": v["vram_poll"].get("max_mib")} for k, v in samman["vram_isolerad"].items()},
        "skalprov": [
            {
                "n": s["n"],
                "spara_rc": s["spara_rc"],
                "las_rc": s["las_rc"],
                "median_standard_ms": (s["spara_resultat"] or {}).get("median_standard_ms"),
                "median_all_ms": (s["spara_resultat"] or {}).get("median_all_ms"),
                "faktor": (s["spara_resultat"] or {}).get("faktor_all_over_standard"),
                "wps_std": (s["spara_resultat"] or {}).get("world_steps_per_s_standard"),
                "wps_all": (s["spara_resultat"] or {}).get("world_steps_per_s_all"),
                "las_avvik": (s["las_resultat"] or {}).get("avvikande_falt"),
            }
            for s in samman["skalprov"]
        ],
        "tranare_avbrott_aterstart": {
            "avbrott_rc": samman["tranare_avbrott_aterstart"]["avbrott_rc"],
            "aterstart_rc": samman["tranare_avbrott_aterstart"]["aterstart_rc"],
            "checkpoint_bytes": samman["tranare_avbrott_aterstart"]["checkpoint_bytes"],
        },
    }, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["", "skala", "vram"], default="")
    ap.add_argument("--fas", choices=["spara", "las"], default="spara")
    ap.add_argument("--graph-mode", default="WARP_STAGED_EX")
    ap.add_argument("--lage", choices=["standard", "all"], default="standard")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--profil", default=str(DEFAULT_PROFIL))
    ap.add_argument("--workdir", default="/tmp/colab_skala_work")
    ap.add_argument("--ut", default="/content/colab_skalprov_ut")
    args = ap.parse_args()

    if args.worker == "skala":
        _kor_worker_skala(args)
    elif args.worker == "vram":
        _kor_worker_vram_enkel(args)
    else:
        _kor_huvud(args)


if __name__ == "__main__":
    main()
