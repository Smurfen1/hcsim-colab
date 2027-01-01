#!/usr/bin/env python3
"""Alt 6965 + Alt 7356 (Rorelser): Universellt gångträningsskript med samtliga
hårda säkerhets- och fysikspärrar (CODEX/REALISM 4561–4566):

  - Inga `assert`-spärrar: samtliga K1/Grind 0/Warp-spärrar är explicita villkor
    och kan aldrig kopplas förbi med `python3 -O`.
  - Obligatorisk förstartsspärr: Grind 0 (inkl. CPU fot+tå-sensorprov) + K1 +
    Warp/MJX fotlast-, luftbonus- och parallellvärldsspärr före all träning.
  - Automatiskt hårt stopp med icke-noll felkod vid NaN/Inf eller Grind 1 auto-stopp
    (aldrig vidare till Grind 2 slutval eller vinnarpublicering).
  - Atomisk sparning + fullständig återstart (vikter + optimerare + exakt stegnummer +
    exakt modell-/filversion + SHA-256) med fail-closed avvisning vid versionsfel.
  - Skydd mot att underkända eller avbrutna kandidater ersätter godkända vinnare,
    utan någon tyst fallback till äldre/avstängd körväg.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import pathlib
import pickle
import signal
import sys
import time
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

REPO_ROOT = pathlib.Path(__file__).resolve().parent
KOD_DIR = REPO_ROOT / "alt6042_trex_last/kod"
sys.path.insert(0, str(KOD_DIR))

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import optax
from brax.training import acting, gradients, pmap, types as brax_types
from brax.training.acme import running_statistics, specs
from brax.training.agents.ppo import losses as ppo_losses
from brax.training.agents.ppo import train as brax_ppo
from mujoco_playground._src import wrapper as pg_wrapper

import alt4759_art_miljo as am
import colab_trana_alt4890_trex_p0_omg2 as b2
import pilot_playground_alt3716 as pp
import universell_gang_alt6965 as ug

CKPT_FORMAT_VERSION = "alt7356_ckpt_v1"
EXIT_GRIND1_AUTOSTOPP = 2
EXIT_ALLVARLIGT_FEL = 3
EXIT_AVBRUTEN_SIGNAL = 130


class _Grind1AutoStopp(Exception):
    """Avbryter träningen hårt (exit != 0) om Grind 1 slår larm med --auto-stopp."""


class _AllvarligtTraningsFel(RuntimeError):
    """Avbryter träningen hårt (exit != 0) vid NaN/Inf eller annat allvarligt tillståndsfel."""


class _SignalAvbrott(Exception):
    """Kontrollerat avbrott (SIGINT/SIGTERM eller testbrytpunkt) efter atomisk sparning."""


def _sha256_fil(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _skriv_atomiskt_bytes(mal: pathlib.Path, payload: bytes) -> str:
    """Skriver fil atomiskt med fsync + os.replace och returnerar SHA-256."""
    mal.parent.mkdir(parents=True, exist_ok=True)
    tmp = mal.with_name(f".{mal.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, mal)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    return hashlib.sha256(payload).hexdigest()


def _skriv_atomiskt_text(mal: pathlib.Path, text: str) -> str:
    return _skriv_atomiskt_bytes(mal, text.encode("utf-8"))


def _bygg_versions_fingeravtryck(
    profil: dict[str, Any],
    profil_path: pathlib.Path,
    xml_path: pathlib.Path,
    map_path: pathlib.Path,
    ref_ga_path: pathlib.Path,
    env,
    determinism: str = "standard",
    warp_graph_mode: str = "original",
) -> dict[str, Any]:
    return {
        "format_version": CKPT_FORMAT_VERSION,
        "art": str(profil["art"]["namn"]),
        "kroppsklass": str(profil["art"]["kroppsklass"]),
        "obs_dim": int(env.observation_size),
        "action_dim": int(env.action_size),
        "determinism": str(determinism),
        "warp_graph_mode": str(warp_graph_mode),
        "profil_fil": str(profil_path.name),
        "profil_sha256": _sha256_fil(profil_path),
        "xml_fil": str(xml_path.name),
        "xml_sha256": _sha256_fil(xml_path),
        "map_fil": str(map_path.name),
        "map_sha256": _sha256_fil(map_path),
        "ref_ga_fil": str(ref_ga_path.name),
        "ref_ga_sha256": _sha256_fil(ref_ga_path),
        "kod_sha256": {
            "alt4759_art_miljo.py": _sha256_fil(KOD_DIR / "alt4759_art_miljo.py"),
            "miljo_gemensam.py": _sha256_fil(KOD_DIR / "miljo_gemensam.py"),
            "pilot_playground_alt3716.py": _sha256_fil(KOD_DIR / "pilot_playground_alt3716.py"),
            "universell_gang_alt6965.py": _sha256_fil(KOD_DIR / "universell_gang_alt6965.py"),
            "trana_universell_gang.py": _sha256_fil(pathlib.Path(__file__).resolve()),
        },
    }


def _host_tree(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: np.asarray(x), tree)


def _device_tree(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: jp.asarray(x), tree)


def _uint64_fran_int(val: int) -> brax_types.UInt64:
    v = int(val)
    if v < 0:
        raise ValueError(f"Negativt stegnummer ej tillåtet: {v}")
    return brax_types.UInt64(hi=np.uint32(v >> 32), lo=np.uint32(v & 0xFFFFFFFF))


def spara_aterstart_checkpoint(
    ckpt_path: pathlib.Path,
    manifest_path: pathlib.Path,
    training_state_host: brax_ppo.TrainingState,
    local_key_host: np.ndarray,
    epoch_idx: int,
    env_steps: int,
    target_timesteps: int,
    version_info: dict[str, Any],
    best_rew: float,
    best_step: int,
    hist: list[dict[str, Any]],
    grind1_korda: list[int],
    kandidater: list[tuple[str, str]],
    env_state_leaves: list[np.ndarray],
    grind1_fall_i_rad: int = 0,
    grind1_log: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Sparar fullständigt träningstillstånd (vikter + optimerare + normalizer + env_state + fallhistorik + steg + version) atomiskt."""
    ug.validera_andliga_varden(training_state_host.params, "ckpt.params")
    ug.validera_andliga_varden(training_state_host.normalizer_params, "ckpt.normalizer_params")
    ug.validera_andliga_varden(training_state_host.optimizer_state, "ckpt.optimizer_state")
    if not env_state_leaves:
        raise _AllvarligtTraningsFel("STOPP CHECKPOINT: env_state_leaves saknas vid sparning")
    if int(env_steps) < 0:
        raise _AllvarligtTraningsFel(f"Ogiltigt stegnummer vid sparning: {env_steps}")

    payload_obj = {
        "format_version": CKPT_FORMAT_VERSION,
        "version": version_info,
        "env_steps": int(env_steps),
        "epoch_idx": int(epoch_idx),
        "target_timesteps": int(target_timesteps),
        "params": _host_tree(training_state_host.params),
        "normalizer_params": _host_tree(training_state_host.normalizer_params),
        "optimizer_state": _host_tree(training_state_host.optimizer_state),
        "env_state_leaves": [np.asarray(x) for x in env_state_leaves],
        "local_key": np.asarray(local_key_host),
        "best_rew": float(best_rew),
        "best_step": int(best_step),
        "hist": list(hist),
        "grind1_korda": sorted(int(x) for x in grind1_korda),
        "grind1_fall_i_rad": int(grind1_fall_i_rad),
        "grind1_log": list(grind1_log) if grind1_log is not None else [],
        "kandidater": list(kandidater),
    }
    raw_bytes = pickle.dumps(payload_obj, protocol=pickle.HIGHEST_PROTOCOL)
    ckpt_sha = _skriv_atomiskt_bytes(ckpt_path, raw_bytes)
    manifest = {
        "format_version": CKPT_FORMAT_VERSION,
        "ckpt_fil": str(ckpt_path.name),
        "ckpt_sha256": ckpt_sha,
        "ckpt_bytes": len(raw_bytes),
        "env_steps": int(env_steps),
        "epoch_idx": int(epoch_idx),
        "target_timesteps": int(target_timesteps),
        "version": version_info,
    }
    _skriv_atomiskt_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def las_och_validera_aterstart_checkpoint(
    ckpt_path: pathlib.Path,
    manifest_path: pathlib.Path,
    forvantad_version: dict[str, Any],
) -> dict[str, Any]:
    """Fail-closed återläsning av fullständig checkpoint: verifierar manifest, SHA-256, version, optimerare & ändlighet."""
    if not ckpt_path.is_file():
        raise RuntimeError(f"STOPP ÅTERSTART: Checkpointfil saknas: {ckpt_path}")
    if not manifest_path.is_file():
        raise RuntimeError(f"STOPP ÅTERSTART: Manifestfil saknas: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"STOPP ÅTERSTART: Korrupt manifest {manifest_path}: {exc}") from exc

    if manifest.get("format_version") != CKPT_FORMAT_VERSION:
        raise RuntimeError(
            f"STOPP ÅTERSTART: Fel manifest-formatversion {manifest.get('format_version')!r} != {CKPT_FORMAT_VERSION!r}"
        )
    faktisk_sha = _sha256_fil(ckpt_path)
    if faktisk_sha != str(manifest.get("ckpt_sha256", "")):
        raise RuntimeError(
            f"STOPP ÅTERSTART: SHA-256-avvikelse i checkpoint {ckpt_path}: "
            f"faktisk={faktisk_sha} != manifest={manifest.get('ckpt_sha256')}"
        )
    try:
        with open(ckpt_path, "rb") as f:
            obj = pickle.load(f)
    except Exception as exc:
        raise RuntimeError(f"STOPP ÅTERSTART: Kunde inte läsa korrupt checkpoint {ckpt_path}: {exc}") from exc

    if not isinstance(obj, dict):
        raise RuntimeError("STOPP ÅTERSTART: Checkpoint saknar giltig dictionary-struktur")
    if obj.get("format_version") != CKPT_FORMAT_VERSION:
        raise RuntimeError(
            f"STOPP ÅTERSTART: Fel checkpoint-formatversion {obj.get('format_version')!r} != {CKPT_FORMAT_VERSION!r}"
        )

    # Strikt versionskontroll: minsta avvikelse i XML, profil, mappning, ref_ga, kod eller dimension -> HÅRT STOPP!
    ckpt_ver = obj.get("version")
    man_ver = manifest.get("version")
    if ckpt_ver != man_ver:
        raise RuntimeError("STOPP ÅTERSTART: Version i checkpoint matchar inte manifestet")
    if ckpt_ver != forvantad_version:
        avvikelser = []
        for k in sorted(set(forvantad_version) | set(ckpt_ver or {})):
            if (ckpt_ver or {}).get(k) != forvantad_version.get(k):
                avvikelser.append(f"{k}: ckpt={(ckpt_ver or {}).get(k)!r} != nu={forvantad_version.get(k)!r}")
        raise RuntimeError(
            "STOPP ÅTERSTART: Versionsfel mellan sparad checkpoint och aktuell modell/kod: "
            + "; ".join(avvikelser)
        )

    for krav_nyckel in ("params", "normalizer_params", "optimizer_state", "env_state_leaves", "env_steps", "epoch_idx", "local_key", "grind1_fall_i_rad"):
        if krav_nyckel not in obj or obj[krav_nyckel] is None:
            raise RuntimeError(f"STOPP ÅTERSTART: Checkpoint saknar obligatoriskt fält '{krav_nyckel}'")
    if not isinstance(obj["env_state_leaves"], list) or len(obj["env_state_leaves"]) == 0:
        raise RuntimeError("STOPP ÅTERSTART: Checkpoint saknar giltig lista 'env_state_leaves'")
    if int(obj["env_steps"]) != int(manifest.get("env_steps", -1)):
        raise RuntimeError(
            f"STOPP ÅTERSTART: Stegnummer avviker mellan checkpoint ({obj['env_steps']}) och manifest ({manifest.get('env_steps')})"
        )
    if int(obj["env_steps"]) < 0 or int(obj["epoch_idx"]) < 0:
        raise RuntimeError(f"STOPP ÅTERSTART: Ogiltigt steg/epok: step={obj['env_steps']} epoch={obj['epoch_idx']}")

    ug.validera_andliga_varden(obj["params"], "aterstart.params")
    ug.validera_andliga_varden(obj["normalizer_params"], "aterstart.normalizer_params")
    ug.validera_andliga_varden(obj["optimizer_state"], "aterstart.optimizer_state")
    return obj


def publicera_godkand_vinnare(
    vinnare_mal: pathlib.Path,
    manifest_mal: pathlib.Path,
    g2: dict[str, Any] | None,
    *,
    avbruten: bool,
    forstart_ok: bool,
    version_info: dict[str, Any],
) -> dict[str, Any]:
    """Skyddar godkänd vinnarfil: underkänd eller avbruten kandidat får ALDRIG ersätta en godkänd modell."""
    befintlig_sha = _sha256_fil(vinnare_mal) if vinnare_mal.is_file() else None
    befintlig_poang = None
    if manifest_mal.is_file():
        try:
            bef_man = json.loads(manifest_mal.read_text(encoding="utf-8"))
            if bef_man.get("godkand") is True:
                befintlig_poang = float(bef_man.get("poang_100", 0.0))
        except Exception:
            befintlig_poang = None

    def _avvisa(orsak: str) -> dict[str, Any]:
        print(f"  [VINNARSKYDD] Publicerar EJ ny vinnare: {orsak}", flush=True)
        return {
            "publicerad": False,
            "orsak": orsak,
            "vinnare_fil": str(vinnare_mal),
            "befintlig_sha256": befintlig_sha,
            "ny_sha256": _sha256_fil(vinnare_mal) if vinnare_mal.is_file() else None,
        }

    if avbruten:
        return _avvisa("Körningen avbröts eller stoppades i förtid")
    if not forstart_ok:
        return _avvisa("Förstartsspärrarna var inte 100 % godkända")
    if not isinstance(g2, dict) or not g2.get("grind2_godkand", False):
        return _avvisa("Grind 2 är EJ godkänd")

    vinnare = g2.get("vinnare")
    kand_map = g2.get("kandidater", {})
    if not vinnare or vinnare not in kand_map:
        return _avvisa("Saknar giltig vinnare i Grind 2")
    kdata = kand_map[vinnare]
    if kdata.get("fallen", True) or not kdata.get("stopp_godkand", False):
        return _avvisa(f"Kandidat '{vinnare}' klarade inte fall-/stoppkraven")
    poang = float(kdata.get("poang_100", 0.0))
    if not math.isfinite(poang) or poang <= 0.0:
        return _avvisa(f"Kandidat '{vinnare}' har ogiltig poäng {poang}")
    if befintlig_sha is not None and befintlig_poang is not None and poang < befintlig_poang:
        return _avvisa(
            f"Ny godkänd kandidat ({poang:.2f}) slår inte redan godkänd vinnare ({befintlig_poang:.2f}) — behåller befintlig"
        )

    v_pkl = pathlib.Path(str(kdata.get("pkl", "")))
    if not v_pkl.is_file():
        return _avvisa(f"Vinnarkandidatens fil saknas: {v_pkl}")
    raw_bytes = v_pkl.read_bytes()
    try:
        v_params = pickle.loads(raw_bytes)
        ug.validera_andliga_varden(v_params, f"vinnare.{vinnare}")
    except Exception as exc:
        return _avvisa(f"Vinnarkandidat '{vinnare}' har korrupta eller icke-ändliga vikter: {exc}")

    ny_sha = _skriv_atomiskt_bytes(vinnare_mal, raw_bytes)
    man = {
        "godkand": True,
        "vinnare": vinnare,
        "poang_100": poang,
        "kalla_pkl": str(v_pkl),
        "vinnare_sha256": ny_sha,
        "version": version_info,
    }
    _skriv_atomiskt_text(manifest_mal, json.dumps(man, indent=2, ensure_ascii=False))
    print(f"  [GRIND 2 VINNARE PUBLICERAD] {vinnare} ({poang:.2f}/100) -> {vinnare_mal.name} (sha256={ny_sha[:12]})", flush=True)
    return {
        "publicerad": True,
        "vinnare": vinnare,
        "poang_100": poang,
        "vinnare_fil": str(vinnare_mal),
        "befintlig_sha256": befintlig_sha,
        "ny_sha256": ny_sha,
    }


def _konfigurera_och_verifiera_warp_lage(
    envs: list[tuple[str, Any]],
    mjx_impl: str,
    determinism: str,
    warp_graph_mode: str,
) -> dict[str, Any]:
    """Håkans beslut 2027-01-01 21:39: tydlig, verifierbar omkopplare före JAX-kompilering.

    - determinism='standard': ordinarie snabbläge (NONE=0) för långträning.
    - determinism='all': Warp DeterminismType.ALL i både träning och utvärdering (felsökning/exakt kontroll).
    - warp_graph_mode='staged_ex': Warp WARP_STAGED_EX (minnessparande mellanlagring vid behov).
    Avbryter (fail-closed) om valt läge saknas eller inte läses tillbaka exakt.
    """
    det = str(determinism).strip().lower()
    gm = str(warp_graph_mode).strip().lower()
    if det not in ("standard", "all"):
        raise RuntimeError(f"STOPP: Ogiltig --determinism '{determinism}' (tillåtet: standard, all)")
    if gm not in ("original", "staged_ex"):
        raise RuntimeError(f"STOPP: Ogiltig --warp-graph-mode '{warp_graph_mode}' (tillåtet: original, staged_ex)")
    if mjx_impl != "warp":
        if det == "all" or gm == "staged_ex":
            raise RuntimeError(f"STOPP: --determinism={det} / --warp-graph-mode={gm} kräver --mjx-impl warp")
        return {"determinism": det, "deterministic_mask": None, "warp_graph_mode": gm}

    import mujoco.mjx.third_party.mujoco_warp as _mjw
    import warp as _wp

    if det == "all":
        det_val = int(_mjw.DeterminismType.ALL.value)
        if det_val == 0:
            raise RuntimeError("STOPP: DeterminismType.ALL gav ogiltigt värde 0")
    else:
        det_val = int(_mjw.DeterminismType.NONE.value)

    gm_target = _wp.JaxCallableGraphMode.WARP_STAGED_EX if gm == "staged_ex" else None
    verifierad = {}
    for etikett, e in envs:
        repl: dict[str, Any] = {"opt._impl.deterministic": det_val}
        if gm_target is not None:
            repl["opt._impl.graph_mode"] = gm_target
        e._mjx_model = e._mjx_model.tree_replace(repl)
        got_det = int(e._mjx_model.opt._impl.deterministic)
        if got_det != det_val:
            raise RuntimeError(
                f"STOPP DETERMINISM-KONTROLL ({etikett}): satte {det_val} ({det}), läste tillbaka {got_det}"
            )
        got_gm = e._mjx_model.opt._impl.graph_mode
        if gm_target is not None and got_gm != gm_target:
            raise RuntimeError(
                f"STOPP GRAPH-MODE-KONTROLL ({etikett}): satte {gm_target}, läste tillbaka {got_gm}"
            )
        verifierad[etikett] = {"deterministic_mask": got_det, "graph_mode": str(got_gm)}
    return {
        "determinism": det,
        "deterministic_mask": det_val,
        "warp_graph_mode": gm,
        "miljoer": verifierad,
    }


def _bygg_env_fran_profil(profil: dict, mjx_impl: str, determinism: str = "standard", warp_graph_mode: str = "original"):
    p_dir = pathlib.Path(profil["_profil_dir"])
    art = profil["art"]
    m_auto = profil["auto_uppmatt_ur_glb"]
    h = profil["_harlett"]
    fs = profil.get("fartspann", {})
    tr = profil.get("traning", {})

    def _res(rel: str) -> pathlib.Path:
        cand = pathlib.Path(rel)
        if cand.is_absolute():
            return cand
        for base in (p_dir, REPO_ROOT):
            if (base / cand).exists():
                return (base / cand).resolve()
        return (p_dir / cand).resolve()

    xml_path = _res(art["xml"])
    map_path = _res(art["mappning"])
    ref_ga_path = _res(art["ref_ga"])
    if not xml_path.is_file():
        raise FileNotFoundError(f"STOPP: Saknar XML: {xml_path}")
    if not map_path.is_file():
        raise FileNotFoundError(f"STOPP: Saknar mappning: {map_path}")
    if not ref_ga_path.is_file():
        raise FileNotFoundError(f"STOPP: Saknar ref_ga: {ref_ga_path}")

    map_doc = json.loads(map_path.read_text(encoding="utf-8"))
    map_doc["xml"] = str(xml_path)
    map_doc["xml_path"] = str(xml_path)
    map_doc["massa_kg"] = float(m_auto["massa_kg"])
    map_doc["hoft_hojd_m"] = float(m_auto["hoft_hojd_m"])

    ar_fyr = bool(h["ar_fyrbent"])
    sim_dt = float(tr.get("sim_dt", 0.002 if float(m_auto["massa_kg"]) >= 25.0 else 0.001))
    ctrl_dt = float(tr.get("ctrl_dt", 0.02))
    wz_max = float(fs.get("svang_max_rad_s", 0.30))
    v_min = max(0.25, round(0.75 * float(h["v_kryp"]), 3))
    v_max = float(h["v_max"])
    v_skritt = float(h["v_skritt"])
    v_rask = float(h["v_rask"])

    cfg_kw = dict(
        ar_fyrbent=ar_fyr,
        v_min=v_min,
        v_max=v_max,
        sim_dt=sim_dt,
        ctrl_dt=ctrl_dt,
        wz_max=wz_max,
        cmd_v_norm=float(tr.get("cmd_v_norm", max(1.0, round(v_max, 2)))),
        aktivera_knuff=True,
        knuff_min=float(tr.get("knuff_min", 0.30)),
        knuff_max=float(tr.get("knuff_max", 0.65)),
        knuff_prob=float(tr.get("knuff_prob", 0.35)),
        v_rask_cmd=v_rask,
        mjx_impl=mjx_impl,
        naconmax=int(tr.get("naconmax", 32768)),
        njmax=int(tr.get("njmax", 160)),
        bevara_xml_forcerange=True,
        p01_alla_arter=True,
        solref_kontakt_t=float(h["solref_t"]),
        solref_kontakt_zeta=float(h["solref_zeta"]),
        zfix_v2=True,
        feet_slip_mult=float(tr.get("feet_slip_mult", 1.15)),
        jnt_lim_mult=float(tr.get("jnt_lim_mult", 1.35)),
        glid_frekv_w=float(tr.get("glid_frekv_w", 6.0 if ar_fyr else 0.0)),
        glid_kant_w=float(tr.get("glid_kant_w", 0.5 if ar_fyr else 0.0)),
        fyrbent_rak_w=float(tr.get("fyrbent_rak_w", 12.0 if ar_fyr else 0.0)),
        fyrbent_hoft_hojd_w=float(tr.get("fyrbent_hoft_hojd_w", 10.0 if ar_fyr else 0.0)),
        fyrbent_rygg_stod=bool(ar_fyr),
        fyrbent_flyg_kostnad=float(tr.get("fyrbent_flyg_kostnad", 35.0 if ar_fyr else 0.0)),
        alt6712_hals_stab=True,
        alt6712_blick_prob=float(tr.get("blick_prob", 0.25)),
        huvud_blick_stab_w=float(tr.get("huvud_blick_stab_w", 5.0)),
        lugn_rygg_ref_max_rad=float(tr.get("lugn_rygg_ref_max_rad", 0.025)),
        alt6838_tramp_w=14.0,
        alt6838_stilla_w=6.0,
        alt6842_sving_w=4.0,
        alt6842_hoft_ryck_w=8.0,
        alt6867_enfot_w=float(tr.get("alt6867_enfot_w", 32.0 if ar_fyr else 0.0)),
        alt6867_trefot_w=float(tr.get("alt6867_trefot_w", 14.0 if ar_fyr else 0.0)),
        alt6867_roll_w=float(tr.get("alt6867_roll_w", 14.0 if ar_fyr else 0.0)),
        alt6867_duns_w=float(tr.get("alt6867_duns_w", 12.0 if ar_fyr else 0.0)),
        alt6867_frigang_w=float(tr.get("alt6867_frigang_w", 14.0 if ar_fyr else 0.0)),
        alt6867_elefant_fas=bool(h["elefant_fas"]),
        alt6956_fart_stod=bool(ar_fyr),
        alt6965_universell=True,
        alt6965_v_kryp=float(h["v_kryp"]),
        alt6965_v_skritt=v_skritt,
        alt6965_v_rask=v_rask,
        alt6965_z_lyft_fram=float(h["z_lyft_fram_m"]),
        alt6965_z_lyft_bak=float(h["z_lyft_bak_m"]),
        alt7141_dynamisk_broms=bool(tr.get("dynamisk_broms", False)),
        alt7155_helkroppsbalans=bool(tr.get("helkroppsbalans", False)),
        alt7216_maxformaga=bool(tr.get("maxformaga_alt7216", False)),
        alt7216_r2=bool(tr.get("alt7216_r2", False)),
        alt7220_polering=bool(tr.get("alt7220_polering", False)),
        alt7247_kryp_svans=bool(tr.get("alt7247_kryp_svans", False)),
        alt7247_v3_robust=bool(tr.get("alt7247_v3_robust", False)),
        alt7250_r3_genombrott=bool(tr.get("alt7250_r3_genombrott", False)),
        alt7251_r4_perfekt=bool(tr.get("alt7251_r4_perfekt", False)),
        alt7268_r8_perfekt=bool(tr.get("alt7268_r8_perfekt", False)),
    )
    cfg_train = am.make_alt4759_art_config(**cfg_kw)
    cfg_eval_kw = dict(cfg_kw)
    cfg_eval_kw["aktivera_knuff"] = False
    cfg_eval_kw["v_min"] = v_skritt
    cfg_eval_kw["v_max"] = v_skritt
    cfg_eval_kw["wz_max"] = 0.0
    cfg_eval_kw["alt6965_v_kryp"] = v_skritt
    cfg_eval_kw["alt6965_v_rask"] = v_skritt
    cfg_eval = am.make_alt4759_art_config(**cfg_eval_kw)

    env = am.Alt4759ArtEnv(map_doc, cfg_train, ref_ga_path=str(ref_ga_path), anvand_ref_residual=True)
    eval_env = am.Alt4759ArtEnv(map_doc, cfg_eval, ref_ga_path=str(ref_ga_path), anvand_ref_residual=True)
    warp_info = _konfigurera_och_verifiera_warp_lage(
        [("train", env), ("eval", eval_env)],
        mjx_impl=mjx_impl,
        determinism=determinism,
        warp_graph_mode=warp_graph_mode,
    )
    print(f"  [WARP-LÄGE] Verifierat före kompilering: {warp_info}", flush=True)
    return env, eval_env, map_doc, xml_path, ref_ga_path


def _trana_ppo_med_aterstart(
    *,
    environment,
    eval_env,
    wrap_env_fn,
    network_factory,
    num_timesteps: int,
    num_evals: int,
    episode_length: int,
    unroll_length: int,
    batch_size: int,
    num_minibatches: int,
    num_updates_per_batch: int,
    discounting: float,
    learning_rate: float,
    entropy_cost: float,
    num_envs: int,
    num_eval_envs: int,
    seed: int,
    restore_params: Any | None,
    aterstart_obj: dict[str, Any] | None,
    ckpt_path: pathlib.Path,
    manifest_path: pathlib.Path,
    version_info: dict[str, Any],
    policy_params_fn,
    progress_fn,
    meta_state: dict[str, Any],
    stoppa_efter_epoker: int = 0,
):
    """Kör Brax PPO med komplett atomisk checkpointing (vikter + Adam-optimerare + steg) & NaN/Inf-spärr."""
    if (batch_size * num_minibatches) % num_envs != 0:
        raise ValueError(
            f"STOPP PPO-KONFIG: batch_size*num_minibatches ({batch_size * num_minibatches}) "
            f"måste vara delbart med num_envs ({num_envs})"
        )

    local_devices_to_use = jax.local_device_count()
    if num_envs % local_devices_to_use != 0:
        raise ValueError(f"STOPP PPO-KONFIG: num_envs ({num_envs}) ej delbart med GPU-antal ({local_devices_to_use})")

    env_step_per_training_step = batch_size * unroll_length * num_minibatches
    num_evals_after_init = max(num_evals - 1, 1)
    num_training_steps_per_epoch = int(
        np.ceil(num_timesteps / (num_evals_after_init * env_step_per_training_step))
    )
    if num_training_steps_per_epoch < 1:
        num_training_steps_per_epoch = 1

    key = jax.random.PRNGKey(seed)
    global_key, local_key = jax.random.split(key)
    key_policy, key_value = jax.random.split(global_key)
    local_key, key_env, eval_key = jax.random.split(local_key, 3)
    key_envs = jax.random.split(key_env, num_envs)
    key_envs = jp.reshape(key_envs, (local_devices_to_use, -1) + key_envs.shape[1:])

    wrapped_env = wrap_env_fn(environment, episode_length=episode_length, action_repeat=1)
    reset_fn = jax.pmap(wrapped_env.reset)
    env_state = reset_fn(key_envs)

    obs_shape = jax.tree_util.tree_map(lambda x: specs.Array(x.shape[-1:], jp.dtype("float32")), env_state.obs)
    obs_size_net = int(environment.observation_size)
    normalize = running_statistics.normalize
    ppo_network = network_factory(
        obs_size_net,
        environment.action_size,
        preprocess_observations_fn=normalize,
    )
    make_policy = ppo_losses.ppo_networks.make_inference_fn(ppo_network)
    optimizer = optax.adam(learning_rate=learning_rate)

    loss_fn = functools.partial(
        ppo_losses.compute_ppo_loss,
        ppo_network=ppo_network,
        entropy_cost=entropy_cost,
        discounting=discounting,
        reward_scaling=1.0,
        gae_lambda=0.95,
        clipping_epsilon=0.3,
        normalize_advantage=True,
    )
    gradient_update_fn = gradients.gradient_update_fn(
        loss_fn, optimizer, pmap_axis_name="i", has_aux=True
    )

    def minibatch_step(carry, data, normalizer_params):
        optimizer_state, params, key_m = carry
        key_m, key_loss = jax.random.split(key_m)
        (_, metrics), params, optimizer_state = gradient_update_fn(
            params, normalizer_params, data, key_loss, optimizer_state=optimizer_state
        )
        return (optimizer_state, params, key_m), metrics

    def sgd_step(carry, unused_t, data, normalizer_params):
        optimizer_state, params, key_s = carry
        key_s, key_perm, key_grad = jax.random.split(key_s, 3)

        def convert_data(x):
            x = jax.random.permutation(key_perm, x)
            return jp.reshape(x, (num_minibatches, -1) + x.shape[1:])

        shuffled = jax.tree_util.tree_map(convert_data, data)
        (optimizer_state, params, _), metrics = jax.lax.scan(
            functools.partial(minibatch_step, normalizer_params=normalizer_params),
            (optimizer_state, params, key_grad),
            shuffled,
            length=num_minibatches,
        )
        return (optimizer_state, params, key_s), metrics

    def training_step(carry, unused_t):
        training_state, state, key_t = carry
        key_sgd, key_unroll, new_key = jax.random.split(key_t, 3)
        policy = make_policy((
            training_state.normalizer_params,
            training_state.params.policy,
            training_state.params.value,
        ))

        def f_unroll(c_u, unused_u):
            cur_st, cur_k = c_u
            cur_k, nxt_k = jax.random.split(cur_k)
            nxt_st, data_u = acting.generate_unroll(
                wrapped_env,
                cur_st,
                policy,
                cur_k,
                unroll_length,
                extra_fields=("truncation", "episode_metrics", "episode_done"),
            )
            return (nxt_st, nxt_k), data_u

        (state, _), data = jax.lax.scan(
            f_unroll,
            (state, key_unroll),
            (),
            length=(batch_size * num_minibatches) // num_envs,
        )
        data = jax.tree_util.tree_map(lambda x: jp.swapaxes(x, 1, 2), data)
        data = jax.tree_util.tree_map(lambda x: jp.reshape(x, (-1,) + x.shape[2:]), data)

        normalizer_params = running_statistics.update(
            training_state.normalizer_params,
            data.observation,
            pmap_axis_name="i",
        )
        (optimizer_state, params, _), metrics = jax.lax.scan(
            functools.partial(sgd_step, data=data, normalizer_params=normalizer_params),
            (training_state.optimizer_state, training_state.params, key_sgd),
            (),
            length=num_updates_per_batch,
        )
        # Spåra icke-ändliga värden direkt i rollout-data
        rollout_icke_andlig = (
            jp.any(~jp.isfinite(data.observation))
            | jp.any(~jp.isfinite(data.reward))
            | jp.any(~jp.isfinite(data.action))
        ).astype(jp.float32)
        metrics = dict(metrics)
        metrics["rollout_icke_andlig"] = rollout_icke_andlig

        new_training_state = brax_ppo.TrainingState(
            optimizer_state=optimizer_state,
            params=params,
            normalizer_params=normalizer_params,
            env_steps=training_state.env_steps + env_step_per_training_step,
        )
        return (new_training_state, state, new_key), metrics

    def training_epoch(training_state, state, key_e):
        (training_state, state, _), loss_metrics = jax.lax.scan(
            training_step,
            (training_state, state, key_e),
            (),
            length=num_training_steps_per_epoch,
        )
        loss_metrics = jax.tree_util.tree_map(jp.mean, loss_metrics)
        return training_state, state, loss_metrics

    training_epoch = jax.pmap(training_epoch, axis_name="i", donate_argnums=(0, 1))

    init_params = ppo_losses.PPONetworkParams(
        policy=ppo_network.policy_network.init(key_policy),
        value=ppo_network.value_network.init(key_value),
    )
    training_state = brax_ppo.TrainingState(
        optimizer_state=optimizer.init(init_params),
        params=init_params,
        normalizer_params=running_statistics.init_state(obs_shape),
        env_steps=_uint64_fran_int(0),
    )

    start_epoch = 0
    current_step = 0
    if aterstart_obj is not None:
        training_state = brax_ppo.TrainingState(
            optimizer_state=_device_tree(aterstart_obj["optimizer_state"]),
            params=_device_tree(aterstart_obj["params"]),
            normalizer_params=_device_tree(aterstart_obj["normalizer_params"]),
            env_steps=_uint64_fran_int(int(aterstart_obj["env_steps"])),
        )
        local_key = jp.asarray(aterstart_obj["local_key"])
        start_epoch = int(aterstart_obj["epoch_idx"])
        current_step = int(aterstart_obj["env_steps"])
        # Punkt 5 (REALISM realism-1905): återställ exakt env_state (samtliga pågående fysikmiljöer inkl. qpos/qvel/info/rng)!
        tpl_leaves, env_treedef = jax.tree_util.tree_flatten(env_state)
        saved_leaves = aterstart_obj["env_state_leaves"]
        if len(saved_leaves) != len(tpl_leaves):
            raise RuntimeError(
                f"STOPP ÅTERSTART: env_state bladantal avviker ({len(saved_leaves)} != {len(tpl_leaves)})"
            )
        restored_leaves = []
        for idx_l, (arr_s, arr_t) in enumerate(zip(saved_leaves, tpl_leaves)):
            a_np = np.asarray(arr_s)
            if tuple(a_np.shape) != tuple(arr_t.shape):
                raise RuntimeError(
                    f"STOPP ÅTERSTART: env_state blad {idx_l} shape avviker ({a_np.shape} != {arr_t.shape})"
                )
            restored_leaves.append(jp.asarray(a_np, dtype=arr_t.dtype))
        env_state = jax.pmap(lambda x: x)(jax.tree_util.tree_unflatten(env_treedef, restored_leaves))
        env_step_arr = np.asarray(env_state.info["step"]) if isinstance(env_state.info, dict) and "step" in env_state.info else np.array([-1])
        print(
            f"  [ÅTERSTART VERIFIERAD] Återställde vikter + Adam-optimerare + normalizer + env_state "
            f"(leaves={len(restored_leaves)}, env_step_range=[{int(np.min(env_step_arr))},{int(np.max(env_step_arr))}]) "
            f"vid exakt steg={current_step:,d} (epok {start_epoch}/{num_evals_after_init}, fall_i_rad={int(aterstart_obj.get('grind1_fall_i_rad', 0))})",
            flush=True,
        )
    elif restore_params is not None:
        training_state = training_state.replace(
            normalizer_params=restore_params[0],
            params=training_state.params.replace(policy=restore_params[1], value=restore_params[2]),
        )

    training_state = jax.device_put_replicated(training_state, jax.local_devices()[:local_devices_to_use])

    wrapped_eval = wrap_env_fn(eval_env, episode_length=episode_length, action_repeat=1)
    evaluator = acting.Evaluator(
        wrapped_eval,
        functools.partial(make_policy, deterministic=False),
        num_eval_envs=num_eval_envs,
        episode_length=episode_length,
        action_repeat=1,
        key=eval_key,
    )

    def _unpmap(x):
        return jax.tree_util.tree_map(lambda a: a[0], x)

    def _kontrollera_andlighet(ts_single: brax_ppo.TrainingState, tr_metrics: dict[str, Any], ev_metrics: dict[str, Any]):
        try:
            ug.validera_andliga_varden(_host_tree(ts_single.params), "training_state.params")
            ug.validera_andliga_varden(_host_tree(ts_single.normalizer_params), "training_state.normalizer_params")
            ug.validera_andliga_varden(_host_tree(ts_single.optimizer_state), "training_state.optimizer_state")
            ug.validera_andliga_varden(tr_metrics, "training_metrics")
            ug.validera_andliga_varden(ev_metrics, "eval_metrics")
        except RuntimeError as exc:
            raise _AllvarligtTraningsFel(str(exc)) from exc
        if float(tr_metrics.get("training/rollout_icke_andlig", 0.0)) > 0.0:
            raise _AllvarligtTraningsFel("STOPP NaN/Inf upptäckt i rollout (obs/reward/action)!")
        for k_m, v_m in ev_metrics.items():
            if "icke_andlig" in str(k_m) and float(v_m) > 0.0:
                raise _AllvarligtTraningsFel(f"STOPP NaN/Inf upptäckt i utvärdering ({k_m}={v_m})!")

    # Ren signalhantering så SIGINT/SIGTERM sparar atomisk checkpoint innan avslut
    signal_stopp = {"triggad": False, "signum": None}
    gammal_sigint = signal.getsignal(signal.SIGINT)
    gammal_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(signum, _frame):
        signal_stopp["triggad"] = True
        signal_stopp["signum"] = signum

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    metrics: dict[str, Any] = {}
    epoker_korda_nu = 0
    try:
        # Initial eval + checkpoint endast vid nystart (inte vid återstart där steg > 0 redan är sparat)
        if aterstart_obj is None:
            ts0 = _unpmap(training_state)
            params0 = (ts0.normalizer_params, ts0.params.policy, ts0.params.value)
            metrics = evaluator.run_evaluation(params0, training_metrics={})
            _kontrollera_andlighet(ts0, {}, metrics)
            meta_state["last_step"] = current_step
            policy_params_fn(current_step, make_policy, params0)
            progress_fn(current_step, metrics)
            spara_aterstart_checkpoint(
                ckpt_path,
                manifest_path,
                ts0,
                np.asarray(local_key),
                epoch_idx=0,
                env_steps=current_step,
                target_timesteps=num_timesteps,
                version_info=version_info,
                best_rew=meta_state["best_rew"],
                best_step=meta_state["best_step"],
                hist=meta_state["hist"],
                grind1_korda=list(meta_state["grind1_korda"]),
                kandidater=meta_state["kandidater"],
                env_state_leaves=[np.asarray(x) for x in jax.tree_util.tree_leaves(env_state)],
                grind1_fall_i_rad=int(meta_state["grind1_fall_i_rad"]),
                grind1_log=list(meta_state["grind1_log"]),
            )

        for it in range(start_epoch, num_evals_after_init):
            if current_step >= num_timesteps:
                break
            epoch_key, local_key = jax.random.split(local_key)
            epoch_keys = jax.random.split(epoch_key, local_devices_to_use)
            t_ep = time.time()
            training_state, env_state, raw_tr_metrics = training_epoch(training_state, env_state, epoch_keys)
            raw_tr_metrics = jax.tree_util.tree_map(jp.mean, raw_tr_metrics)
            jax.tree_util.tree_map(lambda x: x.block_until_ready(), raw_tr_metrics)
            ep_tid = max(1e-6, time.time() - t_ep)
            tr_metrics = {f"training/{k}": float(v) for k, v in raw_tr_metrics.items()}
            tr_metrics["training/sps"] = (num_training_steps_per_epoch * env_step_per_training_step) / ep_tid

            ts_single = _unpmap(training_state)
            current_step = int(ts_single.env_steps)
            meta_state["last_step"] = current_step
            params_cur = (ts_single.normalizer_params, ts_single.params.policy, ts_single.params.value)
            metrics = evaluator.run_evaluation(params_cur, training_metrics=tr_metrics)
            _kontrollera_andlighet(ts_single, tr_metrics, metrics)

            policy_params_fn(current_step, make_policy, params_cur)
            progress_fn(current_step, metrics)
            epoker_korda_nu += 1

            # Atomisk fullständig sparning efter varje fullbordad epok -> noll förlorade steg!
            spara_aterstart_checkpoint(
                ckpt_path,
                manifest_path,
                ts_single,
                np.asarray(local_key),
                epoch_idx=it + 1,
                env_steps=current_step,
                target_timesteps=num_timesteps,
                version_info=version_info,
                best_rew=meta_state["best_rew"],
                best_step=meta_state["best_step"],
                hist=meta_state["hist"],
                grind1_korda=list(meta_state["grind1_korda"]),
                kandidater=meta_state["kandidater"],
                env_state_leaves=[np.asarray(x) for x in jax.tree_util.tree_leaves(env_state)],
                grind1_fall_i_rad=int(meta_state["grind1_fall_i_rad"]),
                grind1_log=list(meta_state["grind1_log"]),
            )

            if signal_stopp["triggad"]:
                raise _SignalAvbrott(f"Mottog signal {signal_stopp['signum']} efter sparat steg {current_step:,d}")
            if stoppa_efter_epoker > 0 and epoker_korda_nu >= stoppa_efter_epoker:
                raise _SignalAvbrott(
                    f"Kontrollerat avbrottsprov efter {epoker_korda_nu} epoker vid exakt sparat steg {current_step:,d}"
                )
    finally:
        signal.signal(signal.SIGINT, gammal_sigint)
        signal.signal(signal.SIGTERM, gammal_sigterm)

    if current_step < num_timesteps:
        raise _AllvarligtTraningsFel(
            f"Träning avslutades i förtid: current_step={current_step} < target_timesteps={num_timesteps}"
        )
    ts_final = _unpmap(training_state)
    params_final = (ts_final.normalizer_params, ts_final.params.policy, ts_final.params.value)
    return make_policy, params_final, metrics, current_step


def main():
    ap = argparse.ArgumentParser(description="Alt 6965/7356 — Härdad gångträning (Grind 0/1/2 + återstart + spärrar)")
    ap.add_argument("--profil", required=True, help="Sökväg till <art>_gang_profil.toml")
    ap.add_argument("--endast-grind0", action="store_true", help="Kör enbart förstartsspärrarna (Grind 0 + K1 + fotlast)")
    ap.add_argument("--auto-stopp", action="store_true", default=True, help="Obligatoriskt hårt stopp (exit 2) vid upprepade provfall eller RÖD P0 i Grind 1 (alltid på)")
    ap.add_argument("--mjx-impl", default="", help="warp eller jax (tom = auto: warp på GPU, jax på CPU; ingen tyst fallback)")
    ap.add_argument("--determinism", choices=["standard", "all"], default="standard", help="Warp-determinismläge: standard (snabbläge för träning) eller all (DeterminismType.ALL för felsökning/exakt kontroll)")
    ap.add_argument("--warp-graph-mode", choices=["original", "staged_ex"], default="original", help="Warp-grafläge: original eller staged_ex (WARP_STAGED_EX vid stort minnesbehov)")
    ap.add_argument("--timesteps", type=int, default=0, help="Överskriv totala träningssteg")
    ap.add_argument("--num-envs", type=int, default=0, help="Överskriv parallella miljöer")
    ap.add_argument("--batch-size", type=int, default=256, help="PPO batch_size (standard 256)")
    ap.add_argument("--unroll-length", type=int, default=20, help="PPO unroll_length (standard 20)")
    ap.add_argument("--num-minibatches", type=int, default=32, help="PPO num_minibatches (standard 32)")
    ap.add_argument("--num-updates-per-batch", type=int, default=4, help="PPO SGD-uppdateringar per batch (standard 4)")
    ap.add_argument("--num-evals", type=int, default=0, help="Överskriv antal utvärderingar/epoker")
    ap.add_argument("--num-eval-envs", type=int, default=128, help="Antal eval-miljöer (standard 128)")
    ap.add_argument("--episode-length", type=int, default=1000, help="Episodlängd i kontrollsteg (standard 1000)")
    ap.add_argument("--lr", type=float, default=0.0, help="Överskriv inlärningshastighet")
    ap.add_argument("--seed", type=int, default=0, help="Överskriv slumpfrö")
    ap.add_argument("--warm-start", default="", help="Valfri .pkl-fil för varmstart (endast vikter; ingen tyst fallback)")
    ap.add_argument("--aterstarta", action="store_true", help="Återstarta fullständigt från sparad checkpoint i --out-dir")
    ap.add_argument("--aterstart-fil", default="", help="Explicit sökväg till sparad *.aterstart.ckpt.pkl")
    ap.add_argument("--stoppa-efter-epoker", type=int, default=0, help="Avbryt kontrollerat efter N epoker (för avbrottsprov)")
    ap.add_argument("--godkand-vinnare", default="", help="Valfri skyddad sökväg till verifierad godkänd vinnarfil")
    ap.add_argument("--hoppa-over-grind2", action="store_true", help="Hoppa över lång CPU-Grind 2 i korta tekniska enhets-/återstartsprov")
    ap.add_argument("--out-dir", default="", help="Utkatalog för snapshots, checkpoints & rapport")
    args = ap.parse_args()

    profil_path = pathlib.Path(args.profil).resolve()
    profil = ug.las_gang_profil(profil_path)
    art_nm = profil["art"]["namn"]
    slug = art_nm.lower()
    h = profil["_harlett"]
    tr = profil.get("traning", {})

    har_gpu = any(d.platform == "gpu" for d in jax.devices())
    if args.mjx_impl:
        mjx_impl = args.mjx_impl.lower()
        if mjx_impl not in ("warp", "jax"):
            raise RuntimeError(f"STOPP: Ogiltig --mjx-impl '{mjx_impl}' (tillåtet: warp, jax)")
        if mjx_impl == "warp" and not har_gpu:
            raise RuntimeError("STOPP: --mjx-impl warp kräver GPU — ingen tyst fallback till CPU/jax tillåten!")
    else:
        mjx_impl = "warp" if har_gpu else "jax"

    timesteps = int(args.timesteps) if args.timesteps > 0 else int(tr.get("timesteps", 32_768_000))
    num_envs = int(args.num_envs) if args.num_envs > 0 else int(tr.get("num_envs", 1024))
    lr = float(args.lr) if args.lr > 0.0 else float(tr.get("lr", 1.8e-4))
    ent = float(tr.get("ent", 0.0018))
    num_evals = int(args.num_evals) if args.num_evals > 0 else int(tr.get("num_evals", 12))
    seed = int(args.seed) if args.seed > 0 else int(tr.get("seed", 6965))
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else pathlib.Path(f"/content/work_alt6965_{slug}")

    restore_params = None
    ws_raw = args.warm_start or str(profil.get("art", {}).get("varmstart", "")).strip()
    if ws_raw and not (args.aterstarta or args.aterstart_fil):
        ws_p = pathlib.Path(ws_raw)
        if not ws_p.is_absolute():
            p_dir = pathlib.Path(profil["_profil_dir"])
            ws_p = (p_dir / ws_p).resolve() if (p_dir / ws_p).exists() else (REPO_ROOT / ws_p).resolve()
        if not ws_p.is_file():
            raise RuntimeError(f"STOPP VARMSTART-SPÄRR: Saknar warm-start .pkl: {ws_p} (från {ws_raw})")
        with open(ws_p, "rb") as _wf:
            restore_params = pickle.load(_wf)
        ug.validera_andliga_varden(restore_params, f"warm_start:{ws_p.name}")
        print(f"  [VARMSTART] Laddade {ws_p.name} (lr={lr:.2e}, timesteps={timesteps:,d}, seed={seed})", flush=True)

    print(
        f"=== ALT 6965/7356 UNIVERSELL GÅNG: {art_nm} ({profil['art']['kroppsklass']}) ===\n"
        f"  Froude-farter: kryp={h['v_kryp']:.2f}, skritt={h['v_skritt']:.2f}, rask={h['v_rask']:.2f}, max={h['v_max']:.2f} m/s\n"
        f"  Alexander-takt: skritt={h['cykel_skritt_s']:.2f}s, rask={h['cykel_rask_s']:.2f}s | "
        f"lyft fram/bak={100*h['z_lyft_fram_m']:.1f}/{100*h['z_lyft_bak_m']:.1f}cm | "
        f"solref=[{h['solref_t']}, {h['solref_zeta']}] | impl={mjx_impl}",
        flush=True,
    )

    env, eval_env, map_doc, xml_path, ref_ga_path = _bygg_env_fran_profil(
        profil,
        mjx_impl=mjx_impl,
        determinism=args.determinism,
        warp_graph_mode=args.warp_graph_mode,
    )
    p_dir = pathlib.Path(profil["_profil_dir"])
    map_rel = pathlib.Path(profil["art"]["mappning"])
    map_path = map_rel if map_rel.is_absolute() else ((p_dir / map_rel).resolve() if (p_dir / map_rel).exists() else (REPO_ROOT / map_rel).resolve())
    version_info = _bygg_versions_fingeravtryck(
        profil,
        profil_path,
        xml_path,
        map_path,
        ref_ga_path,
        env,
        determinism=args.determinism,
        warp_graph_mode=args.warp_graph_mode,
    )

    # ---- OBLIGATORISK FÖRSTARTSSPÄRR (ALDRIG assert — fungerar lika hårt i python3 och python3 -O!) ----
    g0 = ug.kor_grind0_startkontroll(profil, eval_env, repo_root=REPO_ROOT, kor_jax_roktest=True)
    ok_k1 = bool(pp.k1_cpu_nollprov(env, f"{art_nm}_Alt6965", h["v_skritt"]))
    sparr_fot = ug.kor_forstart_fotlast_sparr(env, profil, krav_warp=(mjx_impl == "warp"))

    if not ok_k1:
        raise RuntimeError(f"STOPP: K1 CPU-nollprov RÖD för {art_nm}!")
    if not g0.get("godkand", False):
        raise RuntimeError(f"STOPP GRIND 0: {g0.get('fel')}")
    if not sparr_fot.get("godkand", False):
        raise RuntimeError(f"STOPP FÖRSTART FOTLAST/LUFTBONUS ({mjx_impl}): {sparr_fot.get('fel')}")

    forstart_ok = True
    if args.endast_grind0:
        print(f"ALT6965_GRIND0_ALLT_GRONT_OK: {art_nm}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(exist_ok=True)
    _skriv_atomiskt_text(
        out_dir / "grind0.json",
        json.dumps({"grind0": g0, "fotlast_sparr": sparr_fot, "version": version_info}, indent=2, ensure_ascii=False),
    )

    ckpt_path = pathlib.Path(args.aterstart_fil).resolve() if args.aterstart_fil else (out_dir / f"{slug}_alt6965_aterstart.ckpt.pkl")
    manifest_path = ckpt_path.with_suffix(".manifest.json")
    aterstart_obj = None
    if args.aterstarta or args.aterstart_fil:
        aterstart_obj = las_och_validera_aterstart_checkpoint(ckpt_path, manifest_path, version_info)

    o_perm, o_sign, a_perm, a_sign = b2.bygg_obs_spegel_karta(env)
    make_networks = functools.partial(
        b2.make_symmetric_ppo_networks,
        o_perm=o_perm, o_sign=o_sign, a_perm=a_perm, a_sign=a_sign,
        policy_hidden_layer_sizes=(256, 256, 128),
        value_hidden_layer_sizes=(256, 256, 128),
    )

    t0 = time.time()
    out_best = out_dir / f"{slug}_alt6965_best_params.pkl"
    out_last = out_dir / f"{slug}_alt6965_last_params.pkl"
    meta_path = out_dir / f"{slug}_alt6965_meta.json"
    vinnare_mal = pathlib.Path(args.godkand_vinnare).resolve() if args.godkand_vinnare else (out_dir / f"{slug}_alt6965_grind2_vinnare.pkl")
    vinnare_manifest = vinnare_mal.with_suffix(".manifest.json")

    meta_state: dict[str, Any] = {
        "best_rew": float(aterstart_obj["best_rew"]) if aterstart_obj is not None else -1e9,
        "best_step": int(aterstart_obj["best_step"]) if aterstart_obj is not None else 0,
        "last_step": int(aterstart_obj["env_steps"]) if aterstart_obj is not None else 0,
        "hist": list(aterstart_obj["hist"]) if aterstart_obj is not None else [],
        "grind1_korda": set(int(x) for x in aterstart_obj["grind1_korda"]) if aterstart_obj is not None else set(),
        "grind1_fall_i_rad": int(aterstart_obj.get("grind1_fall_i_rad", 0)) if aterstart_obj is not None else 0,
        "grind1_log": list(aterstart_obj.get("grind1_log", [])) if aterstart_obj is not None else [],
        "kandidater": list(aterstart_obj["kandidater"]) if aterstart_obj is not None else [],
    }
    grind1_log: list[dict[str, Any]] = meta_state["grind1_log"]
    step_to_pkl: dict[int, str] = {int(k.split("_")[-1]): p for k, p in meta_state["kandidater"] if k.startswith("step_")}
    make_inf_ref: list[Any] = [None]

    def _spara_meta(step_i: int, status: str, avbruten: bool = False, orsak: str = "") -> None:
        _skriv_atomiskt_text(
            meta_path,
            json.dumps({
                "alt": f"Alt 6965/7356 universell gång ({art_nm})",
                "art": art_nm,
                "kroppsklass": profil["art"]["kroppsklass"],
                "harlett": h,
                "mjx_impl": mjx_impl,
                "obs_dim": int(env.observation_size),
                "action_dim": int(env.action_size),
                "actual_timesteps": int(step_i),
                "target_timesteps": int(timesteps),
                "best_step": int(meta_state["best_step"]),
                "best_eval_reward": float(meta_state["best_rew"]),
                "status": status,
                "avbruten": bool(avbruten),
                "orsak": orsak,
                "tid_s": round(time.time() - t0, 1),
                "version": version_info,
                "hist": meta_state["hist"],
            }, indent=2, ensure_ascii=False),
        )

    def save_ckpt(current_step, make_policy, params):
        try:
            ug.validera_andliga_varden(params, f"save_ckpt.step_{int(current_step)}")
        except RuntimeError as exc:
            raise _AllvarligtTraningsFel(str(exc)) from exc
        make_inf_ref[0] = make_policy
        step_i = int(current_step)
        raw_p = pickle.dumps(_host_tree(params), protocol=pickle.HIGHEST_PROTOCOL)
        _skriv_atomiskt_bytes(out_last, raw_p)
        sp_all = snap_dir / f"step_{step_i:09d}.pkl"
        _skriv_atomiskt_bytes(sp_all, raw_p)
        step_to_pkl[step_i] = str(sp_all)
        etik = f"step_{step_i:09d}"
        if not any(k == etik for k, _ in meta_state["kandidater"]):
            meta_state["kandidater"].append((etik, str(sp_all)))

        # ---- GRIND 1: Inbyggd mittkontroll vid 25 %, 50 % och 75 % ----
        pct = int(round(100.0 * step_i / max(1, timesteps)))
        for milstolpe in (25, 50, 75):
            if pct >= milstolpe and milstolpe not in meta_state["grind1_korda"]:
                meta_state["grind1_korda"].add(milstolpe)
                inf = jax.jit(make_policy(params, deterministic=True))
                g1_res = ug.kor_grind1_mittkontroll(
                    eval_env,
                    inf,
                    profil,
                    milstolpe,
                    auto_stopp=True,
                    tidigare_fall_antal=int(meta_state["grind1_fall_i_rad"]),
                )
                meta_state["grind1_fall_i_rad"] = int(g1_res["fall_i_rad"])
                grind1_log.append(g1_res)
                _skriv_atomiskt_text(
                    out_dir / "grind1_mittkontroller.json",
                    json.dumps(grind1_log, indent=2, ensure_ascii=False),
                )
                if g1_res["stoppa_nu"]:
                    raise _Grind1AutoStopp(
                        f"Grind 1 obligatoriskt stopp vid {milstolpe}% (fall_i_rad={g1_res['fall_i_rad']}): {g1_res['p0_fel']}"
                    )

    def progress(num_steps, metrics):
        try:
            ug.validera_andliga_varden(metrics, f"progress.step_{int(num_steps)}")
        except RuntimeError as exc:
            raise _AllvarligtTraningsFel(str(exc)) from exc
        step_i = int(num_steps)
        rew = float(metrics.get("eval/episode_reward", 0.0))
        elen = float(metrics.get("eval/avg_episode_length", 0.0))
        if not (math.isfinite(rew) and math.isfinite(elen)):
            raise _AllvarligtTraningsFel(f"Icke-ändliga utvärderingsmått vid steg {step_i}: rew={rew}, elen={elen}")
        meta_state["hist"].append({
            "step": step_i,
            "tid_s": round(time.time() - t0, 1),
            "eval_reward": round(rew, 3),
            "avg_ep_len": round(elen, 1),
        })
        print(f"  [alt6965-{slug}] step={step_i:>10,d} ({time.time()-t0:5.0f}s) eval_rew={rew:+8.2f} ep_len={elen:6.1f}", flush=True)
        if rew >= meta_state["best_rew"] or not out_best.is_file():
            meta_state["best_rew"] = rew
            meta_state["best_step"] = step_i
            src_pkl = pathlib.Path(step_to_pkl.get(step_i, str(out_last)))
            if src_pkl.is_file():
                _skriv_atomiskt_bytes(out_best, src_pkl.read_bytes())
        _spara_meta(step_i, status="PAGAR")

    wrap_fn = functools.partial(pg_wrapper.wrap_for_brax_training, full_reset=True)
    slut_step = int(aterstart_obj["env_steps"]) if aterstart_obj is not None else 0
    try:
        make_inf, params, _, slut_step = _trana_ppo_med_aterstart(
            environment=env,
            eval_env=eval_env,
            wrap_env_fn=wrap_fn,
            network_factory=make_networks,
            num_timesteps=timesteps,
            num_evals=num_evals,
            episode_length=int(args.episode_length),
            unroll_length=int(args.unroll_length),
            batch_size=int(args.batch_size),
            num_minibatches=int(args.num_minibatches),
            num_updates_per_batch=int(args.num_updates_per_batch),
            discounting=0.995,
            learning_rate=lr,
            entropy_cost=ent,
            num_envs=num_envs,
            num_eval_envs=int(args.num_eval_envs),
            seed=seed,
            restore_params=restore_params,
            aterstart_obj=aterstart_obj,
            ckpt_path=ckpt_path,
            manifest_path=manifest_path,
            version_info=version_info,
            policy_params_fn=save_ckpt,
            progress_fn=progress,
            meta_state=meta_state,
            stoppa_efter_epoker=int(args.stoppa_efter_epoker),
        )
        make_inf_ref[0] = make_inf
        ug.validera_andliga_varden(params, "slut_params")
        _skriv_atomiskt_bytes(out_last, pickle.dumps(_host_tree(params), protocol=pickle.HIGHEST_PROTOCOL))
    except _Grind1AutoStopp as exc:
        _spara_meta(meta_state["last_step"], status="AVBRUTEN_GRIND1_AUTOSTOPP", avbruten=True, orsak=str(exc))
        print(f"  [ALT 6965 AUTO-STOPP — HÅRT AVSLUT] {exc}", flush=True)
        sys.exit(EXIT_GRIND1_AUTOSTOPP)
    except _AllvarligtTraningsFel as exc:
        _spara_meta(meta_state["last_step"], status="AVBRUTEN_ALLVARLIGT_FEL", avbruten=True, orsak=str(exc))
        print(f"  [ALT 6965 ALLVARLIGT FEL — HÅRT AVSLUT] {exc}", flush=True)
        sys.exit(EXIT_ALLVARLIGT_FEL)
    except _SignalAvbrott as exc:
        _spara_meta(meta_state["last_step"], status="AVBRUTEN_SPARAD_ATERSTART", avbruten=True, orsak=str(exc))
        print(f"  [ALT 6965 KONTROLLERAT AVBROTT — CHECKPOINT SPARAD] {exc}", flush=True)
        sys.exit(EXIT_AVBRUTEN_SIGNAL)

    # ---- GRIND 2: Multifarts slutval (ALDRIG tyst fallback till warmstart_0 och ALDRIG efter avbrott!) ----
    if not args.hoppa_over_grind2 and make_inf_ref[0] is not None and meta_state["kandidater"]:
        val_kand = list(meta_state["kandidater"][-4:])
        if out_best.is_file():
            val_kand = [("best", str(out_best))] + val_kand
        g2 = ug.kor_grind2_multifarts_cgrind(eval_env, make_inf_ref[0], val_kand, profil)
        _skriv_atomiskt_text(
            out_dir / f"{slug}_alt6965_grind2.json",
            json.dumps(g2, indent=2, ensure_ascii=False),
        )
        pub = publicera_godkand_vinnare(
            vinnare_mal,
            vinnare_manifest,
            g2,
            avbruten=False,
            forstart_ok=forstart_ok,
            version_info=version_info,
        )
        _spara_meta(
            slut_step,
            status="KLAR_GODKAND" if pub["publicerad"] else "KLAR_EJ_GODKAND_GRIND2",
            avbruten=False,
            orsak="" if pub["publicerad"] else str(pub.get("orsak", "")),
        )
    else:
        _spara_meta(slut_step, status="KLAR_UTAN_GRIND2", avbruten=False)

    print(f"KLAR_ALT6965_{slug.upper()} (avbruten=False, steg={slut_step:,d}, tid={time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
