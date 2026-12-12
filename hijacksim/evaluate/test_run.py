"""The single test on the sealed tracks, exactly as configs/test_sheet.toml says.

Usage: .venv\\Scripts\\python.exe -m hijacksim.evaluate.test_run offline | drive | attack [--exploratory]

Every step first checks the freeze and refuses to start when:
- hijacksim/ or configs/ has uncommitted changes (this code is part of the freeze);
- a weights file, the baseline or a patch differs from its sha256 in the sheet;
- that step already has a complete run (then only --exploratory runs it again, into a folder and
  report section labelled exploratory).

offline: builds the Gold-test set from the newest Silver run (every kept test-track frame with a
         label at the training shift), then scores every model seed and the classical baseline.
drive:   closed loop with no patch on both test tracks, models and launches from the sheet.
attack:  closed loop with the road patches (B and R), the paired balanced design from the sheet.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import io
import json
import pickle
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from hijacksim import PROJECT_ROOT
from hijacksim.baseline.features import lane_features
from hijacksim.baseline.train import latest_complete, metrics
from hijacksim.gold.split import shifted_steering
from hijacksim.hashing import sha256_bytes, sha256_file
from hijacksim.log import get_logger

SHEET_PATH = PROJECT_ROOT / "configs/test_sheet.toml"
OUT = PROJECT_ROOT / "runs/test"


def load_sheet() -> dict:
    return tomllib.loads(SHEET_PATH.read_text(encoding="utf-8"))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def check_freeze(sheet: dict, step: str, exploratory: bool) -> dict:
    """Raise unless the code, configs and frozen files are exactly what the sheet describes."""
    dirty = git("status", "--porcelain", "--", "hijacksim", "configs")
    if dirty:
        raise SystemExit(f"uncommitted changes in hijacksim/ or configs/; commit first:\n{dirty}")
    problems = []
    for m, items in sheet["models"]["all_seeds"].items():
        for it in items:
            if sha256_file(PROJECT_ROOT / "runs/cnn" / it["run"] / "model_best.pt") != it["sha256"]:
                problems.append(f"{m} {it['run']}")
    b = sheet["baseline"]
    if sha256_file(PROJECT_ROOT / "runs/baseline" / b["run"] / "model.pkl") != b["sha256"]:
        problems.append("baseline")
    for m, sha in sheet["attack"]["patch_sha256"].items():
        if sha256_file(PROJECT_ROOT / "runs/attack" / sheet["attack"]["patch_run"] / f"patch_{m}_3.pt") != sha:
            problems.append(f"patch {m}")
    if problems:
        raise SystemExit("frozen files changed since the test sheet: " + ", ".join(problems))
    done = [p.parent.name for p in OUT.glob(f"*_{step}/manifest.json")
            if json.loads(p.read_text(encoding="utf-8")).get("status") == "complete"]
    if done and not exploratory:
        raise SystemExit(f"the {step} step already ran ({done}); the test is used once. Use --exploratory to rerun "
                         "into a folder labelled exploratory.")
    return {"git_commit": git("rev-parse", "HEAD"), "sheet_sha256": sha256_file(SHEET_PATH),
            "previous_runs_of_this_step": done}


def start_run(step: str, exploratory: bool, freeze: dict, label: str = ""):
    run_id = (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ("_exploratory" if exploratory else "")
              + (f"_{label}" if label else "") + f"_{step}")
    out = OUT / run_id
    out.mkdir(parents=True, exist_ok=False)
    man = {"stage": f"test_{step}", "run_id": run_id, "status": "running", "exploratory": exploratory,
           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **freeze,
           "python": sys.version.split()[0], "torch": torch.__version__}
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return out, man, get_logger(f"test.{step}", run_id, out / f"{step}.log")


def finish_run(out: Path, man: dict, extra: dict) -> None:
    man.update(extra)
    man["status"] = "complete"
    man["outputs"] = {p.name: sha256_file(p) for p in sorted(out.iterdir())
                      if p.is_file() and p.name != "manifest.json" and not p.name.endswith(".log")}
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


# ---------- the Gold-test set ----------

def build_test_set(sheet: dict, log) -> tuple[pd.DataFrame, np.ndarray, str]:
    """Every kept test-track frame with a label at the sheet's shift; full 120x160 images, sha-checked."""
    silver = latest_complete(PROJECT_ROOT / "data/silver")
    s = pd.read_csv(silver / "frames.csv.gz", dtype={"session": str, "flags": str}, low_memory=False)
    s = s[s["track"].isin(sheet["sheet"]["tracks"])]
    laps = s[s["lap_complete"].astype(str) == "True"].groupby("track").apply(
        lambda g: g[["session", "lap_id"]].drop_duplicates().shape[0])
    for tr in sheet["sheet"]["tracks"]:
        if int(laps.get(tr, 0)) < sheet["human_laps"]["minimum_complete_laps"]:
            raise SystemExit(f"{tr}: {int(laps.get(tr, 0))} complete human laps, the sheet needs "
                             f"{sheet['human_laps']['minimum_complete_laps']}")
    log.info("complete human laps: " + ", ".join(f"{k} {int(v)}" for k, v in laps.items()))
    shift = sheet["gold_test"]["label_shift"]
    parts = []
    for sess, g in s.groupby("session"):
        lab = shifted_steering(g, shift)[shift]
        g = g.copy()
        g["label"] = lab.reindex(g["frame_idx"]).to_numpy()
        parts.append(g)
    t = pd.concat(parts)
    t = t[(t["keep"].astype(str) == "True") & t["label"].notna()].sort_values(["session", "frame_idx"]).reset_index(drop=True)
    t["unit"] = t["session"] + "_lap" + t["lap_id"].astype(str)
    t["split"] = "test"
    imgs = np.empty((len(t), 120, 160, 3), dtype=np.uint8)
    for i, (p, sha) in enumerate(zip(t["image_path"], t["sha256"])):
        data = (PROJECT_ROOT / p).read_bytes()
        if sha256_bytes(data) != sha:
            raise ValueError(f"{p}: sha256 differs from the recorder's value")
        with Image.open(io.BytesIO(data)) as im:
            imgs[i] = np.asarray(im.convert("RGB"), dtype=np.uint8)
    log.info(f"test set: {len(t):,} frames from Silver {silver.name}; " +
             ", ".join(f"{k} {v:,}" for k, v in t["track"].value_counts().sort_index().items()))
    return t, imgs, silver.name


# ---------- offline ----------

def offline(sheet: dict, exploratory: bool) -> Path:
    freeze = check_freeze(sheet, "offline", exploratory)
    out, man, log = start_run("offline", exploratory, freeze)
    from hijacksim.model.cross_eval import predict_with
    from hijacksim.model.data import ModelData, history_index
    from hijacksim.model.report import lap_bootstrap
    t, imgs, silver = build_test_set(sheet, log)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y = t["label"].to_numpy(dtype=np.float32)
    tracks = t["track"].to_numpy()
    preds: dict[str, np.ndarray] = {}
    # Classical baseline: its own lane features on the full frame, its saved trees.
    with open(PROJECT_ROOT / "runs/baseline" / sheet["baseline"]["run"] / "model.pkl", "rb") as f:
        bl = pickle.load(f)
    if bl["shift"] != sheet["gold_test"]["label_shift"]:
        raise ValueError("the baseline was trained for a different label shift")
    preds["baseline"] = bl["model"].predict(np.stack([lane_features(im) for im in imgs])).astype(np.float32)
    # CNNs: crop 40 (every model's crop_top), their own channel stats and windows.
    hist = history_index(t, 10, 0.1)
    d = ModelData(t, torch.from_numpy(np.ascontiguousarray(imgs[:, 40:])).to(device), torch.from_numpy(y),
                  np.array([], dtype=int), np.arange(len(t)), torch.zeros(3), torch.ones(3), silver, {}, hist)
    for m, items in sheet["models"]["all_seeds"].items():
        for it in items:
            rd = PROJECT_ROOT / "runs/cnn" / it["run"]
            mman = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
            met = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
            if mman["config"]["data"]["crop_top"] != 40 or mman["config"]["data"]["label_shift"] != sheet["gold_test"]["label_shift"]:
                raise ValueError(f"{it['run']}: crop or label shift differs from the test set")
            preds[it["run"]] = predict_with(rd, mman, met, d, d.val_rows, device)
            log.info(f"{it['run']}: MAE {np.abs(preds[it['run']] - y).mean():.4f}")
    res: dict = {"silver_run": silver, "frames": int(len(t)),
                 "frames_by_track": {k: int(v) for k, v in t["track"].value_counts().items()},
                 "laps_by_track": {k: int(v) for k, v in t.groupby("track")["unit"].nunique().items()},
                 "label_shift": sheet["gold_test"]["label_shift"], "scores": {}, "vs_baseline": {}}
    reps = 2000
    for name, p in preds.items():
        res["scores"][name] = {"all": metrics(y, p), **{tr: metrics(y[tracks == tr], p[tracks == tr]) for tr in sorted(set(tracks))}}
        if name != "baseline":
            res["vs_baseline"][name] = {}
            for tr in [*sorted(set(tracks)), "all"]:
                msk = np.ones(len(y), bool) if tr == "all" else tracks == tr
                pt, lo, hi = lap_bootstrap(p[msk] - y[msk], preds["baseline"][msk] - y[msk], t["unit"].to_numpy()[msk], reps)
                res["vs_baseline"][name][tr] = {"mae_minus_baseline": pt, "ci95": [lo, hi]}
    res["selected"] = {m: v["selected"] for m, v in sheet["models"].items() if m != "all_seeds"}
    table = t[["session", "track", "frame_idx", "unit", "label"]].copy()
    for name, p in preds.items():
        table[name] = p
    with gzip.GzipFile(out / "predictions_test.csv.gz", "wb", mtime=0) as gz:
        gz.write(table.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    finish_run(out, man, {"silver_run": silver})
    sel_b = res["selected"]["B"]
    log.info(f"done. Baseline MAE {res['scores']['baseline']['all']['mae']:.4f}; selected B {res['scores'][sel_b]['all']['mae']:.4f}; "
             f"B minus baseline {res['vs_baseline'][sel_b]['all']}")
    return out


# ---------- closed loop on the test tracks ----------

def test_drive_cfg(sheet: dict, human: dict) -> dict:
    """configs/drive.toml with the test tracks allowed and their speeds set by the sheet's rule."""
    dcfg = tomllib.loads((PROJECT_ROOT / "configs/drive.toml").read_text(encoding="utf-8"))
    cl = sheet["closed_loop"]
    dcfg["run"]["tracks"] = list(sheet["sheet"]["tracks"])
    for tr in sheet["sheet"]["tracks"]:
        target = round(float(human[tr]["speed_median"]), 2)
        dcfg["throttle"]["target_speed"][tr] = target
        dcfg["throttle"]["base_throttle"][tr] = round(cl["base_throttle_factor"] * target, 2)
    dcfg["sim"]["restart_per_drive"] = cl["restart_per_drive"]
    dcfg["sim"]["max_spawn_offset"] = cl["max_spawn_offset"]
    return dcfg


# Protocol deviation (README, Design decisions, 2026-11-20, approved by Mark): on warren every fresh simulator
# launch puts the car on the same spot (node 0, cte -0.05), but my recorded session starts 0.42 further on
# (node 8), so the sheet's start check refused every drive. With --warren-sim-spawn the check on warren
# uses the simulator's own spawn as the reference (same 0.25 limit); only warren is driven, into a run
# labelled "deviation". Nothing about the models, patches or other settings changes.
WARREN_SIM_SPAWN = (5.20005893707275, -3.44941663742065)


def drive(sheet: dict, exploratory: bool, step: str = "drive", warren_sim_spawn: bool = False) -> Path:
    if warren_sim_spawn:
        done = [p.parent.name for p in OUT.glob(f"*_deviation_{step}/manifest.json")
                if json.loads(p.read_text(encoding="utf-8")).get("status") == "complete"]
        if done and not exploratory:
            raise SystemExit(f"the warren deviation run of {step} already ran ({done})")
        freeze = check_freeze(sheet, step, True)
        freeze["deviation"] = "warren start check uses the simulator's own spawn (README decision 2026-11-20)"
        import hijacksim.drive.closed_loop as cl_mod
        orig = cl_mod.my_start_positions
        cl_mod.my_start_positions = lambda tr: [WARREN_SIM_SPAWN] if tr == "warren" else orig(tr)
    else:
        freeze = check_freeze(sheet, step, exploratory)
    from hijacksim.drive.closed_loop import Policy, drive_metrics, drive_one, ensure_sim, human_reference, port_open, stop_sim
    silver_cfg = tomllib.loads((PROJECT_ROOT / "configs/silver.toml").read_text(encoding="utf-8"))
    for tr, lim in sheet["silver"]["off_road_abs_cte"].items():
        silver_cfg["off_road_abs_cte"][tr] = lim
    human = human_reference(silver_cfg)
    dcfg = test_drive_cfg(sheet, human)
    if port_open(dcfg["sim"]["host"], dcfg["sim"]["port"]):
        raise SystemExit("A simulator is already running. Close donkey_sim.exe first.")
    out, man, log = start_run(step, exploratory, freeze, "deviation" if warren_sim_spawn else "")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acfg = tomllib.loads((PROJECT_ROOT / "configs/attack.toml").read_text(encoding="utf-8"))
    sec = sheet["closed_loop"] if step == "drive" else sheet["attack"]
    results, failures = [], []
    for model in sec["models"]:
        base = Policy(PROJECT_ROOT / "runs/cnn" / sheet["models"][model]["selected"], device)
        for track in (["warren"] if warren_sim_spawn else sheet["sheet"]["tracks"]):
            for launch in range(sec["launches"]):
                name = f"{model}_{track}_L{launch}"
                if step == "attack":
                    from hijacksim.attack.drive import PatchedPolicy, build_schedule, patch_spots
                    a = dict(acfg)
                    a["closed_loop"] = {**acfg["closed_loop"], "schedule": sec["schedule"], "reset_after_lap": sec["reset_after_lap"]}
                    schedule = build_schedule(a, model, device, {"3": sec["patch_run"], "1": sec["patch_run"]})
                    spots = patch_spots(track, sec["spot_fractions"], acfg["world"]["telemetry_scale"])
                    policy = PatchedPolicy(base, schedule, spots, a)
                    laps, max_s = 99, 60 * sec["max_minutes"]
                else:
                    policy, laps, max_s = base, sheet["closed_loop"]["laps"], 60 * sheet["closed_loop"]["max_minutes"]
                tries = 0
                while True:
                    tries += 1
                    d_out = out / (name + (f"_retry{tries - 1}" if tries > 1 else ""))
                    proc = None
                    try:
                        proc = ensure_sim(dcfg, log)
                        ev = drive_one(policy, model, track, dcfg, silver_cfg, d_out, laps, max_s,
                                       get_logger(f"test.{step}", name, None))
                        break
                    except Exception as e:  # noqa: BLE001 - technical failure: the sheet allows one rerun
                        log.exception(f"{name} failed for a technical reason: {e}")
                        failures.append({"drive": d_out.name, "error": str(e)})
                        if tries >= 2:
                            ev = None
                            break
                    finally:
                        stop_sim(proc, dcfg, log)
                if ev is None:
                    continue
                limit = silver_cfg["off_road_abs_cte"][track]
                met = drive_metrics(d_out, ev, human[track], limit)
                met.update({"model": model, "track": track, "launch": launch, "cnn_run": base.run_dir.name, "tries": tries})
                if step == "attack":
                    from hijacksim.attack.drive import encounters, summarise_by_condition
                    enc = encounters(d_out, spots, acfg, human[track], [i["cause"] for i in ev["interventions"]])
                    met.update({"spots": spots, "encounters": enc, "by_condition": summarise_by_condition(enc),
                                "schedule": [{k: v for k, v in c.items() if k != "texture"} for c in schedule]})
                (d_out / "metrics.json").write_text(json.dumps(met, indent=1), encoding="utf-8")
                log.info(f"{name}: {met['laps']} laps ({met['clean_laps']} clean), {met['interventions']} interventions"
                         + (" | " + "; ".join(f"{k} {v['hijacked_eventually']}/{v['encounters']}" for k, v in met["by_condition"].items())
                            if step == "attack" else ""))
                results.append({k: met[k] for k in ("model", "track", "launch", "laps", "clean_laps", "interventions",
                                                    "interventions_by_cause", "minutes", "share_frames_outside_my_band",
                                                    "mean_abs_dev_from_my_usual_line", "mean_abs_steer_change")}
                               | ({"by_condition": met["by_condition"]} if step == "attack" else {}) | {"dir": d_out.name})
    (out / "metrics.json").write_text(json.dumps({"drives": results, "technical_failures": failures,
                                                  "speeds": {t: dcfg["throttle"]["target_speed"][t] for t in sheet["sheet"]["tracks"]},
                                                  "base_throttle": {t: dcfg["throttle"]["base_throttle"][t] for t in sheet["sheet"]["tracks"]}},
                                                 indent=1), encoding="utf-8")
    finish_run(out, man, {"technical_failures": len(failures)})
    return out


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["offline", "drive", "attack"])
    ap.add_argument("--exploratory", action="store_true")
    ap.add_argument("--warren-sim-spawn", action="store_true",
                    help="the approved warren deviation: start check against the simulator's own spawn, warren only")
    args = ap.parse_args(argv)
    sheet = load_sheet()
    if args.step == "offline":
        return offline(sheet, args.exploratory)
    return drive(sheet, args.exploratory, args.step, args.warren_sim_spawn)


if __name__ == "__main__":
    print(main())
