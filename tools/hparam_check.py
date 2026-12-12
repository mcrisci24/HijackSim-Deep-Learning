"""After-the-fact check of my learning rate and dropout. EXPLORATORY: run 2026-11-30, after the frozen test.

I set the learning rate (0.001) and dropout (30%) once, before training, and never searched them.
Every reported model used them. This retrains B (the one-frame CNN, about a minute per run) on the
same Gold run, changing one setting at a time with 3 seeds each, and scores every run on B's own
validation laps: the same number that picks the epoch and the seed. It never loads the test tracks,
and it doesn't change any frozen model. It only tells me whether my fixed choices were reasonable.

The 0.001 / 30% setting is retrained too, with today's code, so every point on the chart comes from
the same code; I also report how close it lands to the original B seeds from 2026-11-14.

Run from the project root (about 30-45 minutes on the RTX 5070; reruns skip finished seeds):
  .venv\\Scripts\\python.exe tools\\hparam_check.py              # train what's missing, then summarise
  .venv\\Scripts\\python.exe tools\\hparam_check.py --dry-run    # list the runs, train nothing
  .venv\\Scripts\\python.exe tools\\hparam_check.py --summary    # summarise what's there, train nothing
Outputs: runs/explore/hparam_check/<run_id>/ (same files as runs/cnn), summary.csv and check_manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "explore" / "hparam_check"
GOLD = "data/gold/20261114T020630Z"          # the Gold run every reported model trained on
SEEDS = [0, 1, 2]
USED = {"lr": 0.001, "dropout": 0.3}         # what configs/model.toml says and every model used
# One setting changes at a time; the other stays at what I used.
LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
DROPOUTS = [0.0, 0.1, 0.3, 0.5]
# Original B seeds (runs/cnn/20261114T162059Z_B_s0..s2, metrics.json val_mae at the kept epoch).
ORIGINAL_B = {0: "20261114T162059Z_B_s0", 1: "20261114T162059Z_B_s1", 2: "20261114T162059Z_B_s2"}


def settings() -> list[dict]:
    """Every (learning rate, dropout) pair to train, each once."""
    pairs = [(lr, USED["dropout"]) for lr in LRS] + [(USED["lr"], d) for d in DROPOUTS if d != USED["dropout"]]
    return [{"lr": lr, "dropout": d, "tag": f"hp_lr{lr:g}_do{d:g}"} for lr, d in pairs]


def finished_seeds(tag: str) -> dict[int, Path]:
    """Seeds of this setting that already have a complete run (metrics.json written last)."""
    done = {}
    for d in OUT.glob(f"*_B_s*_{tag}"):
        if (d / "metrics.json").exists():
            done[int(d.name.split("_B_s")[1].split("_")[0])] = d
    return done


def log(msg: str) -> None:
    line = f"{datetime.now().strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(OUT / "check.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def train(s: dict, seeds: list[int]) -> None:
    """One train.py call per setting, so the Gold images load once for its seeds."""
    cmd = [sys.executable, "-m", "hijacksim.model.train", "--model", "B", "--gold", GOLD,
           "--seeds", *map(str, seeds), "--tag", s["tag"], "--no-report",
           "--set", f"train.lr={s['lr']!r}", f"net.dropout={s['dropout']!r}",
           "paths.runs_dir='runs/explore/hparam_check'"]
    log(f"training {s['tag']} seeds {seeds}")
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        # I stop here rather than chart a half-finished grid; the failed folder stays for the log.
        raise SystemExit(f"train.py failed for {s['tag']} (exit {r.returncode}); see its train.log")
    log(f"done {s['tag']} in {(time.perf_counter() - t0) / 60:.1f} min")


def summarise() -> pd.DataFrame:
    rows = []
    for s in settings():
        for seed, d in sorted(finished_seeds(s["tag"]).items()):
            man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            met = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            cfg = man["config"]
            # Make sure the override really reached the run, not just the folder name.
            if abs(cfg["train"]["lr"] - s["lr"]) > 1e-12 or abs(cfg["net"]["dropout"] - s["dropout"]) > 1e-12:
                raise SystemExit(f"{d.name}: config says lr {cfg['train']['lr']}, dropout {cfg['net']['dropout']}")
            h = pd.read_csv(d / "history.csv")
            kept = h.loc[h.epoch == met["best_epoch"]].iloc[0]
            rows.append({"lr": s["lr"], "dropout": s["dropout"], "seed": seed, "tag": s["tag"],
                         "val_mae": met["val"]["mae"], "best_epoch": met["best_epoch"], "epochs_run": met["epochs_run"],
                         "train_eval_mae_at_kept": kept["train_eval_mae"], "minutes": met["train_seconds"] / 60,
                         "run_id": d.name})
    return pd.DataFrame(rows)


def b_recipe(cfg: dict) -> dict:
    """The parts of the config that shape a B run, minus the two settings this check changes on purpose."""
    keep = {k: cfg[k] for k in ("data", "augment", "net", "train")}
    keep = json.loads(json.dumps(keep))
    keep["train"].pop("lr"), keep["net"].pop("dropout")
    keep["model_B"] = cfg["models"]["B"]
    return keep


def verify_consistency(df: pd.DataFrame) -> dict:
    """Every run must differ only in learning rate, dropout and seed. I stop on the first thing that doesn't match."""
    runs = [OUT / r for r in df["run_id"]]
    mans = [json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in runs]
    mets = [json.loads((d / "metrics.json").read_text(encoding="utf-8")) for d in runs]
    problems = []

    def same(label, values):
        first = json.dumps(values[0], sort_keys=True)
        bad = [runs[i].name for i, v in enumerate(values) if json.dumps(v, sort_keys=True) != first]
        if bad:
            problems.append(f"{label} differs in {bad[:3]}{' ...' if len(bad) > 3 else ''}")
        return values[0]

    out = {
        "gold": same("Gold run and hashes", [[m["gold_run"], m["gold_images_sha256"], m["gold_index_sha256"]] for m in mans]),
        "code_sha256": same("code hashes", [m["code_sha256"] for m in mans]),
        "recipe_except_lr_dropout": "identical" if same("recipe", [b_recipe(m["config"]) for m in mans]) else None,
        "frames": same("train/val frames per track", [m2["frames"] for m2 in mets]),
        "channel_mean_std": same("normalisation stats", [[m2["train_channel_mean"], m2["train_channel_std"]] for m2 in mets]),
        "n_params": same("parameter count", [m2["n_params"] for m2 in mets]),
        "input_hw": same("input size", [m2["input_hw"] for m2 in mets]),
        "arch": same("architecture", [m2["arch"] for m2 in mets]),
    }
    same("overrides (keys)", [sorted(o.split("=")[0] for o in m["config_overrides"]) for m in mans])
    if not all(m2["sanity"]["overfit_tiny_batch"]["passed"] for m2 in mets):
        problems.append("a sanity check failed")
    for s in settings():
        got = sorted(df.loc[df["tag"] == s["tag"], "seed"])
        if got != SEEDS:
            problems.append(f"{s['tag']}: seeds {got}, expected {SEEDS}")
    # Early stopping: each run stops 6 epochs after its best, or at the 40-epoch cap.
    cap, patience = mans[0]["config"]["train"]["max_epochs"], mans[0]["config"]["train"]["early_stop_patience"]
    for d, m2 in zip(runs, mets):
        if not (m2["epochs_run"] - m2["best_epoch"] == patience or m2["epochs_run"] == cap):
            problems.append(f"{d.name}: best {m2['best_epoch']}, ran {m2['epochs_run']} (patience {patience}, cap {cap})")
        h = pd.read_csv(d / "history.csv")
        if abs(float(h.loc[h.epoch >= 1, "val_mae"].min()) - m2["val"]["mae"]) > 2e-5:
            problems.append(f"{d.name}: metrics val MAE isn't the history's best epoch")
    out["early_stop"] = {"patience": patience, "cap": cap,
                         "runs_at_cap": int(sum(m2["epochs_run"] == cap for m2 in mets))}
    # The original B (2026-11-14) ran older code; I record whether its recipe matched.
    orig = json.loads((ROOT / "runs/cnn" / ORIGINAL_B[0] / "manifest.json").read_text(encoding="utf-8"))
    out["original_B_recipe_matches"] = b_recipe(orig["config"]) == b_recipe(mans[0]["config"])
    out["original_B_code_matches"] = orig["code_sha256"] == mans[0]["code_sha256"]
    out["original_B_frames_match"] = (json.loads((ROOT / "runs/cnn" / ORIGINAL_B[0] / "metrics.json")
                                                 .read_text(encoding="utf-8"))["frames"] == mets[0]["frames"])
    if problems:
        raise SystemExit("consistency check failed:\n  " + "\n  ".join(problems))
    out["result"] = f"all {len(runs)} runs match on everything except learning rate, dropout and seed"
    return out


def stats_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per setting: mean and sample SD over the 3 seeds, plus each seed, epochs and minutes."""
    rows = []
    for s in settings():
        g = df[df["tag"] == s["tag"]].sort_values("seed")
        rows.append({"factor": "learning rate" if s["dropout"] == USED["dropout"] and s["lr"] != USED["lr"] else
                     "dropout" if s["lr"] == USED["lr"] and s["dropout"] != USED["dropout"] else "as used (both)",
                     "lr": s["lr"], "dropout": s["dropout"],
                     "val_mae_mean": g["val_mae"].mean(), "val_mae_sd": g["val_mae"].std(ddof=1),
                     **{f"val_mae_s{k}": v for k, v in zip(g["seed"], g["val_mae"])},
                     "kept_epochs": "/".join(str(int(e)) for e in g["best_epoch"]),
                     "epochs_run": "/".join(str(int(e)) for e in g["epochs_run"]),
                     "minutes_total": g["minutes"].sum(), "minutes_each": "/".join(f"{m:.1f}" for m in g["minutes"])})
    return pd.DataFrame(rows)


def write_markdown(st: pd.DataFrame, cons: dict, repro: dict) -> Path:
    """docs/results/hparam_check.md: the one place the slide, script and report take these numbers from."""
    lines = ["# After-the-fact learning-rate and dropout check (exploratory)", "",
             "Run 2026-11-30, after the frozen test, by `tools/hparam_check.py`. Model B (one-frame CNN), "
             "the same Gold run and recipe as the reported models; one setting changed at a time, seeds 0, 1 and 2. "
             "Metric: validation MAE at the kept epoch on B's own validation laps (steering units, −1 to +1; lower is "
             "better), the number that picks the epoch and the seed. No test-track data. No model was changed or "
             "re-selected, and nothing here was driven.", "",
             "**What this is and isn't.** A one-factor-at-a-time sensitivity check around the settings I had fixed "
             "before training, not a hyperparameter optimisation: learning rate and dropout were never varied "
             "together, nothing else was varied, and only B was retrained. Lower validation error here says nothing "
             "about driving; in this project the lowest validation error (R) drove worst on the unseen tracks.", "",
             "| Setting | Changed | Val MAE mean | SD (3 seeds) | Seed 0 | Seed 1 | Seed 2 | Kept epochs | Epochs run | Minutes |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in st.itertuples():
        lines.append(f"| lr {r.lr:g}, dropout {r.dropout:.0%} | {r.factor} | {r.val_mae_mean:.4f} | {r.val_mae_sd:.4f} | "
                     f"{r.val_mae_s0:.4f} | {r.val_mae_s1:.4f} | {r.val_mae_s2:.4f} | {r.kept_epochs} | {r.epochs_run} | "
                     f"{r.minutes_each} |")
    lines += ["", "Minutes are training time per seed (seed 0/1/2), including the per-epoch validation pass.", "",
              f"**Consistency:** {cons['result']}: Gold run {cons['gold'][0]}, frames {cons['frames']['train']:,} train / "
              f"{cons['frames']['val']:,} validation, {cons['n_params']:,} weights, input {cons['input_hw']}, early stop "
              f"after {cons['early_stop']['patience']} epochs without gain (cap {cons['early_stop']['cap']}; "
              f"{cons['early_stop']['runs_at_cap']} runs reached the cap), identical code hashes.", "",
              "**Rerun vs the original B** (2026-11-14, older code: recipe "
              f"{'matches' if cons['original_B_recipe_matches'] else 'differs'}, frames "
              f"{'match' if cons['original_B_frames_match'] else 'differ'}, code "
              f"{'matches' if cons['original_B_code_matches'] else 'differs'}):", ""]
    lines += [f"- seed {k}: original {v['original']:.4f}, rerun {v['rerun']:.4f}" for k, v in repro.items()]
    out = ROOT / "docs" / "results" / "hparam_check.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    todo = [(s, [k for k in SEEDS if k not in finished_seeds(s["tag"])]) for s in settings()]
    todo = [(s, k) for s, k in todo if k]
    if a.dry_run:
        for s, k in todo:
            print(f"would train {s['tag']} seeds {k}")
        print(f"{sum(len(k) for _, k in todo)} runs to train")
        return
    if not a.summary:
        log(f"start: {sum(len(k) for _, k in todo)} runs to train, Gold {GOLD}")
        for s, k in todo:
            train(s, k)

    df = summarise()
    expected = len(settings()) * len(SEEDS)
    df.to_csv(OUT / "summary.csv", index=False, float_format="%.6g")
    if len(df) < expected:
        sys.exit(f"only {len(df)} of {expected} runs are complete; nothing summarised beyond summary.csv")
    cons = verify_consistency(df)
    print(cons["result"])
    st = stats_table(df)
    st.to_csv(OUT / "stats.csv", index=False, float_format="%.6g")
    print(st.drop(columns=["minutes_total"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # How close the retrained 0.001 / 30% runs land to the original B (different code version).
    orig = {k: json.loads((ROOT / "runs/cnn" / r / "metrics.json").read_text())["val"]["mae"] for k, r in ORIGINAL_B.items()}
    base = df[(df.lr == USED["lr"]) & (df.dropout == USED["dropout"])].set_index("seed").val_mae.to_dict()
    repro = {k: {"original": orig[k], "rerun": base.get(k)} for k in SEEDS}
    print("rerun vs original B:", {k: (round(v["original"], 4), None if v["rerun"] is None else round(v["rerun"], 4))
                                   for k, v in repro.items()})

    code = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
            for f in ("hijacksim/model/net.py", "hijacksim/model/data.py", "hijacksim/model/train.py", "tools/hparam_check.py")}
    (OUT / "check_manifest.json").write_text(json.dumps({
        "what": "exploratory after-the-fact check of learning rate and dropout on model B; validation laps only; "
                "run after the frozen test; changes no frozen model",
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gold_run": GOLD, "seeds": SEEDS, "used": USED, "learning_rates": LRS, "dropouts": DROPOUTS,
        "runs_complete": int(len(df)), "runs_expected": expected,
        "metric": "val_mae at the kept epoch (B's own validation laps, the number that picks epoch and seed)",
        "rerun_vs_original_B": repro, "consistency": cons, "code_sha256_now": code,
        "scope": "one factor at a time around the fixed settings; not a joint search; B only; offline only, not driven",
    }, indent=1), encoding="utf-8")
    print("wrote", write_markdown(st, cons, repro).relative_to(ROOT))


if __name__ == "__main__":
    main()
