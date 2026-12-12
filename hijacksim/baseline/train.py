"""Train and save the classical baseline on a Gold run, scored on its validation laps.

Usage: .venv\\Scripts\\python.exe -m hijacksim.baseline.train [--gold data/gold/<run_id>] [--config configs/baseline.toml]

Steps:
1. Load Gold (newest complete run unless given), keep the training roles, check the image
   array's sha256 against the Gold manifest.
2. Compute lane features for every train/val frame (hijacksim/baseline/features.py).
3. For each reaction-delay shift k, fit gradient-boosted trees on training laps and score on
   validation laps. Pick k by validation MAE (the test tracks are never touched here).
4. At that k, also score simpler references: always-zero, training mean, ridge regression.
5. Save the model, predictions, metrics and a manifest to runs/baseline/<run_id>/, then
   write the results report.
"""
from __future__ import annotations

import argparse
import gzip
import json
import platform
import pickle
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from hijacksim import PROJECT_ROOT
from hijacksim.baseline.features import feature_names, lane_features
from hijacksim.hashing import sha256_file
from hijacksim.log import get_logger
from hijacksim.silver.build import git_commit

STAGE = "baseline.train"


def latest_complete(folder: Path) -> Path:
    """I train on the newest Gold run that finished (it has a manifest), never on a half-written one."""
    runs = [m.parent for m in sorted(folder.glob("*/manifest.json"))
            if json.loads(m.read_text(encoding="utf-8")).get("status") == "complete"]
    if not runs:
        raise FileNotFoundError(f"no complete run in {folder}")
    return runs[-1]


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, R² and turn-direction accuracy, the same metrics every network is scored with."""
    err = p - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    turn = np.abs(y) > 0.3
    return {
        "n": int(len(y)),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "r2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
        "mae_turns": float(np.abs(err[turn]).mean()) if turn.any() else float("nan"),
        "turn_direction_agree": float((np.sign(p[turn]) == np.sign(y[turn])).mean()) if turn.any() else float("nan"),
    }


def ridge_matrix(X: np.ndarray) -> np.ndarray:
    """Ridge regression can't take missing lane features, so I fill them and add is-missing flags (boosting handles NaN itself)."""
    # Ridge can't take NaN: I fill with 0 and add a 0/1 "missing" column per feature.
    miss = np.isnan(X)
    return np.hstack([np.nan_to_num(X, nan=0.0), miss.astype(np.float32)])


def main(argv: list[str] | None = None) -> Path:
    """Extract lane features, pick the reaction delay on validation, train ridge and gradient-boosted trees, save the run."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/baseline.toml")
    ap.add_argument("--gold", type=Path, help="Gold run folder (default: newest complete run)")
    args = ap.parse_args(argv)

    cfg_path = PROJECT_ROOT / args.config
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    gold_run = (PROJECT_ROOT / args.gold) if args.gold else latest_complete(PROJECT_ROOT / cfg["paths"]["gold_dir"])
    gm = json.loads((gold_run / "manifest.json").read_text(encoding="utf-8"))
    img_path = gold_run / gm["outputs"]["images"]["file"]
    if sha256_file(img_path) != gm["outputs"]["images"]["sha256"]:
        raise ValueError(f"{img_path}: sha256 differs from the Gold manifest")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = PROJECT_ROOT / cfg["paths"]["runs_dir"] / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    log = get_logger(STAGE, run_id, out_dir / "train.log")

    idx = pd.read_csv(gold_run / gm["outputs"]["index"]["file"], keep_default_na=False,
                      dtype={"session": str, "flags": str}, low_memory=False)
    idx = idx[(idx["array_row"] >= 0) & idx["split"].isin(["train", "val"]) & idx["track_role"].isin(cfg["data"]["roles"])]
    idx = idx.reset_index(drop=True)
    imgs = np.load(img_path, mmap_mode="r")
    log.info(f"Gold run {gold_run.name}: {int((idx['split'] == 'train').sum()):,} train / "
             f"{int((idx['split'] == 'val').sum()):,} val frames")

    names = feature_names()
    X = np.stack([lane_features(np.asarray(imgs[r])) for r in idx["array_row"].to_numpy()])
    log.info(f"features: {X.shape}; share of frames with yellow line seen in the lowest band: "
             f"{float(np.mean(~np.isnan(X[:, names.index('yellow_b5_x')]))):.3f}")
    tr = (idx["split"] == "train").to_numpy()
    va = ~tr
    m_cfg = cfg["model"]

    def hgb() -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(max_iter=m_cfg["max_iter"], learning_rate=m_cfg["learning_rate"],
                                             max_leaf_nodes=m_cfg["max_leaf_nodes"],
                                             l2_regularization=m_cfg["l2_regularization"],
                                             random_state=m_cfg["random_state"])

    by_shift = {}
    for k in cfg["data"]["shifts"]:
        y = pd.to_numeric(idx[f"steer_shift_{k}"], errors="coerce").to_numpy()
        ok = ~np.isnan(y)
        model = hgb().fit(X[tr & ok], y[tr & ok])
        by_shift[k] = metrics(y[va & ok], model.predict(X[va & ok]))
        log.info(f"shift {k}: val MAE {by_shift[k]['mae']:.4f}")
    best_k = min(by_shift, key=lambda k: by_shift[k]["mae"])
    log.info(f"picked shift {best_k} ({best_k * 0.05:.2f} s) on validation MAE")

    y = pd.to_numeric(idx[f"steer_shift_{best_k}"], errors="coerce").to_numpy()
    ok = ~np.isnan(y)
    model = hgb().fit(X[tr & ok], y[tr & ok])
    ridge = Ridge(alpha=m_cfg["ridge_alpha"]).fit(ridge_matrix(X[tr & ok]), y[tr & ok])
    train_mean = float(y[tr & ok].mean())

    preds = {
        "zero": np.zeros(len(y)),
        "train_mean": np.full(len(y), train_mean),
        "ridge": ridge.predict(ridge_matrix(X)),
        "hgb": model.predict(X),
    }
    results: dict[str, Any] = {"val": {}, "train": {}, "val_by_track": {}}
    for name, p in preds.items():
        results["val"][name] = metrics(y[va & ok], p[va & ok])
        results["train"][name] = metrics(y[tr & ok], p[tr & ok])
        results["val_by_track"][name] = {t: metrics(y[va & ok & (idx["track"] == t).to_numpy()],
                                                    p[va & ok & (idx["track"] == t).to_numpy()])
                                         for t in sorted(idx["track"].unique())}
    log.info(f"val MAE  zero {results['val']['zero']['mae']:.4f} | mean {results['val']['train_mean']['mae']:.4f} | "
             f"ridge {results['val']['ridge']['mae']:.4f} | trees {results['val']['hgb']['mae']:.4f}")

    with open(out_dir / "model.pkl", "wb") as f:
        pickle.dump({"model": model, "feature_names": names, "shift": best_k}, f)
    pred_df = idx.loc[va, ["session", "track", "unit", "frame_idx", "array_row"]].copy()
    pred_df["y_true"] = y[va]
    for name, p in preds.items():
        pred_df[f"pred_{name}"] = p[va]
    with gzip.GzipFile(out_dir / "predictions_val.csv.gz", "wb", mtime=0) as gz:
        gz.write(pred_df.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    metrics_out = {"shift_search_val": {str(k): v for k, v in by_shift.items()}, "best_shift": best_k, **results}
    (out_dir / "metrics.json").write_text(json.dumps(metrics_out, indent=1), encoding="utf-8")

    manifest = {
        "stage": "baseline", "run_id": run_id, "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gold_run": gold_run.name, "gold_images_sha256": gm["outputs"]["images"]["sha256"],
        "gold_index_sha256": gm["outputs"]["index"]["sha256"],
        "config_file": args.config, "config_sha256": sha256_file(cfg_path), "config": cfg,
        "code_sha256": {f: sha256_file(PROJECT_ROOT / f) for f in
                        ("hijacksim/baseline/features.py", "hijacksim/baseline/train.py")},
        "git_commit": git_commit(), "python": sys.version.split()[0], "platform": platform.platform(),
        "sklearn": sklearn.__version__, "numpy": np.__version__,
        "frames": {"train": int((tr & ok).sum()), "val": int((va & ok).sum())},
        "best_shift": best_k, "val_mae": results["val"]["hgb"]["mae"],
        "outputs": {f: sha256_file(out_dir / f) for f in ("model.pkl", "predictions_val.csv.gz", "metrics.json")},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log.info(f"saved -> {out_dir}")

    from hijacksim.baseline.report import write_report
    log.info(f"report: {write_report(out_dir, cfg, imgs, idx, X)}")
    return out_dir


if __name__ == "__main__":
    main()
