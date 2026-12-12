"""Score every CNN seed on the validation laps of all five training tracks.

Usage: .venv\\Scripts\\python.exe -m hijacksim.model.cross_eval

Each model is validated on its own tracks during training, so A (2 tracks) and B/C (5 tracks)
aren't scored on the same frames there. Here every seed of every model is scored on the same
frames: the Gold validation laps of all five training tracks. For A, the three extra tracks
are scenery it never trained on, which previews generalisation without touching the sealed
test tracks (exploratory; the real answer comes from the test tracks once, at the end).

Output: runs/cnn_eval/<run_id>/metrics.json and manifest.json.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from hijacksim import PROJECT_ROOT
from hijacksim.baseline.train import latest_complete, metrics
from hijacksim.hashing import sha256_file
from hijacksim.log import get_logger
from hijacksim.model.data import ModelData, load_model_data
from hijacksim.model.net import build_net, seq_len_of
from hijacksim.model.report import load_runs, main_groups
from hijacksim.silver.build import git_commit


@torch.no_grad()
def predict_with(run_dir: Path, man: dict, met: dict, d: ModelData, rows: np.ndarray, device) -> np.ndarray:
    """One saved run's predictions, built from that run's own config (architecture, window length)."""
    from hijacksim.model.train import predict
    rcfg = man["config"]
    mcfg = rcfg["models"][man["model"]]
    net = build_net(mcfg, rcfg, tuple(met["input_hw"])).to(device)
    net.load_state_dict(torch.load(run_dir / "model_best.pt", map_location=device))
    seq = seq_len_of(mcfg)
    if seq > 1 and (d.hist is None or d.hist.shape[1] != seq):
        raise ValueError(f"{run_dir.name} needs windows of {seq} frames")
    # The model's own channel stats, not the ones computed for this evaluation set.
    dd = dataclasses.replace(d, hist=d.hist if seq > 1 else None,
                             mean=torch.tensor(met["train_channel_mean"]), std=torch.tensor(met["train_channel_std"]))
    return predict(net, dd, rows, device)


def main(argv: list[str] | None = None) -> Path:
    # No options yet, but I parse argv so `--help` prints usage instead of starting a full run.
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    cfg = tomllib.loads((PROJECT_ROOT / "configs/model.toml").read_text(encoding="utf-8"))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = PROJECT_ROOT / "runs/cnn_eval" / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    log = get_logger("model.cross_eval", run_id, out_dir / "cross_eval.log")
    groups = main_groups(load_runs(PROJECT_ROOT / cfg["paths"]["runs_dir"]))
    gold = latest_complete(PROJECT_ROOT / cfg["paths"]["gold_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Windows for the GRU, built once at the longest window any model needs.
    seqs = {seq_len_of(r["manifest"]["config"]["models"][r["model"]]) for g in groups.values() for _, r in g.iterrows()}
    d = load_model_data(gold, ["train", "train_extra"], cfg["data"]["label_shift"], cfg["data"]["crop_top"], device,
                        cfg["data"]["gpu_data_max_gb"], log=log, seq_len=max(seqs))
    if len(seqs - {1}) > 1:
        raise ValueError(f"more than one GRU window length among the models: {sorted(seqs)}")
    rows = d.val_rows
    y = d.y[rows].numpy()
    tracks = d.idx.loc[rows, "track"].to_numpy()
    res: dict = {"gold_run": gold.name, "frames_by_track": {t: int((tracks == t).sum()) for t in sorted(set(tracks))},
                 "models": {}}
    for model, g in groups.items():
        for _, r in g.iterrows():
            if r["manifest"]["gold_run"] != gold.name:
                raise ValueError(f"{r['run_id']} was trained on Gold {r['manifest']['gold_run']}, not {gold.name}")
            p = predict_with(r["dir"], r["manifest"], r["metrics"], d, rows, device)
            trained_on = sorted(r["metrics"]["frames"]["train_by_track"])
            per = {t: {**metrics(y[tracks == t], p[tracks == t]), "seen_in_training": t in trained_on}
                   for t in sorted(set(tracks))}
            res["models"].setdefault(model, {})[str(r["seed"])] = {"run_id": r["run_id"], "all": metrics(y, p), "by_track": per}
            log.info(f"{model} seed {r['seed']}: " + ", ".join(f"{t} {v['mae']:.4f}" for t, v in per.items()))
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    manifest = {"stage": "cnn_eval", "run_id": run_id, "status": "complete",
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "gold_run": gold.name,
                "git_commit": git_commit(), "python": sys.version.split()[0], "torch": torch.__version__,
                "code_sha256": sha256_file(PROJECT_ROOT / "hijacksim/model/cross_eval.py"),
                "runs": {m: list(g["run_id"]) for m, g in groups.items()},
                "outputs": {"metrics.json": sha256_file(out_dir / "metrics.json")}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log.info(f"saved -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
