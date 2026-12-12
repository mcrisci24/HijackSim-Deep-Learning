"""Train the behaviour-cloning CNN for one model (A, B, C, or the CNN+GRU G), one run per seed.

Usage: .venv\\Scripts\\python.exe -m hijacksim.model.train --model A [--seeds 0 1 2] [--max-epochs N]
       [--gold data/gold/<run_id>] [--config configs/model.toml]

What I do, in order:
1. Load the model's frames from Gold (newest complete run unless given), check the image
   array's sha256, crop the sky, compute channel stats on the training frames only.
2. Sanity checks before real training: the network can memorise a tiny batch, and the
   untrained network predicts near zero (its error matches "always steer straight").
3. For each seed: train with augmentation, score validation laps every epoch, record
   diagnostics (losses, train-vs-val gap, gradient norms, prediction spread, learning rate,
   time, GPU memory), keep the best epoch by validation MAE, stop early when it stalls.
4. Score the best epoch in detail (overall, per track, per lap, per steering range, flip
   consistency, brightness sensitivity, inference speed) and save weights, predictions,
   per-epoch history, metrics and a manifest to runs/cnn/<run_id>/.
5. Rewrite the model-comparison report (hijacksim/model/report.py).

Validation laps only: the test tracks are never loaded here.
"""
from __future__ import annotations

import os

# Deterministic cuBLAS needs this set before CUDA starts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import tomllib  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from hijacksim import PROJECT_ROOT  # noqa: E402
from hijacksim.baseline.train import latest_complete, metrics  # noqa: E402
from hijacksim.hashing import sha256_file  # noqa: E402
from hijacksim.log import get_logger  # noqa: E402
from hijacksim.model.data import (ModelData, augment, augment01, gather, load_model_data, normalise, to01,  # noqa: E402
                                  to_input)
from hijacksim.model.net import build_net, n_params, seq_len_of  # noqa: E402
from hijacksim.silver.build import git_commit  # noqa: E402

STAGE = "model.train"
CODE_FILES = ("hijacksim/model/net.py", "hijacksim/model/data.py", "hijacksim/model/train.py",
              "hijacksim/attack/defence.py", "hijacksim/attack/render.py")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict(model: nn.Module, d: ModelData, rows: np.ndarray, device: torch.device, bs: int = 1024,
            transform=None, current_only: bool = False) -> np.ndarray:
    """Predictions for the given rows, no augmentation. transform(x01) can alter the 0-1 images.

    current_only (GRU only): every frame of the window replaced by the newest one, so the model
    gets no motion or history. The gap to the normal MAE shows how much it uses the past.
    """
    model.eval()
    seq = 1 if d.hist is None else d.hist.shape[1]
    bs = max(1, bs // seq)   # windows hold seq frames each; keep the frames per batch about the same
    out = []
    for i in range(0, len(rows), bs):
        r = rows[i:i + bs]
        if current_only:
            u8 = d.images[torch.as_tensor(r, device=d.images.device)].to(device)
            u8 = u8.unsqueeze(1).expand(-1, seq, -1, -1, -1)
        else:
            u8 = gather(d, r, device)
        x = to_input(u8, d.mean, d.std) if transform is None else normalise(transform(to01(u8)), d.mean, d.std)
        out.append(model(x).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, dtype=np.float32)


def sanity_checks(d: ModelData, cfg: dict, mcfg: dict, device: torch.device, log) -> dict[str, Any]:
    """Two quick checks that the pipeline can learn at all, before any real training."""
    t = cfg["train"]
    set_seed(0)
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(d.train_rows, size=t["overfit_frames"], replace=False))
    x = to_input(gather(d, rows, device), d.mean, d.std)
    y = d.y[rows].to(device)
    net = build_net(mcfg, cfg, tuple(d.images.shape[1:3]), dropout=0.0).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    net.train()
    first = None
    for _ in range(t["overfit_steps"]):
        opt.zero_grad()
        loss = ((net(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
    final = float(((net.eval()(x) - y) ** 2).mean())
    var = float(y.var())
    overfit = {"frames": len(rows), "steps": t["overfit_steps"], "mse_start": first, "mse_end": final,
               "label_variance": var, "passed": final < 0.01 * var}
    log.info(f"sanity: memorise {len(rows)} frames: MSE {first:.4f} -> {final:.6f} "
             f"(label variance {var:.4f}) {'PASS' if overfit['passed'] else 'FAIL'}")
    return {"overfit_tiny_batch": overfit}


def epoch_eval(model, d, device, train_eval_rows, cfg) -> dict[str, Any]:
    yv = d.y[d.val_rows].numpy()
    pv = predict(model, d, d.val_rows, device)
    pt = predict(model, d, train_eval_rows, device)
    mv = metrics(yv, pv)
    mt = metrics(d.y[train_eval_rows].numpy(), pt)
    row = {"val_mse": mv["rmse"] ** 2, "val_mae": mv["mae"], "val_rmse": mv["rmse"], "val_r2": mv["r2"],
           "val_turn_dir": mv["turn_direction_agree"], "train_eval_mae": mt["mae"], "train_eval_mse": mt["rmse"] ** 2,
           "pred_std_val": float(pv.std()), "label_std_val": float(yv.std()),
           "pred_outside_unit_range": float((np.abs(pv) > 1).mean())}
    tracks = d.idx.loc[d.val_rows, "track"].to_numpy()
    for tr in sorted(set(tracks)):
        row[f"val_mae_{tr}"] = float(np.abs(pv[tracks == tr] - yv[tracks == tr]).mean())
    return row


def train_one(d: ModelData, cfg: dict, mcfg: dict, seed: int, device: torch.device, max_epochs: int, out_dir: Path,
              log):
    t, aug = cfg["train"], cfg["augment"]
    set_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    in_hw = tuple(d.images.shape[1:3])
    model = build_net(mcfg, cfg, in_hw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=t["lr_factor"], patience=t["lr_patience"])
    rng = np.random.default_rng(seed)
    train_eval_rows = np.sort(rng.choice(d.train_rows, size=min(cfg["data"]["train_eval_frames"], len(d.train_rows)),
                                         replace=False))
    # Models R and D (the defence): road patches drawn into training frames before brightness/contrast.
    patches = None
    if mcfg.get("patch_aug"):
        if seq_len_of(mcfg) > 1:
            raise NotImplementedError("patch augmentation is only built for one-frame models")
        from hijacksim.attack.defence import PatchAugmenter
        patches = PatchAugmenter(mcfg["patch_aug"], cfg["data"]["crop_top"], device, seed)
    named = [(n, p) for n, p in model.named_parameters() if p.dim() > 1]
    first_name, last_name = named[0][0], named[-1][0]

    history = []
    row = {"epoch": 0, "lr": t["lr"], "train_loss": float("nan"), "train_mae_aug": float("nan"),
           "grad_norm_mean": float("nan"), "grad_norm_max": float("nan"),
           "grad_norm_first_layer": float("nan"), "grad_norm_last_layer": float("nan"),
           "weight_norm": float(sum(p.detach().norm() ** 2 for p in model.parameters()) ** 0.5),
           "seconds": 0.0, "gpu_mem_peak_mb": 0.0, **epoch_eval(model, d, device, train_eval_rows, cfg)}
    history.append(row)
    log.info(f"seed {seed} epoch 0 (untrained): val MAE {row['val_mae']:.4f}, pred std {row['pred_std_val']:.4f}")

    best, best_epoch, stall = float("inf"), 0, 0
    bs = t["batch_size"]
    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        order = rng.permutation(d.train_rows)
        losses, maes, gnorms, g_first, g_last = [], [], [], [], []
        for i in range(0, len(order), bs):
            u8 = gather(d, order[i:i + bs], device)
            if patches is None:
                x01, y = augment(u8, d.y[order[i:i + bs]].to(device), aug, gen)
            else:
                clean = to01(u8)
                yb = d.y[order[i:i + bs]].to(device)
                patches.maybe_refresh(model, clean, d.mean.to(device), d.std.to(device),
                                      lambda z: augment01(z, torch.zeros(len(z), device=device), aug, gen)[0])
                x01, y = augment01(patches(clean), yb, aug, gen)
            pred = model(normalise(x01, d.mean, d.std))
            loss = ((pred - y) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Total gradient norm (no clipping: max_norm=inf only measures it).
            gnorms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))))
            params = dict(model.named_parameters())
            g_first.append(float(params[first_name].grad.norm()))
            g_last.append(float(params[last_name].grad.norm()))
            opt.step()
            losses.append(float(loss))
            maes.append(float((pred.detach() - y).abs().mean()))
        ev = epoch_eval(model, d, device, train_eval_rows, cfg)
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": float(np.mean(losses)),
               "train_mae_aug": float(np.mean(maes)), "grad_norm_mean": float(np.mean(gnorms)),
               "grad_norm_max": float(np.max(gnorms)), "grad_norm_first_layer": float(np.mean(g_first)),
               "grad_norm_last_layer": float(np.mean(g_last)),
               "weight_norm": float(sum(p.detach().norm() ** 2 for p in model.parameters()) ** 0.5),
               "seconds": time.perf_counter() - t0,
               "gpu_mem_peak_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0, **ev}
        if not np.isfinite(row["train_loss"]):
            raise FloatingPointError(f"seed {seed} epoch {epoch}: training loss is {row['train_loss']}")
        history.append(row)
        sched.step(ev["val_mae"])
        improved = ev["val_mae"] < best - 1e-5
        if improved:
            best, best_epoch, stall = ev["val_mae"], epoch, 0
            torch.save(model.state_dict(), out_dir / "model_best.pt")
        else:
            stall += 1
        log.info(f"seed {seed} epoch {epoch:2d}: train loss {row['train_loss']:.4f} | train MAE (no aug) "
                 f"{ev['train_eval_mae']:.4f} | val MAE {ev['val_mae']:.4f} | grad {row['grad_norm_mean']:.3f} | "
                 f"lr {row['lr']:.1e} | {row['seconds']:.1f}s{'  *best' if improved else ''}")
        if stall >= t["early_stop_patience"]:
            log.info(f"seed {seed}: early stop, no val improvement for {stall} epochs")
            break
    torch.save(model.state_dict(), out_dir / "model_last.pt")
    if patches is not None:
        (out_dir / "patch_aug.json").write_text(json.dumps(patches.stats, indent=1), encoding="utf-8")
        if patches.adversarial:
            torch.save(torch.sigmoid(patches.bank.detach()).cpu(), out_dir / "patch_bank_last.pt")
    model.load_state_dict(torch.load(out_dir / "model_best.pt", map_location=device))
    return model, pd.DataFrame(history), best_epoch, train_eval_rows


def detailed_eval(model, d: ModelData, cfg: dict, device: torch.device, train_eval_rows: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Every metric I report for the best epoch, plus the per-frame validation predictions."""
    e = cfg["eval"]
    yv = d.y[d.val_rows].numpy()
    pv = predict(model, d, d.val_rows, device)
    vi = d.idx.loc[d.val_rows].reset_index(drop=True)
    out: dict[str, Any] = {"val": metrics(yv, pv),
                           "train_no_aug": metrics(d.y[train_eval_rows].numpy(), predict(model, d, train_eval_rows, device))}
    out["val"]["bias"] = float((pv - yv).mean())
    out["val"]["max_abs_error"] = float(np.abs(pv - yv).max())
    out["val"]["p95_abs_error"] = float(np.quantile(np.abs(pv - yv), 0.95))
    out["val_by_track"] = {t: metrics(yv[vi["track"] == t], pv[vi["track"] == t]) for t in sorted(vi["track"].unique())}
    bins = e["steer_bins"]
    cut = pd.cut(yv, bins, include_lowest=True)
    out["val_by_steer_bin"] = {str(b): {"n": int((cut == b).sum()),
                                        "mae": float(np.abs(pv[cut == b] - yv[cut == b]).mean()) if (cut == b).any() else None,
                                        "bias": float((pv[cut == b] - yv[cut == b]).mean()) if (cut == b).any() else None}
                               for b in cut.categories}
    # Flip consistency: a mirrored road should give the mirrored steering.
    pf = predict(model, d, d.val_rows, device, transform=lambda x: x.flip(-1))
    out["flip"] = {"mean_abs_sum": float(np.abs(pv + pf).mean()), "mae_vs_negated_label": float(np.abs(pf + yv).mean())}
    # Brightness sensitivity: the whole image scaled, as a crude lighting change.
    out["brightness"] = {str(b): float(np.abs(predict(model, d, d.val_rows, device,
                                                      transform=lambda x, b=b: (x * b).clamp(0, 1)) - yv).mean())
                         for b in e["brightness_probe"]}
    if d.hist is not None:
        # Does the GRU use the past? Same frames, but the window holds only the current frame.
        pc = predict(model, d, d.val_rows, device, current_only=True)
        out["history_ablation"] = {"mae_full_window": float(np.abs(pv - yv).mean()),
                                   "mae_current_frame_only": float(np.abs(pc - yv).mean()),
                                   "mean_abs_change_in_prediction": float(np.abs(pc - pv).mean())}
    # Inference speed: closed-loop driving needs well under 50 ms per frame (20 Hz). For the GRU
    # one "frame" is a whole window, which is what it runs for every new frame while driving.
    x1 = to_input(gather(d, d.val_rows[:1], device), d.mean, d.std)
    xb = to_input(gather(d, d.val_rows[:256], device), d.mean, d.std)
    model.eval()
    with torch.no_grad():
        for _ in range(20):
            model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat = (time.perf_counter() - t0) / 200
        t0 = time.perf_counter()
        for _ in range(20):
            model(xb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        thr = 20 * 256 / (time.perf_counter() - t0)
    out["speed"] = {"latency_ms_batch1": lat * 1000, "frames_per_s_batch256": thr, "device": str(device)}
    pred_df = vi[["session", "track", "unit_kind", "unit", "frame_idx", "array_row", "activeNode", "totalNodes"]].copy()
    pred_df["y_true"] = yv
    pred_df["pred"] = pv
    pred_df["pred_flipped"] = pf
    return out, pred_df


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=["A", "B", "C", "G", "R", "D"])
    ap.add_argument("--config", default="configs/model.toml")
    ap.add_argument("--gold", type=Path)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--max-epochs", type=int, help="override (smoke tests)")
    ap.add_argument("--tag", default="", help="suffix for the run folder, e.g. 'smoke'")
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE",
                    help="ablation: change one config value (needs --tag), e.g. augment.flip_prob=0")
    args = ap.parse_args(argv)

    cfg_path = PROJECT_ROOT / args.config
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    if args.set and not args.tag:
        raise SystemExit("--set changes the recipe, so give the run a --tag (it's reported as an ablation)")
    for item in args.set:
        key, value = item.split("=", 1)
        section, name = key.split(".")
        cfg[section][name] = tomllib.loads(f"v = {value}")["v"]
    mcfg = cfg["models"][args.model]
    gold_run = (PROJECT_ROOT / args.gold) if args.gold else latest_complete(PROJECT_ROOT / cfg["paths"]["gold_dir"])
    seeds = args.seeds if args.seeds else cfg["train"]["seeds"]
    max_epochs = args.max_epochs or cfg["train"]["max_epochs"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    group = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runs_dir = PROJECT_ROOT / cfg["paths"]["runs_dir"]
    glog = get_logger(STAGE, f"{group}_{args.model}")
    glog.info(f"model {args.model} ({mcfg['note']}), seeds {seeds}, Gold {gold_run.name}, device {device}")

    match_n = None
    if mcfg.get("match_train_frames_of"):
        ref = cfg["models"][mcfg["match_train_frames_of"]]
        from hijacksim.model.data import read_gold_index, select_frames
        ref_sel = select_frames(read_gold_index(gold_run), ref["roles"], cfg["data"]["label_shift"])
        match_n = int((ref_sel["split"] == "train").sum())
        glog.info(f"matching model {mcfg['match_train_frames_of']}'s training-frame count: {match_n:,}")
    seq_len = seq_len_of(mcfg)
    d = load_model_data(gold_run, mcfg["roles"], cfg["data"]["label_shift"], cfg["data"]["crop_top"], device,
                        cfg["data"]["gpu_data_max_gb"], match_n, log=glog, seq_len=seq_len,
                        max_gap_s=mcfg.get("max_gap_s", 0.1))
    glog.info(f"train {len(d.train_rows):,} / val {len(d.val_rows):,} frames; "
              f"train mean {d.mean.tolist()} std {d.std.tolist()}")
    # A random batch, not the first rows: those all come from one session and aren't representative.
    probe = np.sort(np.random.default_rng(0).choice(d.train_rows, size=min(2048, len(d.train_rows)), replace=False))
    first = to_input(gather(d, probe, device), d.mean, d.std)
    input_check = {"shape": list(first.shape), "mean": float(first.mean()), "std": float(first.std())}
    sanity = sanity_checks(d, cfg, mcfg, device, glog)
    sanity["first_batch_normalised"] = input_check
    if not sanity["overfit_tiny_batch"]["passed"]:
        raise RuntimeError("the network couldn't memorise a tiny batch; something in the pipeline is broken")

    out_dirs = []
    for seed in seeds:
        run_id = f"{group}_{args.model}_s{seed}" + (f"_{args.tag}" if args.tag else "")
        out_dir = runs_dir / run_id
        out_dir.mkdir(parents=True, exist_ok=False)
        log = get_logger(STAGE, run_id, out_dir / "train.log")
        manifest: dict[str, Any] = {
            "stage": "cnn", "run_id": run_id, "group": group, "model": args.model, "seed": seed, "tag": args.tag,
            "status": "training", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "gold_run": gold_run.name, "gold_images_sha256": d.gold_manifest["outputs"]["images"]["sha256"],
            "gold_index_sha256": d.gold_manifest["outputs"]["index"]["sha256"],
            "config_file": args.config, "config_sha256": sha256_file(cfg_path), "config": cfg,
            "config_overrides": args.set,
            "code_sha256": {f: sha256_file(PROJECT_ROOT / f) for f in CODE_FILES}, "git_commit": git_commit(),
            "python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform(),
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        t0 = time.perf_counter()
        model, hist, best_epoch, train_eval_rows = train_one(d, cfg, mcfg, seed, device, max_epochs, out_dir, log)
        res, pred_df = detailed_eval(model, d, cfg, device, train_eval_rows)
        res.update({"best_epoch": best_epoch, "epochs_run": int(hist["epoch"].max()),
                    "train_seconds": time.perf_counter() - t0, "sanity": sanity,
                    "n_params": n_params(model), "input_hw": list(d.images.shape[1:3]),
                    "arch": mcfg.get("arch", "pilotnet"), "seq_len": seq_len,
                    "padded_window_share_val": float((d.hist[d.val_rows, 0] == d.hist[d.val_rows, 1]).mean())
                    if d.hist is not None else None,
                    "frames": {"train": len(d.train_rows), "val": len(d.val_rows),
                               "train_by_track": d.idx.loc[d.train_rows, "track"].value_counts().sort_index().to_dict(),
                               "val_by_track": d.idx.loc[d.val_rows, "track"].value_counts().sort_index().to_dict()},
                    "train_channel_mean": d.mean.tolist(), "train_channel_std": d.std.tolist()})
        hist.to_csv(out_dir / "history.csv", index=False, lineterminator="\n", float_format="%.6g")
        with gzip.GzipFile(out_dir / "predictions_val.csv.gz", "wb", mtime=0) as gz:
            gz.write(pred_df.to_csv(index=False, lineterminator="\n").encode("utf-8"))
        (out_dir / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        manifest.update({"status": "complete", "best_epoch": best_epoch, "val_mae": res["val"]["mae"],
                         "outputs": {f: sha256_file(out_dir / f) for f in
                                     ("model_best.pt", "model_last.pt", "history.csv", "predictions_val.csv.gz",
                                      "metrics.json")}})
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        log.info(f"seed {seed}: best epoch {best_epoch}, val MAE {res['val']['mae']:.4f} "
                 f"(R2 {res['val']['r2']:.3f}) -> {out_dir}")
        out_dirs.append(out_dir)

    if not args.no_report:
        from hijacksim.model.report import write_report
        glog.info(f"report: {write_report(cfg, glog)}")
    return out_dirs


if __name__ == "__main__":
    main()
