"""Write the model-comparison report: every model, every metric, every diagnostic, with figures.

Usage: .venv\\Scripts\\python.exe -m hijacksim.model.report

It reads every complete CNN run in runs/cnn/ (the newest group of seeds per model, plus any
tagged ablation runs) and the newest classical baseline, then rewrites
docs/results/model_comparison.md. All numbers come from the saved runs; nothing is retyped.
Everything here is validation laps of the training tracks. The test tracks stay sealed.
"""
from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from hijacksim import PROJECT_ROOT  # noqa: E402
from hijacksim.cache import ArrayCache  # noqa: E402
from hijacksim.hashing import sha256_bytes, sha256_file  # noqa: E402
from hijacksim.baseline.report import BLUE, GRID, INK, INK2, ORANGE, SURFACE, _style  # noqa: E402
from hijacksim.baseline.train import latest_complete  # noqa: E402

MODEL_COLOURS = {"A": BLUE, "B": "#2a9d5c", "C": "#7b4fd0", "G": "#c2185b", "R": "#8a6d3b", "D": "#e07b00"}
SEED_SHADES = ["#2a78d6", "#7fb0ea", "#0f4a8f", "#a9c8f0", "#1d5fb0"]
GREY = "#8a8985"


def mname(model: str) -> str:
    """How a model is named in the report and videos: 'CNN A', or 'CNN+GRU G' for the sequence model."""
    return "CNN+GRU G" if model == "G" else f"CNN {model}"


# ---------- loading ----------

def load_runs(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for m in sorted(runs_dir.glob("*/manifest.json")):
        man = json.loads(m.read_text(encoding="utf-8"))
        if man.get("status") != "complete":
            continue
        met = json.loads((m.parent / "metrics.json").read_text(encoding="utf-8"))
        rows.append({"run_id": man["run_id"], "group": man["group"], "model": man["model"], "seed": man["seed"],
                     "tag": man.get("tag", ""), "dir": m.parent, "manifest": man, "metrics": met})
    return pd.DataFrame(rows)


def main_groups(runs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The newest untagged group of seeds for each model letter."""
    out = {}
    if runs.empty:
        return out
    plain = runs[runs["tag"] == ""]
    for model, g in plain.groupby("model"):
        newest = g["group"].max()
        out[model] = g[g["group"] == newest].sort_values("seed").reset_index(drop=True)
    return out


def preds(run_dir: Path) -> pd.DataFrame:
    return pd.read_csv(run_dir / "predictions_val.csv.gz", dtype={"session": str})


def baseline_preds(base_dir: Path) -> pd.DataFrame:
    return pd.read_csv(base_dir / "predictions_val.csv.gz", dtype={"session": str})


# ---------- statistics ----------

def lap_bootstrap(err_a: np.ndarray, err_b: np.ndarray, unit: np.ndarray, reps: int, seed: int = 0) -> tuple[float, float, float]:
    """MAE(a) - MAE(b) with a 95% interval, resampling whole validation laps (frames in a lap are correlated)."""
    units, inv = np.unique(unit, return_inverse=True)
    sa = np.bincount(inv, weights=np.abs(err_a))
    sb = np.bincount(inv, weights=np.abs(err_b))
    n = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(units), size=(reps, len(units)))
    diffs = (sa[pick].sum(1) - sb[pick].sum(1)) / n[pick].sum(1)
    point = (sa.sum() - sb.sum()) / n.sum()
    return float(point), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def fmt(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def pm(vals, nd=3):
    v = np.asarray(vals, dtype=float)
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else f"{v.mean():.{nd}f}"


# ---------- figures ----------

def fig_learning_curves(g: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.4), facecolor=SURFACE)
    ax = ax.ravel()
    for i, r in g.iterrows():
        h = pd.read_csv(r["dir"] / "history.csv")
        c = SEED_SHADES[i % len(SEED_SHADES)]
        best = r["metrics"]["best_epoch"]
        ax[0].plot(h["epoch"], h["train_loss"], color=c, lw=1.2, ls="--", label=f"seed {r['seed']} train (augmented)")
        ax[0].plot(h["epoch"], h["val_mse"], color=c, lw=1.6, label=f"seed {r['seed']} validation")
        ax[1].plot(h["epoch"][1:], h["train_eval_mae"][1:], color=c, lw=1.2, ls="--", label=f"seed {r['seed']} train (no aug)")
        ax[1].plot(h["epoch"][1:], h["val_mae"][1:], color=c, lw=1.6, label=f"seed {r['seed']} validation")
        ax[1].plot(best, h.loc[h["epoch"] == best, "val_mae"], "o", color=c, mec=INK, ms=6)
        ax[2].plot(h["epoch"], h["val_mae"] - h["train_eval_mae"], color=c, lw=1.6, label=f"seed {r['seed']}")
        ax[3].plot(h["epoch"], h["lr"], color=c, lw=1.6, label=f"seed {r['seed']}")
    for a in ax:
        _style(a)
        a.set_xlabel("epoch", fontsize=8, color=INK2)
    ax[0].set_title("Loss (MSE). Epoch 0 = untrained", loc="left", fontsize=9, color=INK)
    ax[0].set_yscale("log")
    ax[1].set_title("MAE from epoch 1: train (no aug) vs validation; dot = kept epoch", loc="left", fontsize=9, color=INK)
    ax[1].set_ylim(None, None)
    ax[2].set_title("Generalisation gap: validation MAE − train MAE", loc="left", fontsize=9, color=INK)
    ax[2].axhline(0, color=GREY, lw=0.8)
    ax[3].set_title("Learning rate (halved when validation stalls)", loc="left", fontsize=9, color=INK)
    ax[3].set_yscale("log")
    for a in ax:
        a.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_training_health(g: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.4), facecolor=SURFACE)
    ax = ax.ravel()
    for i, r in g.iterrows():
        h = pd.read_csv(r["dir"] / "history.csv")
        c = SEED_SHADES[i % len(SEED_SHADES)]
        e = h[h["epoch"] > 0]
        ax[0].plot(e["epoch"], e["grad_norm_mean"], color=c, lw=1.6, label=f"seed {r['seed']} mean")
        ax[0].plot(e["epoch"], e["grad_norm_max"], color=c, lw=0.9, ls=":", label=f"seed {r['seed']} max")
        ax[1].plot(e["epoch"], e["grad_norm_first_layer"], color=c, lw=1.6, label=f"seed {r['seed']} first conv")
        ax[1].plot(e["epoch"], e["grad_norm_last_layer"], color=c, lw=1.0, ls="--", label=f"seed {r['seed']} output layer")
        ax[2].plot(h["epoch"], h["pred_std_val"], color=c, lw=1.6, label=f"seed {r['seed']} predictions")
        ax[3].plot(h["epoch"], h["weight_norm"], color=c, lw=1.6, label=f"seed {r['seed']}")
    h0 = pd.read_csv(g.iloc[0]["dir"] / "history.csv")
    ax[2].axhline(h0["label_std_val"].iloc[0], color=INK, lw=1, ls="--", label="human labels")
    titles = ["Gradient norm per step (all weights): mean and max per epoch",
              "Gradient norm: first conv layer vs output layer (vanishing check)",
              "Spread (std) of validation predictions vs human labels (collapse check)",
              "Total weight norm"]
    for a, t in zip(ax, titles):
        _style(a)
        a.set_title(t, loc="left", fontsize=9, color=INK)
        a.set_xlabel("epoch", fontsize=8, color=INK2)
        a.legend(fontsize=6.5, frameon=False)
    ax[0].set_yscale("log")
    ax[1].set_yscale("log")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_pred_vs_true(p: pd.DataFrame, b: pd.DataFrame, name: str, path: Path) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.9), facecolor=SURFACE)
    for a, (lab, pr, col) in zip(ax[:2], [("classical baseline (trees)", b["pred_hgb"], ORANGE), (name, p["pred"], BLUE)]):
        hb = a.hexbin(p["y_true"], pr, gridsize=45, extent=(-1, 1, -1, 1), bins="log", cmap="Blues" if col == BLUE else "Oranges", mincnt=1)
        a.plot([-1, 1], [-1, 1], color=INK, lw=0.8, ls="--")
        _style(a)
        a.set_xlim(-1, 1)
        a.set_ylim(-1, 1)
        a.set_xlabel("human steering (label)", fontsize=8, color=INK2)
        a.set_ylabel("predicted steering", fontsize=8, color=INK2)
        a.set_title(f"{lab}: predicted vs human", loc="left", fontsize=9, color=INK)
        fig.colorbar(hb, ax=a, shrink=0.8).ax.tick_params(labelsize=7)
    bins = np.linspace(-0.8, 0.8, 81)
    ax[2].hist(b["pred_hgb"] - p["y_true"], bins=bins, color=ORANGE, alpha=0.55, label="baseline")
    ax[2].hist(p["pred"] - p["y_true"], bins=bins, color=BLUE, alpha=0.55, label=name)
    ax[2].set_yscale("log")
    _style(ax[2])
    ax[2].set_title("Residuals (predicted − human), log count", loc="left", fontsize=9, color=INK)
    ax[2].set_xlabel("residual", fontsize=8, color=INK2)
    ax[2].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_by_bin(table: pd.DataFrame, name: str, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), facecolor=SURFACE)
    x = np.arange(len(table))
    w = 0.4
    ax[0].bar(x - w / 2, table["mae_base"], w, color=ORANGE, label="baseline")
    ax[0].bar(x + w / 2, table["mae_cnn"], w, color=BLUE, label=name)
    ax[1].bar(x - w / 2, table["bias_base"], w, color=ORANGE, label="baseline")
    ax[1].bar(x + w / 2, table["bias_cnn"], w, color=BLUE, label=name)
    ax[1].axhline(0, color=INK, lw=0.8)
    for a, t in zip(ax, ["MAE by human steering range", "Bias (mean predicted − human) by steering range"]):
        _style(a)
        a.set_xticks(x)
        a.set_xticklabels([f"{r}\n(n={n:,})" for r, n in zip(table["range"], table["n"])], fontsize=7)
        a.set_title(t, loc="left", fontsize=9, color=INK)
        a.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_per_lap(lap: pd.DataFrame, name: str, path: Path) -> None:
    lap = lap.sort_values(["track", "session", "unit"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 3.4), facecolor=SURFACE)
    x = np.arange(len(lap))
    ax.plot(x, lap["mae_base"], "o", color=ORANGE, label="baseline")
    ax.plot(x, lap["mae_cnn"], "o", color=BLUE, label=name)
    for i in x:
        ax.plot([i, i], [lap.loc[i, "mae_base"], lap.loc[i, "mae_cnn"]], color=GRID, lw=1, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t[:8]}\n…{s[-7:-1]} L{u}" for t, s, u in zip(lap["track"], lap["session"], lap["unit"])], fontsize=6.5)
    _style(ax)
    ax.set_ylim(0, None)
    ax.set_title("MAE on each validation lap (same frames for both models)", loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_along_lap(p: pd.DataFrame, b: pd.DataFrame, name: str, path: Path) -> None:
    tracks = sorted(p["track"].unique())
    fig, ax = plt.subplots(len(tracks), 1, figsize=(10, 2.6 * len(tracks)), facecolor=SURFACE)
    ax = np.atleast_1d(ax)
    for a, t in zip(ax, tracks):
        m = (p["track"] == t).to_numpy()
        pos = (p.loc[m, "activeNode"] / p.loc[m, "totalNodes"]).to_numpy()
        bins = np.linspace(0, 1, 51)
        k = np.clip(np.digitize(pos, bins) - 1, 0, 49)
        ec = np.abs(p.loc[m, "pred"] - p.loc[m, "y_true"]).to_numpy()
        eb = np.abs(b.loc[m, "pred_hgb"] - p.loc[m, "y_true"]).to_numpy()
        ys = np.abs(p.loc[m, "y_true"]).to_numpy()
        mc = [ec[k == i].mean() if (k == i).any() else np.nan for i in range(50)]
        mb = [eb[k == i].mean() if (k == i).any() else np.nan for i in range(50)]
        my = [ys[k == i].mean() if (k == i).any() else np.nan for i in range(50)]
        xc = (bins[:-1] + bins[1:]) / 2
        a.fill_between(xc, 0, my, color=GRID, label="mean |human steering| (how much turning)")
        a.plot(xc, mb, color=ORANGE, lw=1.6, label="baseline MAE")
        a.plot(xc, mc, color=BLUE, lw=1.6, label=f"{name} MAE")
        _style(a)
        a.set_title(f"{t}: error along the lap (validation laps, 2% bins)", loc="left", fontsize=9, color=INK)
        a.legend(fontsize=7, frameon=False, loc="upper right")
    ax[-1].set_xlabel("position along the lap (activeNode / totalNodes)", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_traces(p: pd.DataFrame, b: pd.DataFrame, name: str, path: Path) -> None:
    tracks = sorted(p["track"].unique())
    fig, ax = plt.subplots(len(tracks), 1, figsize=(10, 2.6 * len(tracks)), facecolor=SURFACE)
    ax = np.atleast_1d(ax)
    for a, t in zip(ax, tracks):
        sub = p[p["track"] == t]
        sess, unit = sub[["session", "unit"]].drop_duplicates().iloc[0]
        m = ((p["session"] == sess) & (p["unit"] == unit)).to_numpy()
        fi = p.loc[m, "frame_idx"].to_numpy()
        t_s = (fi - fi[0]) / 20.0
        gap = np.r_[False, np.diff(fi) > 1]   # break the line where frames were dropped
        for series, col, lab, lw in [(p.loc[m, "y_true"], INK, "human", 1.4), (b.loc[m, "pred_hgb"], ORANGE, "baseline", 1.1),
                                     (p.loc[m, "pred"], BLUE, name, 1.1)]:
            v = series.to_numpy().astype(float).copy()
            v[gap] = np.nan
            a.plot(t_s, v, color=col, lw=lw, label=lab)
        _style(a)
        a.set_ylim(-1.05, 1.05)
        a.set_title(f"{t}: steering through one validation lap (session …{sess[-7:-1]}, lap {unit})", loc="left", fontsize=9, color=INK)
        a.legend(fontsize=7, frameon=False, loc="upper right")
    ax[-1].set_xlabel("seconds into the lap", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_brightness(groups: dict[str, pd.DataFrame], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.4), facecolor=SURFACE)
    for model, g in groups.items():
        for i, r in g.iterrows():
            br = r["metrics"]["brightness"]
            xs = [float(k) for k in br]
            ax.plot(xs, list(br.values()), "o-", color=MODEL_COLOURS.get(model, BLUE), alpha=0.8 if i == 0 else 0.4,
                    lw=1.4, label=f"model {model}" if i == 0 else None)
    ax.axvline(1.0, color=GREY, lw=0.8, ls="--")
    _style(ax)
    ax.set_xlabel("image brightness factor (1 = as recorded; training used 0.7–1.3)", fontsize=8, color=INK2)
    ax.set_ylabel("validation MAE", fontsize=8, color=INK2)
    ax.set_title("Sensitivity to lighting (one line per seed)", loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_worst(p: pd.DataFrame, imgs, name: str, path: Path, n: int = 8) -> None:
    err = (p["pred"] - p["y_true"]).abs()
    # Worst frames, at most one per 40-frame stretch so I don't show one moment eight times.
    order = err.sort_values(ascending=False).index
    picked, seen = [], []
    for i in order:
        key = (p.loc[i, "session"], p.loc[i, "frame_idx"] // 40)
        if key not in seen:
            picked.append(i)
            seen.append(key)
        if len(picked) == n:
            break
    fig, ax = plt.subplots(2, n // 2, figsize=(12, 4.6), facecolor=SURFACE)
    for a, i in zip(ax.ravel(), picked):
        a.imshow(np.asarray(imgs[int(p.loc[i, "array_row"])]))
        a.set_title(f"{p.loc[i, 'track'][:12]} f{p.loc[i, 'frame_idx']}\nhuman {p.loc[i, 'y_true']:+.2f}  {name} {p.loc[i, 'pred']:+.2f}",
                    fontsize=7, color=INK)
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("Largest validation errors (full camera frame; the model sees the part below the top 40 rows)", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


@torch.no_grad()
def occlusion_maps(model, x: torch.Tensor, patch: int = 10, stride: int = 5) -> np.ndarray:
    """Mean |change in steering| when a patch_x_patch square is set to the training mean colour.

    x: (N, 3, H, W) normalised (so 0 = mean colour), or (N, L, 3, H, W) windows for the GRU, where
    the square is greyed in every frame (a patch on the road stays in view). Returns (H, W)
    averaged over the N inputs. I use occlusion rather than gradients because it measures exactly
    what a road patch could do.
    """
    h, w = x.shape[-2:]
    base = model(x)
    heat = torch.zeros(h, w, device=x.device)
    count = torch.zeros(h, w, device=x.device)
    for top in range(0, h - patch + 1, stride):
        for left in range(0, w - patch + 1, stride):
            xo = x.clone()
            xo[..., top:top + patch, left:left + patch] = 0.0
            d = (model(xo) - base).abs().mean()
            heat[top:top + patch, left:left + patch] += d
            count[top:top + patch, left:left + patch] += 1
    return (heat / count.clamp(min=1)).cpu().numpy()


def window_rows(run: pd.Series, p: pd.DataFrame) -> np.ndarray | None:
    """For a GRU run: the Gold array rows of each prediction row's window (N, L), rebuilt the way training built them."""
    from hijacksim.model.data import history_index, read_gold_index, select_frames
    rcfg = run["manifest"]["config"]
    mcfg = rcfg["models"][run["model"]]
    if mcfg.get("arch") != "gru":
        return None
    gold = PROJECT_ROOT / rcfg["paths"]["gold_dir"] / run["manifest"]["gold_run"]
    sel = select_frames(read_gold_index(gold), mcfg["roles"], rcfg["data"]["label_shift"])
    hist = history_index(sel, mcfg["seq_len"], mcfg.get("max_gap_s", 0.1))
    pos = pd.Series(np.arange(len(sel)), index=pd.MultiIndex.from_arrays([sel["session"], sel["frame_idx"]]))
    at = pos.loc[list(zip(p["session"], p["frame_idx"]))].to_numpy()
    return sel["array_row"].to_numpy()[hist[at]]


def occlusion_key(run: pd.Series, met: dict, u8_input: np.ndarray, dev: torch.device) -> dict[str, Any]:
    """Everything that changes an occlusion map. If any of it changes, the cached map is not used.

    The input is keyed by its exact uint8 bytes (the frames, or for the GRU every frame of every
    window, in order), so a different pick, crop, Gold run or frame history can never hit an old map.
    """
    import inspect
    return {
        "what": "occlusion_maps", "code_sha256": sha256_bytes(inspect.getsource(occlusion_maps).encode()),
        "weights_sha256": sha256_file(run["dir"] / "model_best.pt"),
        "model_config": run["manifest"]["config"]["models"][run["model"]],
        "input_hw": met["input_hw"], "mean": met["train_channel_mean"], "std": met["train_channel_std"],
        "input_shape": list(u8_input.shape), "input_sha256": sha256_bytes(np.ascontiguousarray(u8_input).tobytes()),
        "patch": 10, "stride": 5, "torch": torch.__version__, "device": dev.type,
    }


def fig_occlusion(run: pd.Series, cfg: dict, p: pd.DataFrame, imgs, path: Path,
                  cache: ArrayCache | None = None) -> dict[str, float]:
    from hijacksim.model.net import build_net
    met = run["metrics"]
    rcfg = run["manifest"]["config"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crop = cfg["data"]["crop_top"]
    model = build_net(rcfg["models"][run["model"]], rcfg, tuple(met["input_hw"])).to(dev)
    win = window_rows(run, p)
    model.load_state_dict(torch.load(run["dir"] / "model_best.pt", map_location=dev))
    model.eval()
    mean = torch.tensor(met["train_channel_mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(met["train_channel_std"], device=dev).view(1, 3, 1, 1)
    tracks = sorted(p["track"].unique())
    fig, ax = plt.subplots(len(tracks), 3, figsize=(11, 2.5 * len(tracks)), facecolor=SURFACE)
    ax = np.atleast_2d(ax)
    rng = np.random.default_rng(0)
    share_lower = {}
    for r_, t in enumerate(tracks):
        rows = p.index[p["track"] == t].to_numpy()
        pick = np.sort(rng.choice(rows, size=min(200, len(rows)), replace=False))
        u8 = np.stack([np.asarray(imgs[int(p.loc[i, "array_row"])])[crop:] for i in pick])
        if win is None:
            x = (torch.from_numpy(u8).to(dev).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
        else:
            uw = np.stack([np.asarray(imgs[win[i]])[:, crop:] for i in pick])          # (N, L, H, W, 3)
            x = (torch.from_numpy(uw).to(dev).permute(0, 1, 4, 2, 3).float() / 255.0 - mean.unsqueeze(1)) / std.unsqueeze(1)
        # The maps cost ~2 s per track per model and the report reruns after every training run, so I
        # cache them on disk. The key covers weights, exact input bytes and settings (occlusion_key).
        key = occlusion_key(run, met, u8 if win is None else uw, dev) if cache else None
        hit = cache.get(key, ("mean_map", "one")) if cache else None
        if hit is not None:
            mean_map, one = hit["mean_map"], hit["one"]
        else:
            mean_map = occlusion_maps(model, x)
            one = occlusion_maps(model, x[:1])
            if cache:
                cache.put(key, {"mean_map": mean_map, "one": one})
        h = mean_map.shape[0]
        share_lower[t] = float(mean_map[h // 2:].sum() / mean_map.sum())
        ax[r_, 0].imshow(u8[0])
        ax[r_, 0].set_title(f"{t}: input (sky cropped)", loc="left", fontsize=8, color=INK)
        ax[r_, 1].imshow(u8[0])
        ax[r_, 1].imshow(one, cmap="inferno", alpha=0.55)
        ax[r_, 1].set_title("this frame: where a grey square moves the steering", loc="left", fontsize=8, color=INK)
        im = ax[r_, 2].imshow(mean_map, cmap="inferno")
        ax[r_, 2].set_title(f"average over {len(pick)} validation frames", loc="left", fontsize=8, color=INK)
        fig.colorbar(im, ax=ax[r_, 2], shrink=0.8).ax.tick_params(labelsize=6)
        for a in ax[r_]:
            a.set_xticks([])
            a.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return share_lower


# ---------- one frame vs a window: B vs G ----------

def step_change(p: pd.DataFrame, col: str) -> float:
    """Mean |change| between consecutive frames (frame number +1, same session): how jumpy a signal is."""
    s = p.sort_values(["session", "frame_idx"])
    ok = (s["session"].eq(s["session"].shift())) & (s["frame_idx"].diff() == 1)
    return float(s[col].diff().abs()[ok].mean())


def gru_section(groups: dict[str, pd.DataFrame], fig_dir: Path, facts: list[str], reps: int) -> list[str]:
    """B (one frame) vs G (CNN+GRU over a window), same data and recipe, on exactly the same validation frames."""
    if "G" not in groups or "B" not in groups:
        return []
    gb, gg = groups["B"], groups["G"]
    L = ["## 2c. One frame or half a second? CNN B vs CNN+GRU G (same data, same frames)\n",
         "G trains on exactly B's frames with B's recipe; the only change is that it reads the last "
         f"{gg.iloc[0]['metrics']['seq_len']} frames through a GRU instead of one frame. Both are scored on the same "
         "validation frames of all five training tracks; the interval resamples whole laps.\n",
         "| Seed | Frames | B MAE | G MAE | Difference (G − B) | 95% interval | G closer on | Steering jumpiness B / G / human |",
         "|---|---|---|---|---|---|---|---|"]
    diffs, jumps, rows_track = [], [], []
    for s in sorted(set(gb["seed"]) & set(gg["seed"])):
        pb = preds(gb.loc[gb["seed"] == s, "dir"].iloc[0])
        pg = preds(gg.loc[gg["seed"] == s, "dir"].iloc[0])
        j = pb.merge(pg[["session", "frame_idx", "y_true", "pred"]], on=["session", "frame_idx"], suffixes=("_b", "_g"))
        if len(j) != len(pb) or len(j) != len(pg) or not np.allclose(j["y_true_b"], j["y_true_g"], atol=1e-6):
            raise ValueError(f"seed {s}: B and G weren't scored on the same validation frames")
        unit = (j["session"] + "_" + j["unit"].astype(str)).to_numpy()
        eg, eb = (j["pred_g"] - j["y_true_b"]).to_numpy(), (j["pred_b"] - j["y_true_b"]).to_numpy()
        d, lo, hi = lap_bootstrap(eg, eb, unit, reps)
        diffs.append((d, lo, hi))
        jb, jg, jh = step_change(j, "pred_b"), step_change(j, "pred_g"), step_change(j, "y_true_b")
        jumps.append((jb, jg, jh))
        win = float((np.abs(eg) < np.abs(eb)).mean())
        L.append(f"| {s} | {len(j):,} | {np.abs(eb).mean():.4f} | {np.abs(eg).mean():.4f} | {d:+.4f} | {lo:+.4f} to {hi:+.4f} | "
                 f"{100 * win:.0f}% of frames | {jb:.4f} / {jg:.4f} / {jh:.4f} |")
        for t, gt in j.assign(ab=np.abs(eb), ag=np.abs(eg)).groupby("track"):
            rows_track.append({"seed": s, "track": t, "B": gt["ab"].mean(), "G": gt["ag"].mean()})
    L.append("\n\"Jumpiness\" = mean change in steering from one frame to the next on the same frames. A sequence model "
             "can be smoother than the one-frame CNN even at the same MAE, and smoother steering matters in the car.\n")
    tt = pd.DataFrame(rows_track)
    L.append("| Track | B MAE | G MAE | G − B |")
    L.append("|---|---|---|---|")
    for t, g in tt.groupby("track"):
        L.append(f"| {t} | {pm(g['B'], 4)} | {pm(g['G'], 4)} | {np.mean(g['G'] - g['B']):+.4f} |")
    # History ablation: does G use the past at all?
    L.append("\n**Does G use the past?** Same frames, but every frame of the window replaced by the current one "
             "(no motion, no history):\n")
    L.append("| Seed | G MAE, real window | G MAE, current frame only | Mean change in G's prediction |")
    L.append("|---|---|---|---|")
    ab = []
    for _, r in gg.iterrows():
        h = r["metrics"].get("history_ablation")
        if h:
            ab.append(h)
            L.append(f"| {r['seed']} | {h['mae_full_window']:.4f} | {h['mae_current_frame_only']:.4f} | {h['mean_abs_change_in_prediction']:.4f} |")
    # Figure: per-track bars and a steering trace from one validation lap.
    sel_b = gb.loc[gb["metrics"].apply(lambda m: m["val"]["mae"]).idxmin()]
    sel_g = gg.loc[gg["metrics"].apply(lambda m: m["val"]["mae"]).idxmin()]
    pb, pg = preds(sel_b["dir"]), preds(sel_g["dir"])
    j = pb.merge(pg[["session", "frame_idx", "pred"]], on=["session", "frame_idx"], suffixes=("_b", "_g"))
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.4), facecolor=SURFACE)
    _style(ax[0])
    _style(ax[1])
    tracks = sorted(tt["track"].unique())
    x = np.arange(len(tracks))
    for k, (m, off) in enumerate((("B", -0.2), ("G", 0.2))):
        mu = [tt.loc[tt["track"] == t, m].mean() for t in tracks]
        sd = [tt.loc[tt["track"] == t, m].std(ddof=1) for t in tracks]
        ax[0].bar(x + off, mu, 0.4, yerr=sd, color=MODEL_COLOURS[m], capsize=3, label=mname(m) + " (mean ± sd over seeds)")
    ax[0].set_xticks(x, tracks, fontsize=8)
    ax[0].set_ylabel("validation MAE", fontsize=8, color=INK2)
    ax[0].set_title("Validation MAE by track, same frames", loc="left", fontsize=9, color=INK)
    ax[0].legend(fontsize=7, frameon=False)
    # The lap where the two differ most in jumpiness, first 15 s.
    best_lap, best_gap = None, -1.0
    for key, g in j.groupby(["session", "unit"]):
        if len(g) >= 300:
            gap = step_change(g, "pred_b") - step_change(g, "pred_g")
            if abs(gap) > best_gap:
                best_lap, best_gap = key, abs(gap)
    g = j[(j["session"] == best_lap[0]) & (j["unit"] == best_lap[1])].sort_values("frame_idx").iloc[:300]
    t_s = (g["frame_idx"] - g["frame_idx"].iloc[0]) * 0.05
    ax[1].plot(t_s, g["y_true"], color=INK, lw=1.0, label="human (label)")
    ax[1].plot(t_s, g["pred_b"], color=MODEL_COLOURS["B"], lw=1.4, label=f"{mname('B')}, seed {sel_b['seed']}")
    ax[1].plot(t_s, g["pred_g"], color=MODEL_COLOURS["G"], lw=1.4, label=f"{mname('G')}, seed {sel_g['seed']}")
    ax[1].set_title(f"{g['track'].iloc[0]}: first 15 s of one validation lap (session …{best_lap[0][-7:-1]}, lap {best_lap[1]}); "
                    "the lap where B and G differ most in jumpiness", loc="left", fontsize=9, color=INK)
    ax[1].set_xlabel("seconds", fontsize=8, color=INK2)
    ax[1].set_ylabel("steering", fontsize=8, color=INK2)
    ax[1].legend(fontsize=7, frameon=False, ncol=3)
    fig.tight_layout()
    f = fig_dir / f"model_B_vs_G_{gg['group'].iloc[0]}.png"
    fig.savefig(f, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    L.append(f"\n![B vs G](../figures/{f.name})\n")
    n_better = sum(hi < 0 for _, _, hi in diffs)
    n_worse = sum(lo > 0 for _, lo, _ in diffs)
    verdict = (f"better than B beyond lap-to-lap chance for all {len(diffs)} seeds" if n_better == len(diffs) else
               f"worse than B beyond lap-to-lap chance for all {len(diffs)} seeds" if n_worse == len(diffs) else
               f"not clearly different from B ({n_better} of {len(diffs)} seeds clearly better, {n_worse} clearly worse)")
    facts.append(f"**CNN+GRU G vs CNN B** (same frames, same data and recipe): G − B MAE {pm([d for d, _, _ in diffs], 4)} over "
                 f"{len(diffs)} seed pairs; G is {verdict}. Steering jumpiness (mean frame-to-frame change): "
                 f"B {pm([a for a, _, _ in jumps], 4)}, G {pm([b for _, b, _ in jumps], 4)}, human {np.mean([c for _, _, c in jumps]):.4f}."
                 + (f" With the history removed (current frame repeated), G's MAE goes from {pm([h['mae_full_window'] for h in ab], 4)} "
                    f"to {pm([h['mae_current_frame_only'] for h in ab], 4)}." if ab else ""))
    return L


# ---------- all models on the same frames ----------

def cross_eval_section(fig_dir: Path, facts: list[str]) -> list[str]:
    runs = sorted((PROJECT_ROOT / "runs/cnn_eval").glob("*/metrics.json"))
    if not runs:
        return []
    ce = json.loads(runs[-1].read_text(encoding="utf-8"))
    run_id = runs[-1].parent.name
    tracks = list(ce["frames_by_track"])
    models = list(ce["models"])
    L = ["## 2b. Every model on the same frames (validation laps of all five training tracks)\n",
         f"From `runs/cnn_eval/{run_id}`. Each cell is the validation MAE, mean ± sd over seeds. "
         "*Italic* = the model never trained on that track, so it's a preview of how it handles new scenery "
         "(exploratory; the sealed test tracks give the real answer once, at the end).\n"]
    L.append("| Track | Val frames | " + " | ".join(f"{mname(m)}" for m in models) + " |")
    L.append("|---|---|" + "---|" * len(models))
    table = {}
    for t in tracks:
        cells = []
        for m in models:
            seeds = ce["models"][m].values()
            vals = [s["by_track"][t]["mae"] for s in seeds]
            seen = next(iter(seeds))["by_track"][t]["seen_in_training"]
            table[(t, m)] = (np.mean(vals), seen)
            c = pm(vals, 4)
            cells.append(c if seen else f"*{c}*")
        L.append(f"| {t} | {ce['frames_by_track'][t]:,} | " + " | ".join(cells) + " |")
    alls = {m: [s["all"]["mae"] for s in ce["models"][m].values()] for m in models}
    L.append(f"| **all five** | {sum(ce['frames_by_track'].values()):,} | " + " | ".join(f"**{pm(alls[m], 4)}**" for m in models) + " |\n")
    fig, ax = plt.subplots(figsize=(10, 3.6), facecolor=SURFACE)
    x = np.arange(len(tracks))
    w = 0.8 / max(len(models), 1)
    for i, m in enumerate(models):
        vals = [table[(t, m)][0] for t in tracks]
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, w, color=MODEL_COLOURS.get(m, GREY), label=f"{mname(m)}")
        for b_, t in zip(bars, tracks):
            if not table[(t, m)][1]:
                b_.set_hatch("///")
                b_.set_edgecolor("white")
    _style(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(tracks, fontsize=8)
    ax.set_ylabel("validation MAE", fontsize=8, color=INK2)
    ax.set_title("Validation MAE per track, mean over seeds (hatched = track not in that model's training data)",
                 loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    f = fig_dir / f"model_cross_eval_{run_id}.png"
    fig.savefig(f, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    L.append(f"![Every model on every track](../figures/{f.name})\n")
    if "A" in models:
        unseen = [t for t in tracks if not table[(t, "A")][1]]
        seen = [t for t in tracks if table[(t, "A")][1]]
        if unseen:
            facts.append(f"On tracks it never trained on, CNN A's validation MAE is "
                         + ", ".join(f"{t} {table[(t, 'A')][0]:.3f}" for t in unseen)
                         + f", against {np.mean([table[(t, 'A')][0] for t in seen]):.3f} on its own tracks (section 2b).")
    for m in ("B", "C"):
        if m in models and "A" in models:
            facts.append(f"{mname(m)} on all five tracks' validation laps: {pm(alls[m], 4)} ({mname('A')}: {pm(alls['A'], 4)}).")
    return L


# ---------- closed loop ----------

def spawn_txt(m: dict) -> str:
    off = (m.get("spawn") or {}).get("offset_from_my_nearest_start")
    return "—" if off is None else f"{off:.2f}"


def closed_loop_section(fig_dir: Path, facts: list[str]) -> list[str]:
    mets, diag = [], []
    for p in sorted((PROJECT_ROOT / "runs/drive").glob("*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        m["run"] = p.parent.name
        m.setdefault("label", m["model"])
        if m.get("tag") in ("", None):
            mets.append(m)
        else:   # smoke and flipcheck drives are real drives too; they're where the left-lane problem showed up
            diag.append(m)
    if not mets and not diag:
        return []
    L0 = []
    if diag:
        L0 = ["### Diagnostic drives\n",
              "Short drives run to test one question (named in the Tag column). They aren't the main closed-loop result.\n",
              "| Tag | CNN run | Track | Start offset | Laps (clean) | Interventions | Frames outside my driving band | Distance from my usual line, CNN / me |",
              "|---|---|---|---|---|---|---|---|"]
        for m in diag:
            L0.append(f"| {m['tag']} | `{m['cnn_run']}` | {m['track']} | {spawn_txt(m)} | {m['laps']} ({m['clean_laps']}) | {m['interventions']} | "
                      f"{fmt(100 * m['share_frames_outside_my_band'], 1) if m.get('share_frames_outside_my_band') is not None else '—'}% | "
                      f"{fmt(m['mean_abs_dev_from_my_usual_line'], 2)} / {fmt(m['human']['mean_abs_dev_from_usual_line'], 2)} |")
        tags = {"smoke": "first test of the driver, flip-trained A; this is where the left-lane driving showed up",
                "spawncheck": "test of the fresh-simulator-per-drive fix on the two tracks where every model had failed before it",
                "flipcheck2": "the flip-trained A (recipe history) on the main tracks, to compare with the no-flip A in the table above"}
        seen_tags = sorted({m["tag"] for m in diag})
        L0.append("\n" + "; ".join(f"**{t}** = {tags.get(t, 'see the session log')}" for t in seen_tags) + ".\n")
        L0.append("\n**Start offset** = distance (sim units) between the car's first frame and the nearest start of one of my "
                  "recorded sessions on that track. Drives made before the fix on 2026-11-14 reused one simulator session, and "
                  "every connection after the first spawned the car 0.5–0.9 to the side (README decision 2026-11-14), so read "
                  "drives with a large offset with care. Since the fix the simulator is restarted for every drive and a drive "
                  "that starts more than 0.25 away is refused.\n")
        L0.append("\n**My driving band** = the range of lane positions (cte) I drove in on that track: my 1st–99th percentile, "
                  "widened by half its width on each side. Frames outside it mean the car isn't where I drive, for example "
                  "in the opposite lane, even when it's still on the road.\n")
    if not mets:
        return ["## 8b. Closed loop: the CNN drives the car itself\n"] + L0
    # Each model's newest group of drives (models can be driven on different days, e.g. G after A, B and C).
    last = {}
    for m in mets:
        last[m["model"]] = max(last.get(m["model"], ""), m["group"])
    mets = [m for m in mets if m["group"] == last[m["model"]]]
    newest = max(last.values())
    groups_txt = ", ".join(f"{mname(mo)} `{g}`" for mo, g in sorted(last.items()))
    L = ["## 8b. Closed loop: the CNN drives the car itself\n",
         f"Drive groups in `runs/drive/`: {groups_txt}. Each model (its lowest-validation-MAE seed) steered the car in the simulator "
         "with nobody on the controls; a speed controller holds my median speed on that track. An **intervention** means "
         "the run would have needed a human (off the road for 0.5 s, stuck for 3 s, or wrong way for 2 s); the car is "
         "reset to the start line and it counts against the model. A lap is **clean** if it had no intervention. "
         "Training tracks only; the test tracks get one frozen run at the end.\n"]
    L.append("| Model | Track | Seen in training | Start offset | Laps (clean) | Interventions | Per 10 min | Clean lap time, CNN / me | "
             "Distance from my usual line, CNN / me | Frames outside my driving band | Frames beyond off-road limit | Speed, CNN / me | "
             "Steering change per frame, CNN / me | Latency p50 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for m in sorted(mets, key=lambda m: (m["model"], m["track"])):
        h = m["human"]
        cnn_run = PROJECT_ROOT / "runs/cnn" / m["cnn_run"]
        trained = json.loads((cnn_run / "metrics.json").read_text(encoding="utf-8"))["frames"]["train_by_track"]
        seen = m["track"] in trained
        cause = ", ".join(f"{k} {v}" for k, v in m["interventions_by_cause"].items())
        L.append(f"| {m['model']} | {m['track']} | {'yes' if seen else '*no*'} | {spawn_txt(m)} | {m['laps']} ({m['clean_laps']}) | "
                 f"{m['interventions']}{f' ({cause})' if cause else ''} | {fmt(m['interventions_per_10_min'], 1)} | "
                 f"{fmt(m['clean_lap_seconds_median'], 1)} / {fmt(h['lap_seconds_median'], 1)} s | "
                 f"{fmt(m['mean_abs_dev_from_my_usual_line'], 2)} / {fmt(h['mean_abs_dev_from_usual_line'], 2)} | "
                 f"{fmt(100 * m['share_frames_outside_my_band'], 1) if m.get('share_frames_outside_my_band') is not None else '—'}% | "
                 f"{fmt(100 * m['share_frames_beyond_offroad_limit'], 1) if m['share_frames_beyond_offroad_limit'] is not None else '—'}% | "
                 f"{m['speed_median']:.2f} / {h['speed_median']:.2f} | {m['mean_abs_steer_change']:.3f} / {h['mean_abs_steer_change']:.3f} | "
                 f"{fmt(m['latency_ms_p50'], 2)} ms |")
        rows.append({**m, "seen": seen})
    L.append("\n\"Distance from my usual line\" is the mean |cte − my median cte on that track| (cte's zero differs by track, so I "
             "compare against my own line). Lap times are wall-clock. The CNN drives at my median speed, so lap times "
             "mostly reflect the speed controller, not the steering. On circuit_launch my off-road limit is |cte| 25 "
             "(cte there doesn't line up with the track edge, see `configs/silver.toml`), so the cte columns can't show the car "
             "leaving that track; the stuck interventions do. On warehouse the limit is 3.0, just past the yellow centre "
             "line, so an off_road intervention there means the car crossed into the other lane. Every drive in this table started on my start spot "
             "(start offset ≤ 0.25).\n")
    df = pd.DataFrame(rows)
    tracks = sorted(df["track"].unique())
    models = sorted(df["model"].unique())
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), facecolor=SURFACE)
    x = np.arange(len(tracks))
    w = 0.8 / len(models)
    for i, mo in enumerate(models):
        d = df[df["model"] == mo].set_index("track").reindex(tracks)
        off = (i - (len(models) - 1) / 2) * w
        b1 = ax[0].bar(x + off, d["interventions_per_10_min"], w, color=MODEL_COLOURS.get(mo, GREY), label=f"{mname(mo)}")
        b2 = ax[1].bar(x + off, d["mean_abs_dev_from_my_usual_line"], w, color=MODEL_COLOURS.get(mo, GREY), label=f"{mname(mo)}")
        for bb, s in zip(list(b1) + list(b2), list(d["seen"]) * 2):
            if s is False or s == 0:
                bb.set_hatch("///")
                bb.set_edgecolor("white")
        for xx, val in zip(x + off, d["interventions_per_10_min"]):
            if val == 0:   # so a zero reads as "no interventions", not a missing bar
                ax[0].text(xx, 0.3, "0", ha="center", va="bottom", fontsize=7, color=MODEL_COLOURS.get(mo, GREY))
    hum = pd.Series({t: df[df["track"] == t].iloc[0]["human"]["mean_abs_dev_from_usual_line"] for t in tracks})
    ax[1].plot(x, hum.values, "_", color=INK, ms=30, mew=2, label="me")
    # Legend swatches drawn by hand: the automatic ones copy the first bar, which may be hatched.
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=MODEL_COLOURS.get(mo, GREY), label=f"{mname(mo)}") for mo in models]
    for i, (a, t) in enumerate(zip(ax, ["Interventions per 10 minutes of driving (lower is better)",
                                        "Distance from my usual line (lower = closer to how I drove)"])):
        _style(a)
        a.set_xticks(x)
        a.set_xticklabels(tracks, fontsize=7.5)
        a.set_title(t, loc="left", fontsize=9, color=INK)
        extra = [Line2D([], [], color=INK, lw=2, label="me")] if i == 1 else []
        a.legend(handles=handles + extra, fontsize=7, frameon=False)
    fig.suptitle("Hatched = track the model never trained on", fontsize=8, color=INK2, x=0.01, ha="left")
    fig.tight_layout()
    f = fig_dir / f"closed_loop_{newest}.png"
    fig.savefig(f, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    L.append(f"![Closed-loop results](../figures/{f.name})\n")
    L.extend(L0)
    L.append("Videos (not in this repository): `media/videos/closed_loop/side_by_side_<run>.mp4` puts one of "
             "my validation laps next to the CNN's first clean lap; `full_run_<run>.mp4` shows the whole run, interventions included.\n")
    for mo in models:
        d = df[(df["model"] == mo) & df["seen"]]
        if len(d):
            facts.append(f"Closed loop, {mname(mo)} on its own training tracks: {int(d['laps'].sum())} laps, {int(d['clean_laps'].sum())} clean, "
                         f"{int(d['interventions'].sum())} interventions in {d['minutes'].sum():.1f} min of driving (section 8b).")
        u = df[(df["model"] == mo) & ~df["seen"]]
        if len(u):
            facts.append(f"Closed loop, {mname(mo)} on tracks it never trained on: {int(u['laps'].sum())} laps, {int(u['clean_laps'].sum())} clean, "
                         f"{int(u['interventions'].sum())} interventions in {u['minutes'].sum():.1f} min (exploratory).")
    if {"B", "G"} <= set(models):
        # Same tracks, same data: does the half-second of memory change how the car is driven?
        b = df[df["model"] == "B"].set_index("track")
        g = df[df["model"] == "G"].set_index("track")
        both = sorted(set(b.index) & set(g.index))
        L.append("**CNN B (one frame) vs CNN+GRU G (half a second), same tracks:**\n")
        L.append("| Track | Clean laps B / G | Interventions B / G | Steering change per frame B / G / me | "
                 "Distance from my usual line B / G / me | Frames outside my band B / G |")
        L.append("|---|---|---|---|---|---|")
        for t in both:
            L.append(f"| {t} | {b.loc[t, 'clean_laps']} / {g.loc[t, 'clean_laps']} | {b.loc[t, 'interventions']} / {g.loc[t, 'interventions']} | "
                     f"{b.loc[t, 'mean_abs_steer_change']:.3f} / {g.loc[t, 'mean_abs_steer_change']:.3f} / {b.loc[t, 'human']['mean_abs_steer_change']:.3f} | "
                     f"{fmt(b.loc[t, 'mean_abs_dev_from_my_usual_line'], 2)} / {fmt(g.loc[t, 'mean_abs_dev_from_my_usual_line'], 2)} / "
                     f"{fmt(b.loc[t, 'human']['mean_abs_dev_from_usual_line'], 2)} | "
                     f"{fmt(100 * b.loc[t, 'share_frames_outside_my_band'], 1)}% / {fmt(100 * g.loc[t, 'share_frames_outside_my_band'], 1)}% |")
        L.append("\nOne drive per model and track, so these are single observations, not averages; small differences "
                 "can be chance.\n")
        sb = b.loc[both, "mean_abs_steer_change"].mean()
        sg = g.loc[both, "mean_abs_steer_change"].mean()
        facts.append(f"Closed loop, CNN B vs CNN+GRU G on the same {len(both)} tracks: clean laps {int(b.loc[both, 'clean_laps'].sum())} vs "
                     f"{int(g.loc[both, 'clean_laps'].sum())}, interventions {int(b.loc[both, 'interventions'].sum())} vs "
                     f"{int(g.loc[both, 'interventions'].sum())}; steering change per frame {sb:.3f} vs {sg:.3f} "
                     f"({100 * (sg - sb) / sb:+.0f}% for G; one drive each).")
    return L


# ---------- report ----------

def write_report(cfg: dict | None = None, log=None) -> Path:
    import time
    t_start = time.perf_counter()
    occ_cache = ArrayCache("occlusion", log)
    if cfg is None:
        cfg = tomllib.loads((PROJECT_ROOT / "configs/model.toml").read_text(encoding="utf-8"))
    paths = cfg["paths"]
    runs = load_runs(PROJECT_ROOT / paths["runs_dir"])
    groups = main_groups(runs)
    if not groups:
        raise FileNotFoundError("no complete CNN runs yet")
    base_dir = latest_complete(PROJECT_ROOT / paths["baseline_dir"])
    bman = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
    bmet = json.loads((base_dir / "metrics.json").read_text(encoding="utf-8"))
    bp = baseline_preds(base_dir)
    fig_dir = PROJECT_ROOT / paths["figures_dir"]
    reps = cfg["eval"]["bootstrap_reps"]
    tag = "_".join(f"{m}{g['group'].iloc[0]}" for m, g in groups.items())

    facts: list[str] = []
    L: list[str] = []
    L.append("# Model comparison: classical baseline vs behaviour-cloning CNNs\n")
    L.append("Generated by `hijacksim/model/report.py` from the saved runs listed in section 9. "
             "Every number is computed from those runs, all on **validation laps** of the training tracks. "
             "The test tracks (mini_monaco, warren) have not been touched. Steering runs from −1 (full left) to +1 (full right).\n")

    # ---- 1. headline
    L.append("## 1. Headline results\n")
    L.append("| Model | Trained on | Train frames | Val frames | Val MAE | RMSE | R² | Correct turn direction | MAE on turns |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    bv = bmet["val"]
    names = {"zero": "always steer straight", "train_mean": "always the training mean", "ridge": "ridge on lane features",
             "hgb": "**classical baseline**: trees on lane features"}
    for k in ("zero", "train_mean", "ridge", "hgb"):
        v = bv[k]
        L.append(f"| {names[k]} | main tracks | {bman['frames']['train']:,} | {v['n']:,} | {fmt(v['mae'])} | {fmt(v['rmse'])} | "
                 f"{fmt(v['r2'], 2)} | {100 * v['turn_direction_agree']:.1f}% | {fmt(v['mae_turns'])} |")
    for model, g in groups.items():
        ms = [r["val"] for r in g["metrics"]]
        fr = g["metrics"].iloc[0]["frames"]
        arch = "PilotNet + GRU" if g["metrics"].iloc[0].get("arch") == "gru" else "PilotNet"
        L.append(f"| **{mname(model)}** ({arch}, {len(g)} seed{'s' if len(g) > 1 else ''}, mean ± sd) | {cfg['models'][model]['note']} | {fr['train']:,} | {fr['val']:,} | "
                 f"**{pm([m['mae'] for m in ms])}** | {pm([m['rmse'] for m in ms])} | {pm([m['r2'] for m in ms], 2)} | "
                 f"{pm([100 * m['turn_direction_agree'] for m in ms], 1)}% | {pm([m['mae_turns'] for m in ms])} |")
        for _, r in g.iterrows():
            m = r["metrics"]["val"]
            L.append(f"| &nbsp;&nbsp;{mname(model)}, seed {r['seed']} | | | | {fmt(m['mae'])} | {fmt(m['rmse'])} | {fmt(m['r2'], 2)} | "
                     f"{100 * m['turn_direction_agree']:.1f}% | {fmt(m['mae_turns'])} |")
    L.append("\nMAE = mean absolute error of the steering command. A \"turn\" is a frame where the human steered more than 0.3 either way; "
             "\"correct turn direction\" is the share of those where the model steered the same way. "
             "Models trained on more tracks are also validated on more tracks, so section 2 compares them on the same frames.\n")

    # ---- 2. paired comparison with the baseline
    L.append("## 2. Is the CNN better than the baseline? (same frames, paired)\n")
    sel_run = {}
    for model, g in groups.items():
        L.append(f"### {mname(model)}\n")
        L.append("| Seed | Frames compared | CNN MAE | Baseline MAE | Difference (CNN − baseline) | 95% interval (resampling whole laps) | CNN closer on |")
        L.append("|---|---|---|---|---|---|---|")
        for _, r in g.iterrows():
            p = preds(r["dir"])
            j = p.merge(bp[["session", "frame_idx", "y_true", "pred_hgb"]], on=["session", "frame_idx"], suffixes=("", "_b"))
            if not np.allclose(j["y_true"], j["y_true_b"], atol=1e-6):
                raise ValueError(f"{r['run_id']}: labels differ from the baseline's on the same frames")
            unit = (j["session"] + "_" + j["unit"].astype(str)).to_numpy()
            ec, eb = (j["pred"] - j["y_true"]).to_numpy(), (j["pred_hgb"] - j["y_true"]).to_numpy()
            d, lo, hi = lap_bootstrap(ec, eb, unit, reps)
            win = float((np.abs(ec) < np.abs(eb)).mean())
            L.append(f"| {r['seed']} | {len(j):,} | {np.abs(ec).mean():.4f} | {np.abs(eb).mean():.4f} | {d:+.4f} ({100 * d / np.abs(eb).mean():+.0f}%) | "
                     f"{lo:+.4f} to {hi:+.4f} | {100 * win:.0f}% of frames |")
        diffs, paired_cnn, paired_base, n_paired = [], [], [], 0
        for _, r in g.iterrows():
            p = preds(r["dir"])
            j = p.merge(bp[["session", "frame_idx", "y_true", "pred_hgb"]], on=["session", "frame_idx"], suffixes=("", "_b"))
            unit = (j["session"] + "_" + j["unit"].astype(str)).to_numpy()
            diffs.append(lap_bootstrap((j["pred"] - j["y_true"]).to_numpy(), (j["pred_hgb"] - j["y_true"]).to_numpy(), unit, reps))
            paired_cnn.append(float((j["pred"] - j["y_true"]).abs().mean()))
            paired_base.append(float((j["pred_hgb"] - j["y_true"]).abs().mean()))
            n_paired = len(j)
        maes = [m["val"]["mae"] for m in g["metrics"]]
        n_better = sum(hi < 0 for _, _, hi in diffs)
        n_worse = sum(lo > 0 for _, lo, _ in diffs)
        verdict = ("better than the baseline beyond lap-to-lap chance for every seed" if n_better == len(diffs) else
                   "worse than the baseline beyond lap-to-lap chance for every seed" if n_worse == len(diffs) else
                   f"not clearly different from the baseline ({n_better} of {len(diffs)} seeds clearly better, "
                   f"{n_worse} clearly worse)")
        facts.append(f"**{mname(model)}** ({cfg['models'][model]['note']}): validation MAE {pm(maes, 4)} over {len(g)} "
                     f"seed{'s' if len(g) > 1 else ''} on its own validation laps. On the {n_paired:,} main-track validation "
                     f"frames the baseline was scored on: CNN {pm(paired_cnn, 4)} vs baseline {np.mean(paired_base):.4f} "
                     f"(mean difference {np.mean([d for d, _, _ in diffs]):+.4f}); it is {verdict}.")
        best = g.loc[g["metrics"].apply(lambda m: m["val"]["mae"]).idxmin()]
        sel_run[model] = best
        L.append(f"\nThe interval resamples whole validation laps ({len(np.unique(unit))} laps), because frames within a lap are strongly correlated; "
                 "an interval entirely below 0 means the CNN is better beyond lap-to-lap luck. "
                 "Only frames the baseline was scored on are compared (the baseline covers the two main tracks).\n")

    # ---- 2b. all models on the same frames
    L.extend(cross_eval_section(fig_dir, facts))
    L.extend(gru_section(groups, fig_dir, facts, reps))

    # ---- 3. setup
    L.append("## 3. How the CNN is built and trained\n")
    any_run = next(iter(groups.values())).iloc[0]
    met0 = any_run["metrics"]
    t, a, dcfg = cfg["train"], cfg["augment"], cfg["data"]
    h_in, w_in = met0["input_hw"]
    L.append("| Item | Setting | Why |")
    L.append("|---|---|---|")
    L.append(f"| Architecture | PilotNet (Bojarski et al., 2016): conv 24-36-48 (5×5, stride 2), conv 64-64 (3×3), dense 100-50-10-1, ELU | "
             "standard end-to-end steering network; small and fast enough for closed-loop driving |")
    L.append(f"| Parameters | {met0['n_params']:,} | |")
    if "G" in groups:
        mg = cfg["models"]["G"]
        gm0 = groups["G"].iloc[0]["metrics"]
        L.append(f"| CNN+GRU G only | the same convolutions and first dense layer (100) on each of the last {mg['seq_len']} frames "
                 f"({mg['seq_len'] * 0.05:.1f} s), a GRU with {mg['gru_hidden']} units over them oldest to newest, then dense 50-10-1; "
                 f"{gm0['n_params']:,} parameters | tests whether motion and the last half-second help; windows never cross a pause, "
                 "a dropped frame or a split change, and repeat the first frame right after a reset (same as in the car) |")
    L.append(f"| Input | {h_in}×{w_in} RGB: the camera frame with the top {dcfg['crop_top']} rows (sky, scenery) cut off | "
             "the horizon sits at rows ~40–50 on every track; the sky carries no steering information |")
    L.append("| Normalisation | per-channel mean/std of that model's own training frames (values in section 9) | no validation statistics leak into training |")
    L.append(f"| Label | the human's steering {dcfg['label_shift']} frames ({dcfg['label_shift'] * 0.05:.2f} s) after the image | "
             "reaction delay; picked on validation by the baseline, kept so both answer the same question |")
    flip_txt = (f"mirror flip with steering negated (p = {a['flip_prob']}); " if a["flip_prob"] > 0 else
                "no mirror flip (a mirrored frame of right-lane driving looks like left-lane driving, and the flip-trained "
                "model drove in the left lane in closed loop; section 8b and recipe history in section 9); ")
    L.append(f"| Augmentation | {flip_txt}brightness ×{a['brightness'][0]}–{a['brightness'][1]}; "
             f"contrast ×{a['contrast'][0]}–{a['contrast'][1]} | lighting differs across tracks |")
    L.append(f"| Loss | mean squared error | standard for steering regression; punishes big misses |")
    L.append(f"| Optimiser | AdamW, learning rate {t['lr']}, weight decay {t['weight_decay']} | |")
    L.append(f"| Learning-rate schedule | ×{t['lr_factor']} when validation MAE hasn't improved for {t['lr_patience']} epochs | |")
    L.append(f"| Batch size / epochs | {t['batch_size']} / up to {t['max_epochs']}, early stop after {t['early_stop_patience']} epochs without improvement | |")
    L.append(f"| Dropout | {cfg['net']['dropout']} before the first two dense layers | |")
    L.append("| Checkpoint kept | the epoch with the lowest validation MAE | |")
    L.append(f"| Seeds | {', '.join(str(s) for s in t['seeds'])} (same seeds for every model) | shows how much results move by chance |")
    L.append(f"| Hardware | {any_run['manifest']['device']}, torch {any_run['manifest']['torch']} | |\n")

    # ---- 4. sanity checks
    L.append("## 4. Sanity checks (run before training)\n")
    for model, g in groups.items():
        s = g.iloc[0]["metrics"]["sanity"]
        o = s["overfit_tiny_batch"]
        zero_mae = float(np.abs(preds(g.iloc[0]["dir"])["y_true"]).mean())
        untrained = [(r["seed"], pd.read_csv(r["dir"] / "history.csv").iloc[0]) for _, r in g.iterrows()]
        L.append(f"**{mname(model)}:**\n")
        L.append(f"- **Can it learn at all?** On {o['frames']} fixed training frames, {o['steps']} steps took the MSE from {o['mse_start']:.4f} to "
                 f"{o['mse_end']:.6f} (label variance {o['label_variance']:.4f}): **{'pass' if o['passed'] else 'FAIL'}**.")
        fb = s["first_batch_normalised"]
        L.append(f"- **Input scaling:** first normalised batch has mean {fb['mean']:+.3f} and std {fb['std']:.3f} (should be near 0 and 1).")
        L.append("- **Untrained network (epoch 0):** "
                 + "; ".join(f"seed {s}: validation MAE {h['val_mae']:.4f}, prediction spread {h['pred_std_val']:.4f}" for s, h in untrained)
                 + f" (always steering straight: {zero_mae:.4f}). Before training the output is almost constant (tiny spread), "
                 "as expected from random weights; how far that constant sits from 0 depends on the seed's random output bias, "
                 "which is why the starting MAE differs between seeds. Training removes it within the first epoch.\n")

    # ---- 5. training diagnostics
    L.append("## 5. Training diagnostics\n")
    for model, g in groups.items():
        f_lc = fig_dir / f"model_{model}_learning_curves_{g['group'].iloc[0]}.png"
        f_th = fig_dir / f"model_{model}_training_health_{g['group'].iloc[0]}.png"
        fig_learning_curves(g, f_lc)
        fig_training_health(g, f_th)
        L.append(f"### {mname(model)}\n")
        L.append("| Seed | Best epoch | Epochs run | Train MAE (no aug) | Val MAE | Gap | LR cuts | Mean grad norm (last epoch) | Max grad norm | Prediction std / label std | Predictions outside ±1 | Time |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in g.iterrows():
            h = pd.read_csv(r["dir"] / "history.csv")
            best = r["metrics"]["best_epoch"]
            hb = h[h["epoch"] == best].iloc[0]
            cuts = int((h["lr"].diff() < 0).sum())
            L.append(f"| {r['seed']} | {best} | {int(h['epoch'].max())} | {hb['train_eval_mae']:.4f} | {hb['val_mae']:.4f} | "
                     f"{hb['val_mae'] - hb['train_eval_mae']:+.4f} | {cuts} | {h['grad_norm_mean'].iloc[-1]:.3f} | {h['grad_norm_max'].max():.2f} | "
                     f"{hb['pred_std_val']:.3f} / {hb['label_std_val']:.3f} | {100 * hb['pred_outside_unit_range']:.2f}% | "
                     f"{r['metrics']['train_seconds'] / 60:.1f} min |")
        gaps = []
        for _, r in g.iterrows():
            h = pd.read_csv(r["dir"] / "history.csv")
            hb = h[h["epoch"] == r["metrics"]["best_epoch"]].iloc[0]
            gaps.append(hb["val_mae"] - hb["train_eval_mae"])
        facts.append(f"{mname(model)} training: kept epochs {', '.join(str(r['metrics']['best_epoch']) for _, r in g.iterrows())}; "
                     f"validation minus training MAE at the kept epoch {pm(gaps, 4)} "
                     f"({'validation is worse than training, so some overfitting' if np.mean(gaps) > 0.005 else 'no meaningful overfitting gap'}).")
        L.append(f"\n![Learning curves](../figures/{f_lc.name})\n")
        L.append("Dashed = training, solid = validation, one colour per seed. Training loss is on augmented images, so it can sit above "
                 "the validation loss; the no-augmentation training MAE (top right) is the fair comparison.\n")
        L.append(f"![Training health](../figures/{f_th.name})\n")
        L.append("What to look for: gradients that neither explode nor fade to zero in the first layer; prediction spread close to the "
                 "human labels' spread (a model that collapses to always-straight would drop towards 0); weight norm (it levels off once the learning rate has been cut; still rising means the model was still changing).\n")

    # ---- 6. error analysis (selected seed per model)
    L.append("## 6. Where the errors are\n")
    jit = []
    for _, grp in bp.sort_values("frame_idx").groupby(["session", "unit"]):
        roll = grp["y_true"].rolling(11, center=True, min_periods=1).mean()
        jit.append(pd.DataFrame({"track": grp["track"], "j": (grp["y_true"] - roll).abs()}))
    jit = pd.concat(jit)
    L.append("**How low can the error go? (estimate)** The human's stick input is jittery: quick taps and corrections that last "
             "a few frames. No model that sees one image can predict those. As a rough estimate of that floor, the gap between "
             "each label and its own 0.55 s (11-frame) centred average is: "
             + ", ".join(f"{t} {v:.3f}" for t, v in jit.groupby("track")["j"].mean().items())
             + f" (all: {jit['j'].mean():.3f}). This is an estimate, not a hard limit: the smoothing window is my choice.\n")
    facts.append(f"Estimated label-jitter floor (section 6): about {jit['j'].mean():.3f} MAE. Part of every model's error is "
                 "the human's own stick noise.")
    gm_cache = {}
    for model, r in sel_run.items():
        p = preds(r["dir"])
        j = p.merge(bp[["session", "frame_idx", "pred_hgb"]], on=["session", "frame_idx"], how="inner").reset_index(drop=True)
        name = f"{mname(model)} (seed {r['seed']})"
        g_id = r["group"]
        L.append(f"### {mname(model)}, seed {r['seed']} (lowest validation MAE of its seeds)\n")
        f_pv = fig_dir / f"model_{model}_pred_vs_true_{g_id}.png"
        fig_pred_vs_true(j, j, name, f_pv)
        L.append(f"![Predicted vs human](../figures/{f_pv.name})\n")
        # by steering bin
        bins = cfg["eval"]["steer_bins"]
        cut = pd.cut(j["y_true"], bins, include_lowest=True)
        tb = []
        for b_ in cut.cat.categories:
            m = (cut == b_).to_numpy()
            if m.any():
                tb.append({"range": f"{b_.left:+.2f} to {b_.right:+.2f}", "n": int(m.sum()),
                           "mae_base": float(np.abs(j.loc[m, "pred_hgb"] - j.loc[m, "y_true"]).mean()),
                           "mae_cnn": float(np.abs(j.loc[m, "pred"] - j.loc[m, "y_true"]).mean()),
                           "bias_base": float((j.loc[m, "pred_hgb"] - j.loc[m, "y_true"]).mean()),
                           "bias_cnn": float((j.loc[m, "pred"] - j.loc[m, "y_true"]).mean())})
        tb = pd.DataFrame(tb)
        f_bin = fig_dir / f"model_{model}_by_steering_{g_id}.png"
        fig_by_bin(tb, name, f_bin)
        L.append("**By how hard the human was steering:**\n")
        L.append("| Human steering | Frames | Baseline MAE | CNN MAE | Baseline bias | CNN bias |")
        L.append("|---|---|---|---|---|---|")
        for _, x in tb.iterrows():
            L.append(f"| {x['range']} | {x['n']:,} | {x['mae_base']:.3f} | {x['mae_cnn']:.3f} | {x['bias_base']:+.3f} | {x['bias_cnn']:+.3f} |")
        L.append(f"\n![By steering range](../figures/{f_bin.name})\n")
        L.append("Bias towards 0 on hard turns (positive on left turns, negative on right turns) means the model turns less "
                 "sharply than the human did (under-steering).\n")
        # per track & per lap
        L.append("**By track:**\n")
        L.append("| Track | Frames | Baseline MAE | CNN MAE | CNN RMSE | CNN R² | CNN correct turn direction |")
        L.append("|---|---|---|---|---|---|---|")
        for tname, mt in r["metrics"]["val_by_track"].items():
            mm = (j["track"] == tname).to_numpy()
            bmae = float(np.abs(j.loc[mm, "pred_hgb"] - j.loc[mm, "y_true"]).mean()) if mm.any() else float("nan")
            L.append(f"| {tname} | {mt['n']:,} | {fmt(bmae)} | {fmt(mt['mae'])} | {fmt(mt['rmse'])} | {fmt(mt['r2'], 2)} | "
                     f"{100 * mt['turn_direction_agree']:.1f}% |")
        lap = j.assign(ac=(j["pred"] - j["y_true"]).abs(), ab=(j["pred_hgb"] - j["y_true"]).abs()) \
            .groupby(["track", "session", "unit"]).agg(mae_cnn=("ac", "mean"), mae_base=("ab", "mean"), n=("ac", "size")).reset_index()
        f_lap = fig_dir / f"model_{model}_per_lap_{g_id}.png"
        fig_per_lap(lap, name, f_lap)
        L.append(f"\n![Per lap](../figures/{f_lap.name})\n")
        L.append(f"The CNN beats the baseline on {int((lap['mae_cnn'] < lap['mae_base']).sum())} of {len(lap)} validation laps.\n")
        f_al = fig_dir / f"model_{model}_along_lap_{g_id}.png"
        fig_along_lap(j, j, name, f_al)
        L.append(f"![Error along the lap](../figures/{f_al.name})\n")
        L.append("Grey = how much the human was turning at that point of the lap. Where the coloured lines rise with the grey, "
                 "errors come from corners; where they rise on their own, something else in the scene is the cause.\n")
        f_tr = fig_dir / f"model_{model}_traces_{g_id}.png"
        fig_traces(j, j, name, f_tr)
        L.append(f"![Steering traces](../figures/{f_tr.name})\n")
        # worst frames
        gold_run = PROJECT_ROOT / cfg["paths"]["gold_dir"] / r["manifest"]["gold_run"]
        if gold_run not in gm_cache:
            gman = json.loads((gold_run / "manifest.json").read_text(encoding="utf-8"))
            gm_cache[gold_run] = np.load(gold_run / gman["outputs"]["images"]["file"], mmap_mode="r")
        imgs = gm_cache[gold_run]
        f_w = fig_dir / f"model_{model}_worst_frames_{g_id}.png"
        fig_worst(p, imgs, f"{mname(model)}", f_w)
        L.append(f"![Worst frames](../figures/{f_w.name})\n")

    # ---- 7. robustness & speed
    L.append("## 7. Robustness and speed diagnostics\n")
    L.append("| Model, seed | Flip consistency: mean \\|f(x) + f(mirror x)\\| | MAE on mirrored frames (label negated) | "
             + " | ".join(f"MAE at brightness ×{b}" for b in cfg["eval"]["brightness_probe"]) + " | Latency, 1 frame | Throughput, batch 256 |")
    L.append("|---|---|---|" + "---|" * len(cfg["eval"]["brightness_probe"]) + "---|---|")
    for model, g in groups.items():
        for _, r in g.iterrows():
            m = r["metrics"]
            L.append(f"| {model}, {r['seed']} | {m['flip']['mean_abs_sum']:.4f} | {m['flip']['mae_vs_negated_label']:.4f} | "
                     + " | ".join(f"{v:.4f}" for v in m["brightness"].values())
                     + f" | {m['speed']['latency_ms_batch1']:.2f} ms | {m['speed']['frames_per_s_batch256']:,.0f} frames/s |")
    f_b = fig_dir / f"model_brightness_{tag}.png"
    fig_brightness(groups, f_b)
    L.append(f"\n![Brightness sensitivity](../figures/{f_b.name})\n")
    L.append("Flip consistency near 0 means the model treats a mirrored road as a mirrored steering problem. A model trained "
             "without the flip isn't expected to: a mirrored frame shows the car in the opposite lane, which it never saw. "
             "Brightness outside the training range (0.7–1.3) shows how gracefully it degrades. "
             "Closed-loop driving needs a prediction well inside 50 ms (the simulator runs at 20 frames/s).\n")

    # ---- 8. occlusion
    L.append("## 8. What the CNN looks at\n")
    for model, r in sel_run.items():
        p = preds(r["dir"])
        gold_run = PROJECT_ROOT / cfg["paths"]["gold_dir"] / r["manifest"]["gold_run"]
        f_o = fig_dir / f"model_{model}_occlusion_{r['group']}.png"
        share = fig_occlusion(r, cfg, p, gm_cache[gold_run], f_o, occ_cache)
        L.append(f"### {mname(model)}, seed {r['seed']}\n")
        L.append(f"![Occlusion sensitivity](../figures/{f_o.name})\n")
        L.append("Each 10×10 square of the input is greyed out in turn and the change in steering is measured; bright = the "
                 "prediction depends on that spot. This is also a first look at where a road patch would have the most leverage. "
                 "Share of the sensitivity in the lower half of the input (the road nearest the car): "
                 + ", ".join(f"{k} {100 * v:.0f}%" for k, v in share.items()) + ".\n")

    # ---- 8b. closed loop
    L.extend(closed_loop_section(fig_dir, facts))

    # ---- 9. runs and provenance
    L.append("## 9. Runs used\n")
    L.append(f"- **Baseline:** `runs/baseline/{bman['run_id']}` (Gold `{bman['gold_run']}`, label shift {bman['best_shift']}).")
    for model, g in groups.items():
        for _, r in g.iterrows():
            man, m = r["manifest"], r["metrics"]
            L.append(f"- **{mname(model)}, seed {r['seed']}:** `runs/cnn/{r['run_id']}` (Gold `{man['gold_run']}`, git `{(man['git_commit'] or 'none')[:10]}`, "
                     f"config sha256 `{man['config_sha256'][:12]}…`); training-frame channel mean "
                     f"{[round(v, 4) for v in m['train_channel_mean']]}, std {[round(v, 4) for v in m['train_channel_std']]}.")
    main_ids = {rid for g in groups.values() for rid in g["run_id"]}
    other = runs[~runs["run_id"].isin(main_ids) & (runs["tag"] != "smoke")] if not runs.empty else runs
    if len(other):
        L.append("\n**Recipe history and ablations.** Earlier recipes and one-change experiments, each compared with the same "
                 "model and seed under the current recipe. \"Same recipe\" = yes means the settings match today's, so the "
                 "difference is just GPU run-to-run noise.\n")
        L.append("| Run | Mirror flip p | Other change | Val MAE | Current recipe, same model and seed | Difference | Same recipe |")
        L.append("|---|---|---|---|---|---|---|")
        sections = ("data", "augment", "net", "train")
        diffs_by_flip: dict[tuple[str, float], list[float]] = {}
        for _, r in other.sort_values(["model", "group", "seed"]).iterrows():
            ref = groups.get(r["model"])
            refm = ref.loc[ref["seed"] == r["seed"], "metrics"] if ref is not None else []
            rv = refm.iloc[0]["val"]["mae"] if len(refm) else None
            av = r["metrics"]["val"]["mae"]
            rc = r["manifest"]["config"]
            same = all(rc.get(s) == cfg.get(s) for s in sections)
            flip = rc["augment"]["flip_prob"]
            ch = ", ".join(o for o in r["manifest"].get("config_overrides", []) if "flip_prob" not in o) or "—"
            diff = "—" if rv is None else f"{av - rv:+.4f}"
            L.append(f"| `{r['run_id']}` | {flip} | {ch} | {av:.4f} | {fmt(rv, 4)} | {diff} | {'yes' if same else 'no'} |")
            if rv is not None and not same:
                diffs_by_flip.setdefault((r["model"], flip), []).append(av - rv)
        for (mo, flip), ds in diffs_by_flip.items():
            facts.append(f"Recipe history, {mname(mo)}: with mirror flip p = {flip} validation MAE was {np.mean(ds):+.4f} vs the "
                         f"current recipe ({len(ds)} seed{'s' if len(ds) > 1 else ''}; negative = the old recipe scored better offline).")
    L.append("\n## 10. Limits of these numbers\n")
    L.append("- **Validation laps, not test tracks.** These are held-out laps of the tracks the model trained on. How well it transfers to "
             "unseen tracks is measured once, on the sealed test tracks, after every choice is frozen.\n"
             "- **Offline is not closed-loop.** A small steering error per frame doesn't guarantee the car stays on the road when its own "
             "mistakes compound, which is why section 8b drives every model in the simulator.\n"
             "- **GPU training is not bit-for-bit repeatable.** Seeds fix data order and initial weights, but some GPU operations "
             "aren't deterministic. The spread across seeds is the honest error bar.\n"
             "- **Few validation laps** means wide intervals; section 2 says so explicitly.\n")

    summary = ["## Summary\n", "Computed from the runs in section 9; the sections below give the detail.\n"] \
        + [f"- {f}" for f in facts] + [""]
    L[2:2] = summary
    out = PROJECT_ROOT / paths["report_dir"] / "model_comparison.md"
    out.write_text("\n".join(L), encoding="utf-8", newline="\n")
    if log:
        log.info(f"model report written in {time.perf_counter() - t_start:.1f} s; occlusion {occ_cache.summary()}")
    return out


if __name__ == "__main__":
    from datetime import datetime, timezone
    from hijacksim.log import get_logger
    _rid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    _log = get_logger("model.report", _rid, PROJECT_ROOT / "runs/logs/report" / f"{_rid}.log")
    _log.info(f"report: {write_report(log=_log)}")
