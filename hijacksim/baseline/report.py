"""Write the baseline results report (markdown + two figures) from a saved baseline run."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hijacksim import PROJECT_ROOT  # noqa: E402
from hijacksim.baseline.features import N_BANDS, ROI_TOP, feature_names, masks  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
MODEL_LABEL = {"zero": "always steer straight (0)", "train_mean": "always the training mean",
               "ridge": "ridge regression on lane features", "hgb": "gradient-boosted trees on lane features"}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_features(imgs, idx: pd.DataFrame, X: np.ndarray, path: Path) -> None:
    names = feature_names()
    tracks = sorted(idx["track"].unique())
    fig, axes = plt.subplots(len(tracks), 2, figsize=(7, 2.7 * len(tracks)), facecolor=SURFACE)
    axes = np.atleast_2d(axes)
    for r, tr in enumerate(tracks):
        cand = idx.index[(idx["track"] == tr) & (idx["split"] == "train")]
        i = int(cand[len(cand) // 3])
        img = np.asarray(imgs[idx.loc[i, "array_row"]])
        yel, wht = masks(img)
        ov = img.copy()
        ov[yel] = (255, 0, 255)
        ov[wht] = (0, 255, 255)
        axes[r, 0].imshow(img)
        axes[r, 1].imshow(ov)
        band_h = (img.shape[0] - ROI_TOP) // N_BANDS
        for b in range(N_BANDS):
            cx = X[i, names.index(f"centre_b{b}_x")]
            if not np.isnan(cx):
                x = (cx + 1) / 2 * (img.shape[1] - 1)
                axes[r, 1].plot(x, ROI_TOP + b * band_h + band_h / 2, "o", ms=4, mfc="white", mec=INK, mew=0.8)
        axes[r, 1].axhline(ROI_TOP, color="white", lw=0.8, ls="--")
        axes[r, 0].set_title(f"{tr}: camera frame", loc="left", fontsize=8, color=INK)
        axes[r, 1].set_title("found: yellow (magenta), white (cyan), centre (dots)",
                             loc="left", fontsize=8, color=INK)
        for a in axes[r]:
            a.set_xticks([])
            a.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def fig_trace(pred: pd.DataFrame, path: Path) -> None:
    tracks = sorted(pred["track"].unique())
    fig, axes = plt.subplots(len(tracks), 1, figsize=(9, 2.4 * len(tracks)), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, tr in zip(axes, tracks):
        d = pred[pred["track"] == tr]
        sess = d["session"].value_counts().index[0]
        d = d[d["session"] == sess]
        unit = sorted(d["unit"].unique())[0]
        d = d[d["unit"] == unit].sort_values("frame_idx")
        t = ((d["frame_idx"] - d["frame_idx"].min()) / 20.0).to_numpy()
        yt, yp = d["y_true"].to_numpy(dtype=float), d["pred_hgb"].to_numpy(dtype=float)
        # Break the lines where frames were dropped by Silver, so a gap isn't drawn as data.
        gap = np.r_[False, np.diff(d["frame_idx"].to_numpy()) > 1]
        yt[gap], yp[gap] = np.nan, np.nan
        ax.plot(t, yt, color=BLUE, lw=1.6, label="driver")
        ax.plot(t, yp, color=ORANGE, lw=1.6, label="baseline")
        _style(ax)
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(f"{tr}: validation lap {unit} of session {sess}", loc="left", fontsize=9, color=INK)
        ax.set_ylabel("steering", fontsize=8, color=INK2)
        ax.legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
    axes[-1].set_xlabel("seconds into the lap", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def write_report(run_dir: Path, cfg: dict, imgs, idx: pd.DataFrame, X: np.ndarray) -> Path:
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(run_dir / "predictions_val.csv.gz", dtype={"session": str})
    run_id = man["run_id"]
    fig_dir = PROJECT_ROOT / cfg["paths"]["figures_dir"]
    f_feat = fig_dir / f"baseline_features_{run_id}.png"
    f_trace = fig_dir / f"baseline_trace_{run_id}.png"
    fig_features(imgs, idx, X, f_feat)
    fig_trace(pred, f_trace)

    k = met["best_shift"]
    v = met["val"]
    L = [f"# Classical baseline — run `{run_id}`\n",
         f"Saved in `runs/baseline/{run_id}/` (model, validation predictions, metrics, manifest). Trained on Gold run "
         f"`{man['gold_run']}`, config `{man['config_file']}` (sha256 `{man['config_sha256'][:12]}…`), git commit "
         f"`{man['git_commit'] or 'none yet'}`. Scored on validation laps only; the test tracks were not touched.\n",
         f"**Result:** validation MAE **{v['hgb']['mae']:.3f}** (steering range −1 to +1), against "
         f"{v['train_mean']['mae']:.3f} for always predicting the training mean and {v['zero']['mae']:.3f} for always "
         f"steering straight. On turns (|steering| > 0.3) it picks the right direction "
         f"{100 * v['hgb']['turn_direction_agree']:.1f}% of the time.\n",
         "## Method\n",
         "1. **Find the lines by colour.** In HSV, yellow = the centre line and bright low-saturation = the white "
         "edge line. Rows above the horizon are ignored. The thresholds were picked by eye on training frames only.\n"
         f"2. **Describe them with numbers.** For {N_BANDS} horizontal bands below the horizon: where each line is "
         "(x from −1 to +1), how much of it is visible, and the lane centre between them. Plus a straight-line fit "
         f"per line (lean and where it meets the bottom of the image). {len(feature_names())} features; a line that "
         "isn't seen is left missing, not zero.\n"
         "3. **Map numbers to steering** with gradient-boosted trees (scikit-learn `HistGradientBoostingRegressor`, "
         "which handles missing values). Ridge regression is the simpler comparison.\n"
         f"4. **Reaction delay:** the label is the driver's command k frames after the image. k was chosen on "
         f"validation MAE: **k = {k} ({k * 0.05:.2f} s)**.\n",
         f"![Lane features]({'../figures/' + f_feat.name})\n",
         "## Validation results\n",
         "| Model | MAE | RMSE | R² | MAE on turns | Correct turn direction |\n|---|---|---|---|---|---|"]
    for name in ("zero", "train_mean", "ridge", "hgb"):
        r = v[name]
        L.append(f"| {MODEL_LABEL[name]} | {r['mae']:.3f} | {r['rmse']:.3f} | {r['r2']:.3f} | "
                 f"{r['mae_turns']:.3f} | {100 * r['turn_direction_agree']:.1f}% |")
    L.append(f"\nValidation frames: {man['frames']['val']:,}; training frames: {man['frames']['train']:,}.\n")
    L.append("### Per track (gradient-boosted trees)\n")
    L.append("| Track | Frames | MAE | RMSE | R² |\n|---|---|---|---|---|")
    for tr, r in met["val_by_track"]["hgb"].items():
        L.append(f"| {tr} | {r['n']:,} | {r['mae']:.3f} | {r['rmse']:.3f} | {r['r2']:.3f} |")
    L.append("\n### Training vs validation (overfitting check)\n")
    L.append("| Model | Train MAE | Validation MAE |\n|---|---|---|")
    for name in ("ridge", "hgb"):
        L.append(f"| {MODEL_LABEL[name]} | {met['train'][name]['mae']:.3f} | {v[name]['mae']:.3f} |")
    L.append("\n### Reaction-delay search (gradient-boosted trees, validation MAE)\n")
    L.append("| Shift k (frames) | Seconds | Validation MAE |\n|---|---|---|")
    for kk, r in met["shift_search_val"].items():
        L.append(f"| {kk} | {int(kk) * 0.05:.2f} | {r['mae']:.4f}{' ← picked' if int(kk) == k else ''} |")
    L.append(f"\n![Driver vs baseline on a validation lap](../figures/{f_trace.name})\n")
    seen = {line: [float(np.mean(~np.isnan(X[:, feature_names().index(f"{line}_b{b}_x")]))) for b in range(N_BANDS)]
            for line in ("yellow", "white")}
    L.append("## Limits\n")
    L.append("- **The colour rules often miss lines.** Share of frames where each line is found, from the band "
             "nearest the horizon to the band nearest the car: yellow "
             + ", ".join(f"{100 * x:.0f}%" for x in seen["yellow"]) + "; white "
             + ", ".join(f"{100 * x:.0f}%" for x in seen["white"]) + ". White lines in shadow are too dark for "
             "the white rule, and it also picks up the far edge of the other lane. The trees cope with missing "
             "values, but this is the weak point a CNN should beat.\n")
    L.append("- These are **offline** scores: predicting the driver's command on recorded validation laps. Driving the "
             "car with the baseline in the simulator (closed loop) is a separate test, still to do.\n"
             "- The colour thresholds were tuned on the two training tracks. How they hold up on the held-out tracks "
             "is part of what the final test measures.\n")
    out = PROJECT_ROOT / cfg["paths"]["report_dir"] / f"baseline_{run_id}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    return out
