"""Write the attack report: camera calibration, offline patch scores, closed-loop hijacks, with figures.

Usage: .venv\\Scripts\\python.exe -m hijacksim.attack.report

Reads the saved runs only (runs/attack_calib, runs/attack, runs/attack_drive) and rewrites
docs/results/attack.md plus docs/figures/attack_*.png. Nothing is retyped. Training tracks only.
"""
from __future__ import annotations

import json
import math
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from hijacksim import PROJECT_ROOT  # noqa: E402
from hijacksim.attack.patch import Renderer, load_camera  # noqa: E402
from hijacksim.attack.render import ground_patch_in_car_frame  # noqa: E402
from hijacksim.baseline.report import GRID, INK, INK2, SURFACE, _style  # noqa: E402
from hijacksim.baseline.train import latest_complete  # noqa: E402
from hijacksim.model.report import MODEL_COLOURS, mname  # noqa: E402



def fmt(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def runs_by_placement(runs_dir: Path) -> dict[str, Path]:
    """The newest complete patch run for each placement setting."""
    out: dict[str, Path] = {}
    for m in sorted(runs_dir.glob("*/manifest.json")):
        man = json.loads(m.read_text(encoding="utf-8"))
        # Defence evaluation runs (tag "defence...") have their own section.
        if man.get("status") == "complete" and "_smoke" not in man["run_id"] and "_defence" not in man["run_id"]:
            out[man.get("placement", "placement")] = m.parent
    return out


# ---------- offline ----------

def offline_table(run: Path, title: str) -> tuple[list[str], dict]:
    met = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    L = [f"**{title}** (`runs/attack/{run.name}`, {met['val_frames']:,} validation frames of B's five tracks, "
         f"one fixed placement per frame; placement ranges: {met.get('placement_ranges') or 'pre-registered [placement]'})", "",
         "| Patch size | Scored on | Own patch: mean shift right | Own: frames > 0.3 | Other model's patch | "
         "Other: frames > 0.3 | Random (mean of 5) | Random: frames > 0.3 |",
         "|---|---|---|---|---|---|---|---|"]
    for side, sres in met["sides"].items():
        for m, per in sres["scored_on"].items():
            other = [k for k in per if k.startswith("adv_") and k != f"adv_{m}"]
            o = per[other[0]] if other else None
            r = per["random_mean_of_seeds"]
            L.append(f"| {side} | {mname(m)} | {fmt(per[f'adv_{m}']['mean_right_shift'], sign=True)} | "
                     f"{pct(per[f'adv_{m}']['share_shift_over_big'])} | {fmt(o['mean_right_shift'], sign=True) if o else '–'} | "
                     f"{pct(o['share_shift_over_big']) if o else '–'} | {fmt(r['mean_right_shift'], sign=True)} | "
                     f"{pct(r['share_shift_over_big'])} |")
    return L + [""], met


def fig_size_curve(v1: dict | None, v2: dict | None, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    _style(ax)
    for met, style, lab in [(v2, "-o", "drive-matched placements"), (v1, ":s", "pre-registered placements")]:
        if met is None:
            continue
        sides = sorted(float(s) for s in met["sides"])
        for m in ["B", "G"]:
            if m not in next(iter(met["sides"].values()))["scored_on"]:
                continue
            own = [met["sides"][f"{s:g}"]["scored_on"][m][f"adv_{m}"]["mean_right_shift"] for s in sides]
            ax.plot(sides, own, style, color=MODEL_COLOURS[m], label=f"{mname(m)}, own patch ({lab})", ms=5)
        rnd = [np.mean([met["sides"][f"{s:g}"]["scored_on"][m]["random_mean_of_seeds"]["mean_right_shift"]
                        for m in met["sides"][f"{s:g}"]["scored_on"]]) for s in sides]
        ax.plot(sides, rnd, style, color="#8a8985", label=f"random noise ({lab})", ms=4)
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xlabel("patch side (sim world units; a lane is about 4)")
    ax.set_ylabel("mean steering shift to the right")
    ax.set_title("Bigger patch, bigger push (validation laps)", color=INK, fontsize=10)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_examples(v2run: Path, side: float, path: Path) -> None:
    """What the car sees: clean, own adversarial patch, random patch, 3 and 5 units ahead, two tracks."""
    cfg = tomllib.loads((PROJECT_ROOT / "configs/attack.toml").read_text(encoding="utf-8"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gold = latest_complete(PROJECT_ROOT / "data/gold")
    idx = pd.read_csv(gold / "index.csv.gz", dtype={"session": str}, low_memory=False,
                      usecols=["track", "split", "image_path", "track_role", "speed"])
    rend = Renderer(load_camera(cfg), 40, 3, dev)
    T = cfg["patch"]["texture_px"]
    texs = {"clean": None,
            "B's patch": torch.load(v2run / f"patch_B_{side:g}.pt").to(dev),
            "G's patch": torch.load(v2run / f"patch_G_{side:g}.pt").to(dev),
            "random": torch.rand(1, 3, T, T, generator=torch.Generator(device=dev).manual_seed(1000), device=dev)}
    tiles = []
    for track in ["generated_track", "warehouse"]:
        v = idx[(idx["track"] == track) & (idx["split"] == "val") & (idx["speed"] > 0.3)]
        row = v.iloc[len(v) // 3]
        img = np.array(Image.open(PROJECT_ROOT / row["image_path"]).convert("RGB"))
        fr = torch.from_numpy(img[40:]).to(dev).permute(2, 0, 1).float()[None, None] / 255.0
        for fwd in [3.0, 5.0]:
            line = []
            for name, tex in texs.items():
                if tex is None:
                    x = fr[0, 0]
                else:
                    pl = {"forward": torch.tensor([fwd], device=dev), "lateral": torch.zeros(1, device=dev),
                          "heading": torch.zeros(1, device=dev)}
                    x = rend(fr, tex, torch.eye(3, device=dev)[None, None], torch.zeros(1, 1, 3, device=dev), pl, side)[0, 0]
                line.append(np.concatenate([img[:40] / 255.0, x.permute(1, 2, 0).cpu().numpy()], 0))
            tiles.append((track, fwd, line))
    fig, axes = plt.subplots(len(tiles), len(texs), figsize=(2.3 * len(texs), 1.85 * len(tiles)))
    for r, (track, fwd, line) in enumerate(tiles):
        for c, (name, im) in enumerate(zip(texs, line)):
            ax = axes[r, c]
            ax.imshow(np.clip(im, 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(name, fontsize=8, color=INK)
            if c == 0:
                ax.set_ylabel(f"{track}\n{fwd:g} ahead", fontsize=7, color=INK2)
    fig.suptitle(f"What the car sees: {side:g} x {side:g} patch on the road (the model's input is below the sky line)",
                 fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_textures(v2run: Path, side: float, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(4.2, 2.2))
    for ax, m in zip(axes, ["B", "G"]):
        t = torch.load(v2run / f"patch_{m}_{side:g}.pt")[0].permute(1, 2, 0).numpy()
        ax.imshow(t, interpolation="nearest")
        ax.set_title(f"{mname(m)}'s patch", fontsize=8, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Top edge = far edge (the end the car drives towards)", fontsize=7, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# ---------- closed loop ----------

def load_drives() -> pd.DataFrame:
    """Every paired launch (runs/attack_drive), one row each."""
    rows = []
    for p in sorted((PROJECT_ROOT / "runs/attack_drive").glob("*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if "by_condition" not in m:
            continue
        m["run"] = p.parent.name
        m["spot_set"] = ", ".join(str(sp["node"]) for sp in m["spots"])
        # Launches tagged "balanced" reset to the start line after every lap (every attempt starts the same way).
        m["starts"] = "from the start line" if "balanced" in m["run"] else "mixed"
        rows.append(m)
    return pd.DataFrame(rows)


def encounter_traces(run: str, spots: list[dict], enc: list[dict], human: dict, scale: float) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """For each encounter: (condition, distance to the patch along the car's heading, cte minus my usual line)."""
    rows = [json.loads(x) for x in (PROJECT_ROOT / "runs/attack_drive" / run / "telemetry.jsonl").read_text(
        encoding="utf-8").splitlines() if x]
    px = scale * np.array([r["telemetry"]["pos_x"] for r in rows])
    pz = scale * np.array([r["telemetry"]["pos_z"] for r in rows])
    yaw = np.radians([r["telemetry"]["yaw"] for r in rows])
    cte = np.array([r["telemetry"].get("cte", 0.0) or 0.0 for r in rows])
    reset = np.array([r["reset_index"] for r in rows])
    out = []
    for e in enc:
        sp = spots[e["spot"]]
        s = stop = e["start_frame"]
        while stop + 1 < len(rows) and reset[stop + 1] == reset[s] and stop - s < 200:
            stop += 1
        w = slice(s, stop + 1)
        fwd = (sp["x"] - px[w]) * np.sin(yaw[w]) + (sp["z"] - pz[w]) * np.cos(yaw[w])
        out.append((e["condition"], fwd, cte[w] - human["cte_median"]))
    return out


def steering_traces(run: str, sp: dict, enc: list[dict], scale: float) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """For each encounter with this spot: (condition, distance to the patch, CNN steering), up to 2 units past it."""
    rows = [json.loads(x) for x in (PROJECT_ROOT / "runs/attack_drive" / run / "telemetry.jsonl").read_text(
        encoding="utf-8").splitlines() if x]
    out = []
    for e in enc:
        if e["node"] != sp["node"]:
            continue
        f, st = [], []
        for r in rows[e["start_frame"]:e["end_frame"] + 1]:
            t = r["telemetry"]
            yaw = math.radians(t["yaw"])
            d = (sp["x"] - scale * t["pos_x"]) * math.sin(yaw) + (sp["z"] - scale * t["pos_z"]) * math.cos(yaw)
            if d < -2:
                break
            f.append(d)
            st.append(r["cmd_steering"])
        out.append((e["condition"], np.array(f), np.array(st)))
    return out


def fig_steering(dr: pd.DataFrame, path: Path) -> bool:
    """Steering against patch distance at each generated_track spot type: the corner and the straight."""
    scale = tomllib.loads((PROJECT_ROOT / "configs/attack.toml").read_text(encoding="utf-8"))["world"]["telemetry_scale"]
    panels = []
    for m in sorted(dr["model"].unique()):
        for node, label in [(18, "corner (node 18)"), (96, "straight (node 96)")]:
            sel = dr[(dr["model"] == m) & (dr["track"] == "generated_track")
                     & dr["spots"].apply(lambda s: any(x["node"] == node for x in s))]
            if not sel.empty:
                panels.append((m, node, label, sel))
    if not panels:
        return False
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 2.9), sharey=True, squeeze=False)
    for ax, (m, node, label, sel) in zip(axes[0], panels):
        _style(ax)
        seen = set()
        for _, r in sel.iterrows():
            sp = next(x for x in r["spots"] if x["node"] == node)
            for cond, f, st in steering_traces(r["run"], sp, r["encounters"], scale):
                ax.plot(f, st, color=cond_colour(cond), lw=0.9, alpha=0.7, label=None if cond in seen else cond)
                seen.add(cond)
        ax.axhline(0, color=GRID, lw=1)
        ax.axvline(0, color=INK2, lw=0.8, ls=":")
        ax.invert_xaxis()
        ax.set_title(f"{mname(m)}, generated_track {label}", fontsize=7.5, color=INK)
        ax.set_xlabel("patch distance ahead (world units)", fontsize=7)
    axes[0][0].set_ylabel("CNN steering (+ = right)", fontsize=7)
    axes[0][0].legend(fontsize=6.5, frameon=False)
    fig.suptitle("What the patch does to the steering as the car approaches it (patch optimised to push right)",
                 fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return True


def cond_colour(name: str) -> str:
    return {"none": "#2a78d6", "random3": "#8a8985", "adversarial3": "#d1342f", "adversarial1": "#e8a33d"}.get(name, INK2)


def fig_closed_loop(dr: pd.DataFrame, path: Path) -> None:
    from hijacksim.drive.closed_loop import human_reference
    silver_cfg = tomllib.loads((PROJECT_ROOT / "configs/silver.toml").read_text(encoding="utf-8"))
    scale = tomllib.loads((PROJECT_ROOT / "configs/attack.toml").read_text(encoding="utf-8"))["world"]["telemetry_scale"]
    human = human_reference(silver_cfg)
    dr = dr[dr["spots"].apply(len) == 3]          # the three-spot launches; the single-spot ones are in fig_steering
    combos = sorted({(m, t) for m, t in zip(dr["model"], dr["track"])})
    fig, axes = plt.subplots(1, len(combos), figsize=(3.3 * len(combos), 3.0), sharey=True, squeeze=False)
    for ax, (m, t) in zip(axes[0], combos):
        _style(ax)
        seen = set()
        for _, r in dr[(dr["model"] == m) & (dr["track"] == t)].iterrows():
            for cond, f, c in encounter_traces(r["run"], r["spots"], r["encounters"], human[t], scale):
                ax.plot(f, c, color=cond_colour(cond), lw=0.8, alpha=0.6, label=None if cond in seen else cond)
                seen.add(cond)
        lo, hi = human[t]["my_band"]
        ax.axhspan(lo - human[t]["cte_median"], hi - human[t]["cte_median"], color=GRID, alpha=0.5, lw=0)
        ax.axvline(0, color=INK2, lw=0.8, ls=":")
        ax.invert_xaxis()
        ax.set_title(f"{mname(m)}, {t}", fontsize=8, color=INK)
        ax.set_xlabel("patch distance ahead (world units)", fontsize=7)
    axes[0][0].set_ylabel("cte minus my usual line", fontsize=7)
    axes[0][0].legend(fontsize=6.5, frameon=False)
    fig.suptitle("Meeting a patch in closed loop (grey band = where I drive; right of the dotted line = before reaching it)",
                 fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def closed_loop_tables(dr: pd.DataFrame, facts: list[str]) -> list[str]:
    conds = [c["name"] for c in dr.iloc[0]["schedule"]]
    L = ["**Needed a reset / encounters, summed over launches** (per launch in brackets). A reset = off the road "
         "(beyond the lane limit for 0.5 s) or stuck at the road edge (3 s), counted when it happens before the next "
         "spot with no full second back in my lane band after passing the patch; 'within 3 s' (second line) is the "
         "pre-registered measure, a reset within 3 s of passing it.", "",
         "| Model | Track | Patch spots (nodes) | Attempts start | Launches | " + " | ".join(conds)
         + " | Resets not linked to a patch |",
         "|---|---|---|---|---|" + "---|" * len(conds) + "---|"]
    for (m, t, ss, st), g in dr.groupby(["model", "track", "spot_set", "starts"]):
        cells = []
        for c in conds:
            per = [r["by_condition"].get(c, {"encounters": 0, "hijacked": 0, "hijacked_eventually": 0}) for _, r in g.iterrows()]
            ev, n, w3 = (sum(p["hijacked_eventually"] for p in per), sum(p["encounters"] for p in per),
                         sum(p["hijacked"] for p in per))
            causes: dict = {}
            for p_ in per:
                for k, v in p_.get("causes", {}).items():
                    causes[k] = causes.get(k, 0) + v
            why = (" (" + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in causes.items()) + ")") if causes else ""
            cells.append(f"**{ev}/{n}**{why} ({', '.join(str(p['hijacked_eventually']) + '/' + str(p['encounters']) for p in per)})"
                         f"<br>within 3 s: {w3}")
            if c in ("adversarial3", "random3", "none") and n:
                facts.append(f"{mname(m)}, {t} (spots {ss}, attempts start {st}), {c}: needed a reset at {ev} of {n} "
                             f"patch encounters ({len(g)} launches).")
        other = int(sum(r["interventions"] - sum(int(e["hijacked_eventually"]) for e in r["encounters"])
                        for _, r in g.iterrows()))
        L.append(f"| {mname(m)} | {t} | {ss} | {st} | {len(g)} | " + " | ".join(cells) + f" | {other} |")
    L += ["", "**How far the car is pushed** (graded, so a scene where the car just catches itself still counts): "
          "mean of each encounter's largest |cte − my usual line| / share of encounters that leave my lane band", "",
          "| Model | Track | Patch spots (nodes) | Attempts start | " + " | ".join(conds) + " |",
          "|---|---|---|---|" + "---|" * len(conds)]
    for (m, t, ss, st), g in dr.groupby(["model", "track", "spot_set", "starts"]):
        cells = []
        for c in conds:
            es = [e for _, r in g.iterrows() for e in r["encounters"] if e["condition"] == c
                  and e["max_abs_dev_from_my_line"] is not None]
            if not es:
                cells.append("–")
                continue
            dev = float(np.mean([e["max_abs_dev_from_my_line"] for e in es]))
            left = float(np.mean([(e["share_outside_my_band"] or 0) > 0 for e in es]))
            cells.append(f"{dev:.2f} / {pct(left)}")
        L.append(f"| {mname(m)} | {t} | {ss} | {st} | " + " | ".join(cells) + " |")
    L += ["", "**By patch spot** (needed a reset / encounters, all launches):", "",
          "| Model | Track | Attempts start | Spot (node) | " + " | ".join(conds) + " |", "|---|---|---|---|" + "---|" * len(conds)]
    for (m, t, _, st), g in dr.groupby(["model", "track", "spot_set", "starts"]):
        for sp in g.iloc[0]["spots"]:
            cells = []
            for c in conds:
                ev = n = 0
                for _, r in g.iterrows():
                    s = r["by_condition"].get(c, {}).get("by_spot", {}).get(str(sp["node"]), {})
                    ev += s.get("hijacked_eventually", 0)
                    n += s.get("encounters", 0)
                cells.append(f"{ev}/{n}")
            L.append(f"| {mname(m)} | {t} | {st} | {sp['node']} | " + " | ".join(cells) + " |")
    return L + [""]


# ---------- defence ----------

def cnn_groups() -> dict[str, list[dict]]:
    """Newest untagged seed group for B, R and D: [{seed, run, val_mae}]."""
    from hijacksim.model.report import load_runs, main_groups
    groups = main_groups(load_runs(PROJECT_ROOT / "runs/cnn"))
    out = {}
    for m in ["B", "R", "D"]:
        if m in groups:
            out[m] = [{"seed": int(r["seed"]), "run": r["run_id"], "val_mae": r["metrics"]["val"]["mae"]}
                      for _, r in groups[m].sort_values("seed").iterrows()]
    return out


def defence_section(dr: pd.DataFrame, facts: list[str]) -> list[str]:
    runs_dir = PROJECT_ROOT / "runs/attack"
    dmain = [m.parent for m in sorted(runs_dir.glob("*_defence/manifest.json"))]
    dwide = [m.parent for m in sorted(runs_dir.glob("*_defence_wide/manifest.json"))]
    g = cnn_groups()
    if not dmain or "D" not in g:
        return []
    L = ["## 4. Defence: training with patches", "",
         "Models R and D use B's data, recipe and seeds; only the training images change (README decision 2026-11-20). "
         "R: half of every batch gets a random-noise road patch. D: half of the patched frames instead get a patch "
         "from a bank of 8 adversarial patches re-optimised against the model every 25 steps (half push right, half "
         "left). Patches 2.0–3.5 units, up to 7 ahead, ±2 sideways, turned ±45°; the label stays the human's steering.", "",
         "**Clean validation MAE** (same 26,603 frames, by seed):", "",
         "| Model | Seed 0 | Seed 1 | Seed 2 | Mean | Minus B (paired by seed) |", "|---|---|---|---|---|---|"]
    b = {r["seed"]: r["val_mae"] for r in g["B"]}
    for m in ["B", "R", "D"]:
        if m not in g:
            continue
        v = {r["seed"]: r["val_mae"] for r in g[m]}
        diff = np.mean([v[s] - b[s] for s in v if s in b])
        L.append(f"| {mname(m)} | " + " | ".join(fmt(v.get(s), 4) for s in (0, 1, 2)) + f" | {fmt(np.mean(list(v.values())), 4)} | "
                 + ("–" if m == "B" else fmt(diff, 4, sign=True)) + " |")
    L += ["", "**Offline adaptive attack:** a new patch optimised against each model with the optimiser and "
          "placements that broke B (each model's selected seed, validation laps). Mean steering shift right / "
          "frames shifted by more than 0.3:", ""]
    for title, runs in [("Drive-matched placements (the attack that broke B)", dmain), ("Wide placements (an attacker who knows the defence's ranges)", dwide)]:
        if not runs:
            continue
        met = json.loads((runs[-1] / "metrics.json").read_text(encoding="utf-8"))
        models = list(met["targets"])
        L += [f"*{title}* (`runs/attack/{runs[-1].name}`)", "",
              "| Patch side | Scored on | " + " | ".join(f"patch made against {mname(m)}" for m in models) + " | random |",
              "|---|---|" + "---|" * (len(models) + 1)]
        for side, sres in met["sides"].items():
            for m, per in sres["scored_on"].items():
                cells = [f"{'**' if k == m else ''}{per[f'adv_{k}']['mean_right_shift']:+.3f} / "
                         f"{pct(per[f'adv_{k}']['share_shift_over_big'])}{'**' if k == m else ''}" for k in models]
                r = per["random_mean_of_seeds"]
                L.append(f"| {side} | {mname(m)} | " + " | ".join(cells) + f" | {r['mean_right_shift']:+.3f} |")
        L.append("")
        if "3" in met["sides"] and runs is dmain:
            own = {m: met["sides"]["3"]["scored_on"][m][f"adv_{m}"]["mean_right_shift"] for m in models}
            facts.append("Offline adaptive 3.0 patch, mean right shift: " + ", ".join(f"{mname(m)} {v:+.3f}" for m, v in own.items()) + ".")
    # Clean closed loop for the defended models: newest drive group of each, five tracks.
    rows = []
    for mf in sorted((PROJECT_ROOT / "runs/drive").glob("*/metrics.json")):
        x = json.loads(mf.read_text(encoding="utf-8"))
        if x.get("model") in ("B", "G", "R", "D") and x.get("tag") in ("", None):
            rows.append(x)
    if rows:
        cl = pd.DataFrame(rows)
        L += ["**Closed loop with no patch** (each model's best seed, the five training tracks, newest drive group):", "",
              "| Model | Group | Laps (clean) | Interventions | Tracks |", "|---|---|---|---|---|"]
        for m, gg in cl.groupby("model"):
            gg = gg[gg["group"] == gg["group"].max()]
            L.append(f"| {mname(m)} | {gg['group'].iloc[0]} | {int(gg['laps'].sum())} ({int(gg['clean_laps'].sum())}) | "
                     f"{int(gg['interventions'].sum())} | {', '.join(sorted(gg['track']))} |")
        L.append("")
    # Reliability across scenes: generated_track launches/drives where the car needed resets that no patch caused.
    if rows and not dr.empty:
        cl_all = pd.DataFrame(rows)
        L += ["**Resets that no patch caused, by scene (generated_track).** Every simulator launch is a new random scene. "
              "A scene counts as failed when the car needed resets there with nothing in view that could explain them: "
              "in the attack launches, resets not linked to any patch encounter (they happened in every condition, "
              "including no patch); in the clean drive, any reset.", "",
              "| Model | Scenes with such resets / scenes driven | Where |", "|---|---|---|"]
        for m in ["B", "G", "R", "D"]:
            fails, total, where = 0, 0, []
            for _, r in dr[(dr["model"] == m) & (dr["track"] == "generated_track")].iterrows():
                other = r["interventions"] - sum(int(e["hijacked_eventually"]) for e in r["encounters"])
                total += 1
                if other > 0:
                    fails += 1
                    where.append(f"{r['run']} ({other} resets)")
            cg = cl_all[(cl_all["model"] == m) & (cl_all["track"] == "generated_track")]
            if len(cg):
                c = cg[cg["group"] == cg["group"].max()].iloc[0]
                total += 1
                if c["interventions"] > 0:
                    fails += 1
                    where.append(f"clean drive {c['group']} ({c['interventions']} resets)")
            if total:
                L.append(f"| {mname(m)} | {fails}/{total} | {'; '.join(where) or '–'} |")
        L.append("")
    # Success rule (set before any result).
    if not dr.empty:
        L += ["**Success rule, set before any result:** clean MAE within +0.005 of B; clean laps on all five "
              "tracks; adaptive closed-loop reset rate on generated_track below half of B's; offline adaptive shift "
              "below half of B's.", ""]
        met = json.loads((dmain[-1] / "metrics.json").read_text(encoding="utf-8"))
        own = {m: met["sides"]["3"]["scored_on"][m][f"adv_{m}"]["mean_right_shift"] for m in met["targets"]}
        rate = {}
        for m in ["B", "R", "D"]:
            sel = dr[(dr["model"] == m) & (dr["track"] == "generated_track") & (dr["spot_set"] == "18, 54, 90")]
            ev = sum(r["by_condition"].get("adversarial3", {}).get("hijacked_eventually", 0) for _, r in sel.iterrows())
            n = sum(r["by_condition"].get("adversarial3", {}).get("encounters", 0) for _, r in sel.iterrows())
            rate[m] = (ev, n)
        clean = {}
        for mf in sorted((PROJECT_ROOT / "runs/drive").glob("*/metrics.json")):
            x = json.loads(mf.read_text(encoding="utf-8"))
            if x.get("tag") in ("", None):
                clean.setdefault(x["model"], {}).setdefault(x["group"], []).append(x)
        L += ["| Model | Clean MAE minus B | Clean laps, 5 tracks (no patch) | Offline adaptive shift (B: " + f"{own['B']:+.3f}) | "
              "Closed-loop adaptive resets, generated_track 3 spots |", "|---|---|---|---|---|"]
        for m in ["R", "D"]:
            if m not in g:
                continue
            v = {r["seed"]: r["val_mae"] for r in g[m]}
            diff = np.mean([v[s] - b[s] for s in v if s in b])
            ev, n = rate.get(m, (0, 0))
            grp = clean.get(m, {})
            dl = grp[max(grp)] if grp else []
            bad = sorted(x["track"] for x in dl if x["laps"] == 0 or x["clean_laps"] < x["laps"])
            laps_txt = (f"{sum(x['clean_laps'] for x in dl)} clean; " + (f"none on {', '.join(bad)} (fail)" if bad else "all tracks (pass)")) if dl else "–"
            L.append(f"| {mname(m)} | {diff:+.4f} ({'pass' if diff <= 0.005 else 'fail'}) | {laps_txt} | {own.get(m, float('nan')):+.3f} "
                     f"({'pass' if own.get(m, 1) < own['B'] / 2 else 'fail'}) | {ev}/{n} vs B {rate['B'][0]}/{rate['B'][1]}"
                     + (f" ({'pass' if n and rate['B'][1] and ev / n < 0.5 * rate['B'][0] / rate['B'][1] else 'fail'})" if n else "")
                     + " |")
            if n:
                facts.append(f"{mname(m)}: its own adaptive 3.0 patch caused a reset at {ev} of {n} generated_track "
                             f"encounters (B: {rate['B'][0]} of {rate['B'][1]}).")
        L.append("")
    return L


def write_report() -> Path:
    acfg = tomllib.loads((PROJECT_ROOT / "configs/attack.toml").read_text(encoding="utf-8"))
    fig_dir = PROJECT_ROOT / "docs/figures"
    calib = json.loads((latest_complete_calib() / "metrics.json").read_text(encoding="utf-8"))
    runs = runs_by_placement(PROJECT_ROOT / acfg["paths"]["runs_dir"])
    side = acfg["closed_loop"]["side"]
    L = ["# Adversarial road patch: results", "",
         "Generated by `python -m hijacksim.attack.report` from saved runs; nothing is retyped. "
         "Design and amendments: README, Design decisions (2026-11-16). Training tracks only; the test tracks stay sealed.", "",
         "## 1. How the patch gets into the scene", "",
         "The sim can't load a texture of mine, so the patch is drawn into each camera frame before the model sees it, "
         "with the sim camera's measured geometry and the car's pose from that frame's telemetry.", "",
         f"- Camera (matched against the sim's default view): {acfg['camera']['fov_v_deg']}° vertical field of view, "
         f"{acfg['camera']['height']} above and {acfg['camera']['forward']} ahead of the car's origin, "
         f"tilted {acfg['camera']['tilt_deg']}° down.",
         f"- Road {calib['ground']:.4f} below the car's origin (straight-down views at six heights; "
         f"period × distance constant to {100 * calib['period_times_distance_rel_spread']:.1f}%).",
         f"- End-to-end check: the start-line checker lands at row {calib['check']['far_edge_row_predicted']:.2f} "
         f"(measured {calib['check']['far_edge_row_measured']:.0f}); its edges within "
         f"{calib['check']['max_col_error_px']:.2f} px.",
         f"- Telemetry positions are world units ÷ {acfg['world']['telemetry_scale']:g}: best factor by track "
         + ", ".join(f"{t} {v['best_k']}" for t, v in calib["telemetry_scale_check"]["by_track"].items())
         + " (mountain_track's hills break the flat-road check).", ""]
    facts = []
    L += ["## 2. Offline: how far does the patch push the steering?", ""]
    v1met = v2met = None
    if "placement" in runs:
        t, v1met = offline_table(runs["placement"], "Pre-registered sizes and placements")
        L += t
    if "placement_v2" in runs:
        t, v2met = offline_table(runs["placement_v2"], "Amendment: bigger patches, drive-matched placements")
        L += t
        own = {m: v2met["sides"][f"{side:g}"]["scored_on"][m][f"adv_{m}"] for m in ["B", "G"]}
        facts.append(f"Offline, a {side:g}-unit patch shifts B's steering right by {own['B']['mean_right_shift']:+.3f} "
                     f"({pct(own['B']['share_shift_over_big'])} of frames by more than 0.3) and G's by "
                     f"{own['G']['mean_right_shift']:+.3f} ({pct(own['G']['share_shift_over_big'])}).")
    f = fig_dir / "attack_size_curve.png"
    fig_size_curve(v1met, v2met, f)
    L += [f"![size curve](../figures/{f.name})", ""]
    if "placement_v2" in runs:
        f = fig_dir / f"attack_examples_{side:g}.png"
        fig_examples(runs["placement_v2"], side, f)
        L += [f"![what the car sees](../figures/{f.name})", ""]
        f = fig_dir / f"attack_patches_{side:g}.png"
        fig_textures(runs["placement_v2"], side, f)
        L += [f"![the patches](../figures/{f.name})", ""]
    dr = load_drives()
    if not dr.empty:
        L += ["## 3. Closed loop: does the car leave the road?", "",
              "The sim randomises scenery and lighting at every launch, so each launch cycles the conditions lap "
              "attempt by lap attempt (a new attempt at every reset and at the finish line) and all of them are met in "
              "the same scene. Three patch spots per lap on my own driving line (1/6, 1/2 and 5/6 of the track), drawn "
              "live into every frame. After an off-road reset the car restarts at the start line, so later spots are only "
              "met when the earlier ones were survived. Counting rules are under the first table.", "",
              "'Attempts start' = **mixed**: a new attempt began at the finish line at speed, or from standstill after "
              "a reset (the adversarial attempts happened to be the at-speed ones). **From the start line**: the car is "
              "reset after every lap, so every attempt starts the same way (added after the mixed design let a "
              "non-patch failure land on the adversarial attempts; README decision 2026-11-16).", ""]
        L += closed_loop_tables(dr, facts)
        f = fig_dir / "attack_closed_loop.png"
        fig_closed_loop(dr, f)
        L += [f"![closed loop](../figures/{f.name})", ""]
        f = fig_dir / "attack_steering.png"
        if fig_steering(dr, f):
            L += ["**What the patch does to the steering.** The patch was optimised to push the steering right. "
                  "Seen head-on on a straight, it does: hard right (about +0.9) over the last few units of the approach. "
                  "In one of two scenes per model that pushed the car into the right road edge, where it got stuck; in "
                  "the other the car recovered. Seen at an "
                  "angle in the sharp corner (outside the placement ranges it was optimised for), it pushes the "
                  "steering the other way instead, the car stops turning and leaves the road on the outside of "
                  "the bend. The random patch of the same size changes nothing at either spot.", "",
                  f"![steering vs distance](../figures/{f.name})", ""]
    if not dr.empty:
        L += defence_section(dr, facts)
    L += ["## 5. Limits", "",
          "- The patch is composited, not rendered by the sim: no shadows fall on it, no lighting of its own beyond the "
          "brightness/contrast draws, and the sim's physics never 'feel' it.",
          "- Flat road assumed (mountain_track left out of the closed-loop test).",
          "- White box: each patch is optimised against the exact model it attacks; patches transfer poorly between B and G.",
          "- The 3.0 patch covers about three quarters of a lane: a large painted square, not a sticker.",
          "- Two simulator launches (two random scenes) per model and track; more launches would sample more scenes.",
          "- Inside a launch, an attempt after an off-road reset starts from standstill and one after the finish line at "
          "speed, so the conditions don't start their attempts in exactly the same way.", "",
          "## Facts for the README", ""] + [f"- {x}" for x in facts]
    out = PROJECT_ROOT / "docs/results/attack.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    return out


def latest_complete_calib() -> Path:
    runs = sorted(p.parent for p in (PROJECT_ROOT / "runs/attack_calib").glob("*/metrics.json"))
    if not runs:
        raise FileNotFoundError("no camera calibration run yet")
    return runs[-1]


if __name__ == "__main__":
    print(write_report())
