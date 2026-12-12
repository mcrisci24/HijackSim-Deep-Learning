"""Write the Silver data-quality report (markdown + two figures) for one Silver run.

Usage: .venv\\Scripts\\python.exe -m hijacksim.silver.report data\\silver\\<run_id>
(build.py calls this automatically at the end.)

Every number in the report is computed here from the run's frames.csv.gz and manifest.json,
so the report can't drift from the data.
"""
from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from hijacksim import PROJECT_ROOT  # noqa: E402
from hijacksim.silver.rules import DROP_REASONS, FLAGS  # noqa: E402

# Reference palette: categorical slot 1 (blue) = kept, slot 2 (orange) = dropped.
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

RULE_TEXT = {
    "bad_frame": ("Image file missing, wrong size, wrong sha256 or wrong dimensions", "integrity: a label without its true image is useless"),
    "not_moving": ("speed < {min_speed}", "parked or creeping car; the steering label means nothing"),
    "hit": ("sim reports a collision (`hit` != none)", "crash frames aren't lane-keeping"),
    "after_hit": ("the {after_hit_frames} frames after a hit, same segment", "recovering from a crash"),
    "after_reset": ("the {after_reset_frames} frames from a reset (B button)", "car sitting on the start line"),
    "off_road": (r"\|cte\| above the track's limit (provisional, see config)", "car off the road"),
    "obstacle_zone": ("frame inside a listed obstacle zone (session + node range)", "swerving round an obstacle isn't lane-keeping"),
    "road_end": ("activeNode at or past the track's road_end_node (roads that end, see config)", "the road ends in view and the driver brakes for it"),
    "duplicate_image": ("same image sha256 as the previous frame, same segment", "a repeated image adds no information"),
}
FLAG_TEXT = {
    "time_gap": "more than {max_frame_gap_s} s since the previous frame in the same segment",
    "seq_gap": "telemetry sequence number skipped (a sim message was not paired with a command)",
    "brake_or_reverse": "left trigger pressed (throttle command < 0)",
    "partial_lap": "frame belongs to the unfinished lap at the start or end of a session",
    "cte_unreliable": "inside a listed stretch where the sim's track progress was stuck, so cte is wrong and the off-road rule is skipped (see config)",
}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_cte_along_lap(df: pd.DataFrame, path: Path) -> None:
    tracks = sorted(df["track"].unique())
    fig, axes = plt.subplots(len(tracks), 1, figsize=(8, 2.6 * len(tracks)), facecolor=SURFACE)
    axes = [axes] if len(tracks) == 1 else axes
    for ax, tr in zip(axes, tracks):
        # Frames with a stuck track tracker have a wrong node and cte, so they'd only add noise here.
        d = df[(df["track"] == tr) & ~df["flags"].str.contains("cte_unreliable", na=False)]
        x = d["activeNode"] / d["totalNodes"]
        k = d["keep"]
        ax.scatter(x[k], d.loc[k, "cte"], s=1, color=BLUE, alpha=0.25, linewidths=0, label="kept", rasterized=True)
        ax.scatter(x[~k], d.loc[~k, "cte"], s=3, color=ORANGE, alpha=0.8, linewidths=0, label="dropped", rasterized=True)
        _style(ax)
        ax.set_title(f"{tr}: lane position along the lap ({len(d):,} frames)", loc="left", fontsize=9, color=INK)
        ax.set_ylabel("cte", fontsize=8, color=INK2)
        ax.legend(loc="upper right", fontsize=7, frameon=False, markerscale=6)
    axes[-1].set_xlabel("position along the lap (activeNode / totalNodes)", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_steering(df: pd.DataFrame, path: Path) -> None:
    kept = df[df["keep"]]
    tracks = sorted(kept["track"].unique())
    fig, axes = plt.subplots(1, len(tracks), figsize=(4 * len(tracks), 2.8), facecolor=SURFACE, sharey=True)
    axes = [axes] if len(tracks) == 1 else axes
    bins = [i / 20 for i in range(-20, 21)]
    for ax, tr in zip(axes, tracks):
        s = kept.loc[kept["track"] == tr, "cmd_steering"]
        w = [100 / len(s)] * len(s)
        ax.hist(s, bins=bins, weights=w, color=BLUE, edgecolor=SURFACE, linewidth=1)
        _style(ax)
        ax.set_title(f"{tr}: kept steering labels (mean {s.mean():+.2f})", loc="left", fontsize=9, color=INK)
        ax.set_xlabel("steering command (-1 left, +1 right)", fontsize=8, color=INK2)
    axes[0].set_ylabel("% of kept frames", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def _count(series: pd.Series, name: str) -> int:
    return int(series.str.split(";").apply(lambda xs: name in xs).sum())


def write_report(run_dir: Path, cfg: dict, log=None) -> Path:
    m = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    df = pd.read_csv(run_dir / "frames.csv.gz", keep_default_na=False,
                     dtype={"session": str, "drop_reasons": str, "flags": str})
    df["keep"] = df["keep"].astype(str).eq("True")
    df["lap_complete"] = df["lap_complete"].astype(str).eq("True")
    run_id = m["run_id"]
    rules = cfg["rules"]

    report_dir = PROJECT_ROOT / cfg["paths"]["report_dir"]
    fig_dir = PROJECT_ROOT / cfg["paths"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    f_cte = fig_dir / f"silver_cte_along_lap_{run_id}.png"
    f_steer = fig_dir / f"silver_steering_{run_id}.png"
    fig_cte_along_lap(df, f_cte)
    fig_steering(df, f_steer)

    L: list[str] = []
    L.append(f"# Silver data-quality report — run `{run_id}`\n")
    L.append(f"Generated by `hijacksim/silver/report.py` from `data/silver/{run_id}/` "
             f"(`frames.csv.gz` sha256 `{m['output']['sha256'][:12]}…`, config `{m['config_file']}` "
             f"sha256 `{m['config_sha256'][:12]}…`, git commit `{m['git_commit'] or 'none yet'}`). "
             "Every number below is computed from that run. Bronze was only read, never changed.\n")
    L.append(f"**Result:** {m['frames_kept']:,} of {m['frames_in']:,} frames kept "
             f"({100 * m['frames_kept'] / m['frames_in']:.1f}%), from {len(m['sessions_included'])} sessions (complete, or recovered after the recorder died).\n")

    L.append("## 1. Inventory\n")
    L.append("| Session | Track | Role | Bronze status | Frames | In Silver? |\n|---|---|---|---|---|---|")
    for s in m["sessions_included"]:
        L.append(f"| `{s['session']}` | {s['track']} | {s['track_role']} | {s.get('bronze_status', 'complete')} | {s['frames_in']:,} | yes |")
    for s in m["sessions_excluded"]:
        L.append(f"| `{s['session']}` | {s['track']} | — | {s['status']} | {s['frames']:,} | no: {s['reason']} |")
    L.append("")

    L.append("## 2. Integrity checks (all must pass, or the build stops)\n")
    L.append("| Session | Telemetry sha256 = Bronze manifest | Track check | Bad frame files | Role from |\n|---|---|---|---|---|")
    for s in m["sessions_included"]:
        tc = s["track_check"]
        scene = "scene_loaded not recorded" if tc["scene_loaded"] is None else f"scene_loaded = {tc['scene_loaded']}"
        L.append(f"| `{s['session']}` | yes | {scene}; totalNodes {tc['total_nodes_seen']} = expected {tc['total_nodes_expected']} | "
                 f"{s['bad_frames']} | {s['role_source']} |")
    L.append("\nEach frame file was re-read and checked for: exists, byte size, sha256 against the recorder's value, "
             f"and image size {rules['image_size'][0]}×{rules['image_size'][1]}.\n")

    L.append("## 3. Rules\n")
    L.append("Dropped frames stay in the Silver table with their reasons, so every drop can be audited. "
             "A frame can break more than one rule.\n")
    L.append("| Rule | Drops a frame when | Why |\n|---|---|---|")
    for r in DROP_REASONS:
        what, why = RULE_TEXT[r]
        L.append(f"| `{r}` | {what.format(**rules)} | {why} |")
    L.append("\nFlags (frame kept, but marked):\n")
    L.append("| Flag | Meaning |\n|---|---|")
    for f in FLAGS:
        L.append(f"| `{f}` | {FLAG_TEXT[f].format(**rules)} |")
    lim = cfg["off_road_abs_cte"]
    L.append(f"\nOff-road |cte| limits: " + ", ".join(f"{k} {v}" for k, v in lim.items()) +
             " (provisional; no off-road moment has been recorded yet).")
    for z in cfg.get("obstacle_zones", []):
        L.append(f"\nObstacle zone: `{z['session']}` ({z['track']}), activeNode {z['node_min']}–{z['node_max']}: {z['reason']}")
    for tr, node in cfg.get("road_end_node", {}).items():
        L.append(f"\nRoad end: {tr} from activeNode {node} on (the config comment says how I set it).")
    for f in cfg.get("cte_faults", []):
        L.append(f"\nStuck track progress: `{f['session']}` ({f['track']}), frames {f['frame_min']}–{f['frame_max']}: {f['reason']}")
    L.append("")

    L.append("## 4. Before and after, per session\n")
    head = "| Session | Track | Frames in | " + " | ".join(f"`{r}`" for r in DROP_REASONS) + " | Kept | % kept | Complete laps |"
    L.append(head)
    L.append("|" + "---|" * (6 + len(DROP_REASONS)))
    for (sess, tr), d in df.groupby(["session", "track"], sort=False):
        counts = [_count(d["drop_reasons"], r) for r in DROP_REASONS]
        kept = int(d["keep"].sum())
        laps = d.loc[d["lap_complete"], "lap_id"].nunique()
        L.append(f"| `{sess}` | {tr} | {len(d):,} | " + " | ".join(f"{c:,}" for c in counts) +
                 f" | {kept:,} | {100 * kept / len(d):.1f}% | {laps} |")
    tot = [_count(df["drop_reasons"], r) for r in DROP_REASONS]
    L.append(f"| **all** | | **{len(df):,}** | " + " | ".join(f"{c:,}" for c in tot) +
             f" | **{int(df['keep'].sum()):,}** | {100 * df['keep'].mean():.1f}% | |")
    L.append("\nFlag counts (all frames): " + ", ".join(f"`{f}` {_count(df['flags'], f):,}" for f in FLAGS) + ".\n")

    L.append("## 5. What's left, per track (kept frames only)\n")
    L.append("| Track | Role | Sessions | Kept frames | Minutes | Complete laps | cte median (driver's usual line) | cte 5th–95th pct | Steering mean | Steering exactly 0 | \\|steering\\| > 0.5 | Speed median |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    k = df[df["keep"]]
    k_cte = k[~k["flags"].str.contains("cte_unreliable", na=False)]   # cte stats only where cte is valid
    for tr, d in k.groupby("track"):
        c = k_cte.loc[k_cte["track"] == tr, "cte"]
        laps = sum(g.loc[g["lap_complete"], "lap_id"].nunique() for _, g in df[df["track"] == tr].groupby("session"))
        L.append(f"| {tr} | {d['track_role'].iloc[0]} | {d['session'].nunique()} | {len(d):,} | {len(d) / 20 / 60:.1f} | {laps} | "
                 f"{c.median():.2f} | {c.quantile(0.05):.2f} to {c.quantile(0.95):.2f} | "
                 f"{d['cmd_steering'].mean():+.3f} | {100 * (d['cmd_steering'] == 0).mean():.1f}% | "
                 f"{100 * (d['cmd_steering'].abs() > 0.5).mean():.1f}% | {d['speed'].median():.2f} |")
    L.append("\nMinutes = kept frames ÷ 20 frames/s. The cte columns leave out frames flagged `cte_unreliable`.\n")

    L.append("## 6. Figures\n")
    L.append(f"![Lane position along the lap](../figures/{f_cte.name})\n")
    L.append("Lane position (cte) at every point of the lap: kept frames in blue, dropped in orange. "
             "Each track has its own reference line, so cte isn't comparable across tracks. "
             "Frames flagged `cte_unreliable` are left out.\n")
    L.append(f"![Steering labels](../figures/{f_steer.name})\n")
    L.append("Steering labels the model will learn from. The tall bar at 0 is the stick resting in its deadzone.\n")

    L.append("## 7. Known limits (not fixed by Silver)\n")
    L.append("- **Reaction delay:** each label is the command the driver was giving when the frame arrived. A human reacts "
             "a little after seeing the road, so the best label may be a few frames later. Not corrected here; Gold "
             "tests label shifts on validation laps only.\n"
             "- **Steering bias:** most tracks lean right on average (see section 5), and hard left turns are rare. "
             "Share of kept frames with steering < -0.5 vs > +0.5: " +
             "; ".join(f"{tr} {100 * (g < -0.5).mean():.1f}% vs {100 * (g > 0.5).mean():.1f}%" for tr, g in
                       k.groupby('track')['cmd_steering']) +
             ". A test track with sharp left turns would ask for something the model has seen very little of. "
             "Gold can fix this with a mirror flip (image flipped, steering negated). Not done in Silver.\n"
             "- **The cone:** why a cone was in the lane in one generated_track session and not the other is unknown. "
             f"That stretch is dropped for that session only ({_count(df['drop_reasons'], 'obstacle_zone'):,} frames); "
             "the other generated_track session still covers it, without the cone.\n"
             "- **Off-road limits** are provisional until an off-road moment is seen and checked by eye.\n"
             "- **Recording speed differs between sessions** (generated_track session 3 was driven at about half the "
             "speed of session 1). Kept as is; the model predicts steering.\n")
    for s_ in m["sessions_included"]:
        if s_.get("bronze_status") == "recovered":
            L.append(f"- **Recovered session `{s_['session']}`** ({s_['track']}): the recorder died after a long "
                     "pause, before it could close the session. `hijacksim/bronze/recover.py` checked every "
                     "telemetry row against its frame file and marked the session `recovered`; the original "
                     "manifest is kept next to it.\n")
    out = report_dir / f"silver_report_{run_id}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    return out


if __name__ == "__main__":
    rd = Path(sys.argv[1]).resolve()
    c = tomllib.loads((PROJECT_ROOT / "configs/silver.toml").read_text(encoding="utf-8"))
    print(write_report(rd, c))
