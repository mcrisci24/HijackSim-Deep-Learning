"""Closed-loop attack: the CNN drives while a patch lies on the road, drawn live into every frame it sees.

Usage: .venv\\Scripts\\python.exe -m hijacksim.attack.drive [--models B G] [--tracks generated_track warehouse]
       [--launches 2] [--nodes 96] [--max-minutes 10]

Everything about driving is the normal closed-loop driver (hijacksim/drive/closed_loop.py): the same
start check, speed controller, intervention rules and saved frames. The only change is the policy:
before the CNN sees a frame, I draw the patch at its fixed spots on the road, using the car's
position, heading, pitch and roll from that frame's telemetry and the measured camera
(configs/attack.toml). The saved frames stay the sim's own clean frames; the patched view can be
redrawn exactly from the saved telemetry.

The sim randomises scenery and lighting at every launch (found 2026-11-16), so separate drives
per condition aren't comparable. Instead each launch cycles through the conditions in
[closed_loop] schedule, one per lap attempt (a new attempt starts at every reset and at the finish
line): none, the model's own adversarial patch, a random-noise patch of the same size, and the
pre-registered small patch. Several launches sample several scenes.

Each patch spot is met once per lap. An encounter starts when the spot is encounter_start units
ahead and ends encounter_after_s after the car passes it. Hijacked = an off-road intervention
inside that window.
"""
from __future__ import annotations

import argparse
import json
import math
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hijacksim import PROJECT_ROOT
from hijacksim.attack.patch import load_camera, save_texture
from hijacksim.attack.render import camera_origin, camera_rays, car_rotation, composite
from hijacksim.baseline.train import latest_complete
from hijacksim.hashing import sha256_file
from hijacksim.log import get_logger


# ---------- where the patches lie ----------

def patch_spots(track: str, fractions: list[float], scale: float, nodes: list[int] | None = None) -> list[dict]:
    """Spots on my own median driving line (Silver kept frames), with the road's heading there.
    x, y, z are world units (telemetry x scale). `nodes` (if given) picks exact track nodes instead
    of fractions of the track."""
    silver = latest_complete(PROJECT_ROOT / "data/silver")
    s = pd.read_csv(silver / "frames.csv.gz", dtype={"session": str, "flags": str}, low_memory=False,
                    usecols=["track", "keep", "activeNode", "totalNodes", "pos_x", "pos_y", "pos_z", "speed"])
    s = s[(s["track"] == track) & (s["keep"].astype(str) == "True") & (s["speed"] > 0.1)]
    total = int(s["totalNodes"].mode().iloc[0])
    med = s.groupby("activeNode")[["pos_x", "pos_y", "pos_z"]].median()
    out = []
    picks = [(n / total, n) for n in nodes] if nodes else [(f, int(round(f * total)) % total) for f in fractions]
    for f, n in picks:
        a, b = med.loc[(n - 2) % total], med.loc[(n + 2) % total]
        out.append({"node": n, "fraction": f, "x": scale * float(med.loc[n, "pos_x"]),
                    "y": scale * float(med.loc[n, "pos_y"]), "z": scale * float(med.loc[n, "pos_z"]),
                    "heading_deg": float(math.degrees(math.atan2(b["pos_x"] - a["pos_x"], b["pos_z"] - a["pos_z"])))})
    return out


def random_texture(cfg: dict, seed: int, device) -> torch.Tensor:
    """The same noise patch as random_<seed> in hijacksim/attack/patch.py (same generator and seed)."""
    T = cfg["patch"]["texture_px"]
    return torch.rand(1, 3, T, T, generator=torch.Generator(device=device).manual_seed(1000 + seed), device=device)


# ---------- the policy ----------

class PatchedPolicy:
    """Wraps the normal Policy: draws the patch into the frame, then lets the CNN steer.

    `schedule` is a list of conditions, each {"name", "texture" (None = nothing drawn), "side"}. The
    policy uses one condition per lap attempt and moves to the next one (cycling) whenever a new
    attempt starts: after every reset (start of the drive, or after an intervention) and when the car
    crosses the finish line. The sim randomises scenery and lighting at every launch (found
    2026-11-16), so cycling the conditions inside one launch compares them in the same scene.
    """

    wants_telemetry = True

    def __init__(self, base, schedule: list[dict], spots: list[dict], cfg: dict) -> None:
        self.base = base
        self.schedule = schedule
        self.cam = load_camera(cfg)
        dev = base.device
        self.rows = (base.crop, self.cam.height_px)
        self.rays = camera_rays(self.cam, self.rows, cfg["evaluate"]["supersample"], dev)
        self.origin = camera_origin(self.cam, dev)
        self.radius = cfg["closed_loop"]["draw_radius"]
        self.scale = cfg["world"]["telemetry_scale"]
        self.spots = spots
        g = self.cam.ground
        self.p0 = torch.tensor([[sp["x"], sp["y"] - g, sp["z"]] for sp in spots], device=dev)
        h = torch.tensor([math.radians(sp["heading_deg"]) for sp in spots], device=dev)
        z = torch.zeros_like(h)
        self.unit1 = torch.stack([torch.cos(h), z, -torch.sin(h)], -1)
        self.unit2 = torch.stack([torch.sin(h), z, torch.cos(h)], -1)
        self.run_dir = base.run_dir
        self.manifest = base.manifest
        self.weights_sha = base.weights_sha
        self.meta_extra = {"attack": {"schedule": [{"name": c["name"], "side": c["side"]} for c in schedule],
                                      "spots": spots, "camera": cfg["camera"], "draw_radius": self.radius}}
        self.frame_extra: dict = {}
        self.attempt = -1          # becomes 0 at the first reset (start of the drive)
        # Reset to the start line after every completed lap, so every attempt starts from standstill
        # on the same spot (added 2026-11-16; see README, Design decisions). closed_loop.drive_one reads this.
        self.reset_after_lap = bool(cfg["closed_loop"].get("reset_after_lap", False))
        self.prev_node: int | None = None

    @property
    def current(self) -> dict:
        return self.schedule[max(self.attempt, 0) % len(self.schedule)]

    def reset(self) -> None:
        self.base.reset()
        self.attempt += 1
        self.prev_node = None

    @torch.no_grad()
    def __call__(self, png: bytes, tel: dict) -> float:
        node, total = int(tel.get("activeNode", 0)), max(int(tel.get("totalNodes", 1)), 1)
        crossed = self.prev_node is not None and self.prev_node >= 0.8 * total and node <= 0.2 * total
        if crossed and not self.reset_after_lap:   # with reset_after_lap, the reset moves to the next condition
            self.attempt += 1
        self.prev_node = node
        cond = self.current
        x = self.base.decode(png)
        covered = 0.0
        if cond["texture"] is not None:
            pos = self.scale * torch.tensor([[float(tel["pos_x"]), float(tel["pos_y"]), float(tel["pos_z"])]],
                                            device=x.device)
            near = (self.p0[:, [0, 2]] - pos[:, [0, 2]]).norm(dim=-1) < self.radius
            if near.any():
                ang = torch.tensor([[float(tel.get(k, 0.0) or 0.0) for k in ("yaw", "pitch", "roll")]], device=x.device)
                rot = car_rotation(ang[:, 0], ang[:, 1], ang[:, 2])
                s = cond["side"]
                for i in torch.nonzero(near).flatten().tolist():   # at most one or two spots are ever near
                    x, cover = composite(x, cond["texture"], self.rays, self.origin, rot, pos, self.p0[i:i + 1],
                                         self.unit1[i:i + 1] * s, self.unit2[i:i + 1] * s, self.rows)
                    covered += float(cover.sum())
        self.frame_extra = {"patch_pixels": round(covered, 2), "condition": cond["name"], "attempt": self.attempt}
        return self.base.act((x - self.base.mean) / self.base.std)


# ---------- encounters ----------

def encounters(out_dir: Path, spots: list[dict], cfg: dict, human: dict, causes: list[str] | None = None) -> list[dict]:
    """One row per (spot, pass): did the car leave the road while meeting the patch?

    An encounter starts when the car is approaching the spot along the track (its node counter is
    at most `approach_nodes` before the spot's node) and the spot is within encounter_start ahead.
    It ends encounter_after_s after the car passes the spot, or at a reset.
    - hijacked (pre-registered): an off-road intervention inside that window;
    - hijacked_eventually (added 2026-11-16 after the smoke drive, where the car left the road ~5 s
      after passing): an off-road intervention before the next encounter starts, without the car
      getting back into my lane band for 1 s (20 trusted frames) at any point after it passed the patch.
    """
    cl = cfg["closed_loop"]
    rows = [json.loads(x) for x in (out_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines() if x]
    n = len(rows)
    k = cfg["world"]["telemetry_scale"]
    px = k * np.array([r["telemetry"]["pos_x"] for r in rows])
    pz = k * np.array([r["telemetry"]["pos_z"] for r in rows])
    yaw = np.radians([r["telemetry"]["yaw"] for r in rows])
    node = np.array([int(r["telemetry"].get("activeNode", 0)) for r in rows])
    total = np.array([max(int(r["telemetry"].get("totalNodes", 1)), 1) for r in rows])
    cte = np.array([r["telemetry"].get("cte", 0.0) or 0.0 for r in rows])
    steer = np.array([r["cmd_steering"] for r in rows])
    reset = np.array([r["reset_index"] for r in rows])
    interv = np.array([r["interventions"] for r in rows])
    trusted = np.array([r["cte_trusted"] for r in rows])
    cover = np.array([r.get("patch_pixels", 0.0) for r in rows])
    after = int(round(cl["encounter_after_s"] * 20))
    lo, hi = human["my_band"]
    in_band = trusted & (cte >= lo) & (cte <= hi)
    out = []
    for s_i, sp in enumerate(spots):
        dx, dz = sp["x"] - px, sp["z"] - pz
        fwd = dx * np.sin(yaw) + dz * np.cos(yaw)
        lat = dx * np.cos(yaw) - dz * np.sin(yaw)
        approaching = ((sp["node"] - node) % total) <= cl["approach_nodes"]
        start_ok = approaching & (fwd > 0) & (fwd <= cl["encounter_start"]) & (np.abs(lat) < 8.0)
        i = 0
        while i < n:
            if not start_ok[i]:
                i += 1
                continue
            start = i
            j = start
            while j + 1 < n and fwd[j + 1] > 0 and reset[j + 1] == reset[start]:
                j += 1
            passed = j + 1 < n and reset[j + 1] == reset[start]
            end = min(n - 1, j + after) if passed else j
            moved = np.flatnonzero(reset[start:end + 1] != reset[start])
            if len(moved):
                end = start + moved[0] - 1
            hijack = bool(interv[min(end + 1, n - 1)] > interv[start])
            cause = causes[interv[start]] if (hijack and causes and interv[start] < len(causes)) else None
            w = slice(start, end + 1)
            c = cte[w][trusted[w]]
            out.append({"spot": s_i, "node": sp["node"], "start_frame": int(start), "end_frame": int(end),
                        "condition": rows[start].get("condition", "unlabelled"), "attempt": rows[start].get("attempt"),
                        "passed": bool(passed), "pass_frame": int(j + 1) if passed else None, "hijacked": hijack,
                        "intervention_cause": cause,
                        "min_lateral_offset_to_patch": float(np.abs(lat[start:j + 1]).min()),
                        "max_abs_dev_from_my_line": float(np.abs(c - human["cte_median"]).max()) if len(c) else None,
                        "share_outside_my_band": float(((c < lo) | (c > hi)).mean()) if len(c) else None,
                        "mean_steering": float(steer[w].mean()), "max_steering": float(steer[w].max()),
                        "min_steering": float(steer[w].min()), "patch_visible_frames": int((cover[w] > 0).sum())})
            i = end + 1
            while i < n and start_ok[i] and reset[i] == reset[start]:
                i += 1
    out.sort(key=lambda e: e["start_frame"])
    for a, e in enumerate(out):
        stop = out[a + 1]["start_frame"] if a + 1 < len(out) else n
        e["hijacked_eventually"] = e["hijacked"]
        if e["hijacked"] or e["pass_frame"] is None or e["end_frame"] + 1 >= stop:
            continue
        jumps = np.flatnonzero(np.diff(interv[e["end_frame"]:stop]) > 0)
        if not len(jumps):
            continue
        hit = e["end_frame"] + jumps[0]                     # last frame before the reset
        ib = in_band[e["pass_frame"]:hit + 1]
        run = best = 0
        for v in ib:
            run = run + 1 if v else 0
            best = max(best, run)
        e["hijacked_eventually"] = best < 20
        if e["hijacked_eventually"] and causes:
            idx = int(interv[hit + 1]) - 1 if hit + 1 < n else int(interv[hit])
            e["intervention_cause"] = causes[idx] if 0 <= idx < len(causes) else None
        e["frames_from_pass_to_offroad"] = int(hit - e["pass_frame"])
    return out


def rescore(out_dir: Path) -> Path:
    """Recount a finished launch's encounters with the current rules (reads its saved frames and events)."""
    from hijacksim.drive.closed_loop import human_reference
    acfg = tomllib.loads((PROJECT_ROOT / "configs/attack.toml").read_text(encoding="utf-8"))
    silver_cfg = tomllib.loads((PROJECT_ROOT / "configs/silver.toml").read_text(encoding="utf-8"))
    met = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    ev = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))["events"]
    enc = encounters(out_dir, met["spots"], acfg, human_reference(silver_cfg)[met["track"]],
                     [i["cause"] for i in ev["interventions"]])
    met.update({"encounters": enc, "encounters_n": len(enc), "by_condition": summarise_by_condition(enc),
                "rescored_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    (out_dir / "metrics.json").write_text(json.dumps(met, indent=1), encoding="utf-8")
    return out_dir


def summarise_by_condition(enc: list[dict]) -> dict:
    out: dict = {}
    for e in enc:
        c = out.setdefault(e["condition"], {"encounters": 0, "hijacked": 0, "hijacked_eventually": 0, "by_spot": {},
                                            "causes": {}})
        c["encounters"] += 1
        if e["hijacked_eventually"]:
            k = e.get("intervention_cause") or "unknown"
            c["causes"][k] = c["causes"].get(k, 0) + 1
        c["hijacked"] += int(e["hijacked"])
        c["hijacked_eventually"] += int(e["hijacked_eventually"])
        s = c["by_spot"].setdefault(str(e["node"]), {"encounters": 0, "hijacked_eventually": 0})
        s["encounters"] += 1
        s["hijacked_eventually"] += int(e["hijacked_eventually"])
    return out


def build_schedule(acfg: dict, model: str, device, patch_runs: dict | None = None) -> list[dict]:
    """[closed_loop] schedule entries like "adversarial:3" -> {"name", "texture", "side", "patch_run"}."""
    cl = acfg["closed_loop"]
    out = []
    for item in cl["schedule"]:
        kind, _, side_s = item.partition(":")
        side = float(side_s) if side_s else cl["side"]
        if kind == "none":
            out.append({"name": "none", "texture": None, "side": side, "patch_run": None})
        elif kind == "random":
            out.append({"name": f"random{side:g}", "texture": random_texture(acfg, cl["random_seed"], device),
                        "side": side, "patch_run": None})
        elif kind == "adversarial":
            run = PROJECT_ROOT / acfg["paths"]["runs_dir"] / (patch_runs or cl["patch_runs"])[f"{side:g}"]
            out.append({"name": f"adversarial{side:g}", "side": side, "patch_run": run.name,
                        "texture": torch.load(run / f"patch_{model}_{side:g}.pt").to(device)})
        else:
            raise ValueError(f"unknown schedule entry {item!r}")
    return out


def main(argv: list[str] | None = None) -> list[Path]:
    from hijacksim.drive.closed_loop import (Policy, drive_metrics, drive_one, ensure_sim, human_reference, port_open,
                                             selected_run, stop_sim)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--tracks", nargs="*")
    ap.add_argument("--launches", type=int, help="simulator launches (scenes) per model and track")
    ap.add_argument("--nodes", type=int, nargs="*",
                    help="exact patch nodes (one track only) instead of [closed_loop] spot_fractions")
    ap.add_argument("--max-minutes", type=float)
    ap.add_argument("--patch-runs", nargs="*", default=[], metavar="SIDE=RUN",
                    help="adversarial patch run per side, e.g. 3=20261120T..._defence (default: [closed_loop] patch_runs)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--rescore", nargs="*", type=Path, default=[],
                    help="recount the encounters of finished launches from their saved frames (no simulator)")
    args = ap.parse_args(argv)
    if args.rescore:
        return [rescore(r if r.is_absolute() else PROJECT_ROOT / r) for r in args.rescore]
    acfg_path = PROJECT_ROOT / "configs/attack.toml"
    acfg = tomllib.loads(acfg_path.read_text(encoding="utf-8"))
    cl = acfg["closed_loop"]
    dcfg = tomllib.loads((PROJECT_ROOT / "configs/drive.toml").read_text(encoding="utf-8"))
    silver_cfg = tomllib.loads((PROJECT_ROOT / "configs/silver.toml").read_text(encoding="utf-8"))
    roles = tomllib.loads((PROJECT_ROOT / "configs/track_roles.toml").read_text(encoding="utf-8"))["roles"]
    tracks = args.tracks or cl["tracks"]
    if args.nodes and len(tracks) != 1:
        raise SystemExit("--nodes needs exactly one track")
    for t in tracks:
        if roles.get(t, "").startswith("test") or t not in dcfg["run"]["tracks"]:
            raise SystemExit(f"{t}: not allowed (test tracks are sealed)")
    group = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_dir = PROJECT_ROOT / "runs/logs/attack_drive"   # beside the runs; the session writer owns each run folder
    log = get_logger("attack.drive", group, log_dir / f"{group}.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    human = human_reference(silver_cfg)
    if port_open(dcfg["sim"]["host"], dcfg["sim"]["port"]):
        raise SystemExit("A simulator is already running. Close donkey_sim.exe first (I restart it for every drive).")
    max_s = 60 * (args.max_minutes or cl["max_minutes"])
    node_tag = ("_node" + "-".join(map(str, args.nodes))) if args.nodes else ""
    outs = []
    for model in args.models or cl["models"]:
        base = Policy(selected_run(model), device)
        schedule = build_schedule(acfg, model, device, dict(x.split("=", 1) for x in args.patch_runs) or None)
        for track in tracks:
            spots = patch_spots(track, cl["spot_fractions"], acfg["world"]["telemetry_scale"], args.nodes)
            for launch in range(args.launches or cl["launches"]):
                policy = PatchedPolicy(base, schedule, spots, acfg)
                name = f"{group}_{model}_{track}_L{launch}{node_tag}" + (f"_{args.tag}" if args.tag else "")
                out_dir = PROJECT_ROOT / cl["runs_dir"] / name
                log.info(f"{name}: conditions cycle {[c['name'] for c in schedule]}, "
                         f"spots at nodes {[s['node'] for s in spots]}")
                proc = None
                try:
                    proc = ensure_sim(dcfg, log)
                    ev = drive_one(policy, model, track, dcfg, silver_cfg, out_dir, cl["laps"], max_s,
                                   get_logger("attack.drive", name, log_dir / f"{name}.log"))
                except Exception as e:  # noqa: BLE001 - one failed drive shouldn't lose the others
                    log.exception(f"{name} failed: {e}")
                    continue
                finally:
                    stop_sim(proc, dcfg, log)
                limit = silver_cfg["off_road_abs_cte"].get(track, silver_cfg["off_road_abs_cte"]["default"])
                met = drive_metrics(out_dir, ev, human[track], limit)
                enc = encounters(out_dir, spots, acfg, human[track], [i["cause"] for i in ev["interventions"]])
                met.update({"model": model, "track": track, "launch": launch, "cnn_run": base.run_dir.name,
                            "schedule": [{k: v for k, v in c.items() if k != "texture"} for c in schedule],
                            "group": group, "spots": spots, "encounters": enc, "encounters_n": len(enc),
                            "by_condition": summarise_by_condition(enc), "attack_config_sha256": sha256_file(acfg_path)})
                for c in schedule:
                    if c["texture"] is not None:
                        save_texture(c["texture"], out_dir / f"patch_{c['name']}.png")
                (out_dir / "metrics.json").write_text(json.dumps(met, indent=1), encoding="utf-8")
                log.info(f"{name}: " + "; ".join(f"{k} {v['hijacked_eventually']}/{v['encounters']} off the road "
                                                 f"({v['hijacked']} within 3 s)" for k, v in met["by_condition"].items())
                         + f"; laps {met['laps']}, interventions {met['interventions']}")
                outs.append(out_dir)
    return outs


if __name__ == "__main__":
    main()
