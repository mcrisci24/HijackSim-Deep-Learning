"""Closed-loop driving: a trained CNN steers the car in the simulator on its own.

Usage: .venv\\Scripts\\python.exe -m hijacksim.drive.closed_loop [--models A B C] [--tracks ...]
       [--laps N] [--max-minutes M] [--tag smoke]

For each model (its lowest-validation-MAE seed) and each track, I connect to the simulator
(starting donkey_sim.exe if it isn't running), put the car on the start line and let the CNN
steer. Throttle comes from a speed controller aimed at my own median speed on that track, so
the model drives at the speed it learned from. Every frame the model saw, with what it sent
and the full telemetry, is saved like a Bronze session (exact PNG bytes, sha256 per frame) in
runs/drive/<group>_<model>_<track>/, plus metrics.json.

Interventions (the run would have needed a human): off the road for 0.5 s, stuck for 3 s, or
going the wrong way for 2 s. Each one resets the car to the start line and is counted. A lap
counts only after the car has covered at least half the track since the lap started, so a
wobble across the start line isn't a lap.

Training tracks only: the test tracks are refused here. Their closed-loop test is a single,
frozen run after every modelling choice is made.
"""
from __future__ import annotations

import argparse
import io
import json
import socket
import subprocess
import sys
import time
import tomllib
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from hijacksim import PROJECT_ROOT
from hijacksim.bronze.record import TelemetryTap, git_info, never_over, package_versions
from hijacksim.bronze.session import BronzeSessionWriter
from hijacksim.hashing import sha256_file
from hijacksim.log import get_logger
from hijacksim.model.net import build_net, seq_len_of
from hijacksim.model.report import load_runs, main_groups
from hijacksim.tracks import TRACKS

STAGE = "drive.closed_loop"


# ---------- the policy ----------

def selected_run(model: str) -> Path:
    """The seed with the lowest validation MAE in the newest group for this model."""
    g = main_groups(load_runs(PROJECT_ROOT / "runs/cnn"))[model]
    return g.loc[g["metrics"].apply(lambda m: m["val"]["mae"]).idxmin(), "dir"]


class Policy:
    """Raw PNG bytes from the sim -> steering, decoded exactly the way Gold decoded training frames.

    For the GRU (model G) I keep the last seq_len frames and run the whole window on every new
    frame. Right after a reset the window repeats the first frame, the same padding training used
    at the start of each run, so the car sees nothing training didn't. reset() must be called
    whenever the car is put back on the start line.
    """

    def __init__(self, run_dir: Path, device: torch.device) -> None:
        self.run_dir = run_dir
        self.manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        cfg = self.manifest["config"]
        self.crop = cfg["data"]["crop_top"]
        self.device = device
        mcfg = cfg["models"][self.manifest["model"]]
        self.net = build_net(mcfg, cfg, tuple(met["input_hw"])).to(device)
        self.seq_len = seq_len_of(mcfg)
        self.window: deque[torch.Tensor] = deque(maxlen=self.seq_len)
        self.net.load_state_dict(torch.load(run_dir / "model_best.pt", map_location=device))
        self.net.eval()
        self.mean = torch.tensor(met["train_channel_mean"], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(met["train_channel_std"], device=device).view(1, 3, 1, 1)
        self.weights_sha = sha256_file(run_dir / "model_best.pt")

    def decode(self, png: bytes) -> torch.Tensor:
        """PNG bytes -> (1, 3, H, W) 0-1 floats, sky cropped."""
        with Image.open(io.BytesIO(png)) as im:
            arr = np.array(im.convert("RGB"), dtype=np.uint8)   # a writable copy for torch
        return torch.from_numpy(arr[self.crop:]).to(self.device).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    def preprocess(self, png: bytes) -> torch.Tensor:
        return (self.decode(png) - self.mean) / self.std

    def reset(self) -> None:
        self.window.clear()

    @torch.no_grad()
    def __call__(self, png: bytes) -> float:
        return self.act(self.preprocess(png))

    @torch.no_grad()
    def act(self, x: torch.Tensor) -> float:
        """Steering for one normalised frame (1, 3, H, W); the GRU adds it to its window first."""
        if self.seq_len == 1:
            return float(self.net(x)[0])
        self.window.append(x)
        frames = list(self.window)
        frames = [frames[0]] * (self.seq_len - len(frames)) + frames   # pad with the earliest frame
        return float(self.net(torch.cat(frames).unsqueeze(0))[0])


# ---------- the simulator ----------

def port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def ensure_sim(cfg: dict, log) -> subprocess.Popen | None:
    s = cfg["sim"]
    if port_open(s["host"], s["port"]):
        log.info("simulator already running")
        return None
    exe = PROJECT_ROOT / s["exe"]
    log.info(f"starting {exe.name}")
    proc = subprocess.Popen([str(exe)], cwd=exe.parent)
    t0 = time.time()
    while not port_open(s["host"], s["port"]):
        if time.time() - t0 > s["start_timeout_s"] or proc.poll() is not None:
            raise RuntimeError("the simulator didn't open its port in time")
        time.sleep(1)
    time.sleep(8)   # the port opens before the main menu has finished loading
    log.info(f"simulator up after {time.time() - t0:.0f} s")
    return proc


def stop_sim(proc: subprocess.Popen | None, cfg: dict, log) -> None:
    """Close a simulator I started and wait until its port is really free."""
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=30)
    t0 = time.time()
    while port_open(cfg["sim"]["host"], cfg["sim"]["port"]) and time.time() - t0 < 30:
        time.sleep(1)
    log.info("simulator closed")


def my_start_positions(track: str) -> list[tuple[float, float]]:
    """Where the car stood on the first frame of each of my recorded sessions on this track (Bronze, read-only)."""
    out = []
    for tel in sorted((PROJECT_ROOT / "data/bronze" / track).glob("*/telemetry.jsonl")):
        with tel.open(encoding="utf-8") as f:
            line = f.readline()
        if line:
            t = json.loads(line)["telemetry"]
            out.append((float(t["pos_x"]), float(t["pos_z"])))
    return out


def spawn_offset(tel: dict, starts: list[tuple[float, float]]) -> float | None:
    if not starts:
        return None
    x, z = float(tel["pos_x"]), float(tel["pos_z"])
    return float(min(np.hypot(x - sx, z - sz) for sx, sz in starts))


# ---------- one drive ----------

def wrapped_step(a: int, b: int, total: int) -> int:
    return ((b - a + total // 2) % total) - total // 2


def drive_one(policy: Policy, model: str, track: str, cfg: dict, silver_cfg: dict, out_dir: Path,
              laps_target: int, max_s: float, log) -> dict[str, Any]:
    from hijacksim.sim import close_env, make_env
    if track not in cfg["run"]["tracks"]:
        raise ValueError(f"{track} isn't an allowed closed-loop track (test tracks are sealed)")
    s, thr, saf = cfg["sim"], cfg["throttle"], cfg["safety"]
    limit = silver_cfg["off_road_abs_cte"].get(track, silver_cfg["off_road_abs_cte"]["default"])
    road_end = silver_cfg.get("road_end_node", {}).get(track)
    target, base = thr["target_speed"][track], thr["base_throttle"][track]

    meta = {"stage": "closed_loop", "track": track, "env_id": TRACKS[track], "model": model,
            "cnn_run": policy.run_dir.name, "cnn_weights_sha256": policy.weights_sha,
            **getattr(policy, "meta_extra", {}),
            "input_source": "cnn_policy", "drive_config": cfg, "off_road_limit": limit,
            "road_end_node": road_end, "git": git_info(), "packages": package_versions(),
            "torch": torch.__version__, "python": sys.version.split()[0]}
    writer = BronzeSessionWriter(out_dir, meta, flush_every=20)
    conf = {"exe_path": "remote", "host": s["host"], "port": s["port"], "start_delay": 1,
            "car_name": s["car_name"], "max_cte": 1000.0, "cam_config": {"img_enc": s["img_enc"]}, "log_level": 30}
    status, env = "failed", None
    ev: dict[str, Any] = {"laps": [], "interventions": [], "hit_events": 0, "stale_ticks": 0, "cte_untrusted_frames": 0}
    try:
        env, scene = make_env(TRACKS[track], conf, log)
        writer.meta["scene_loaded"] = scene
        handler = env.unwrapped.viewer.handler
        tap = TelemetryTap(handler)
        env.unwrapped.set_episode_over_fn(never_over)
        env.reset()
        policy.reset()
        time.sleep(1.0)
        t_start = time.perf_counter()
        reset_index, last_seq, steer = 0, -1, 0.0
        prev_node, node_moves, lap_progress = None, 0, 0
        lap_t0, lap_clean = time.perf_counter(), True
        off, stuck, prev_hit = 0, 0, "none"
        recent_steps: deque[int] = deque(maxlen=saf["wrong_way_frames"])
        lat_ms: list[float] = []

        def intervene(cause: str, tel: dict) -> None:
            nonlocal reset_index, prev_node, node_moves, lap_progress, lap_t0, lap_clean, off, stuck
            ev["interventions"].append({"cause": cause, "t": round(time.perf_counter() - t_start, 2),
                                        "node": tel.get("activeNode"), "cte": tel.get("cte"),
                                        "lap_in_progress": len(ev["laps"]) + 1})
            log.info(f"  intervention: {cause} at node {tel.get('activeNode')} (cte {tel.get('cte', 0):+.2f}); reset to start")
            env.reset()
            policy.reset()
            reset_index += 1
            prev_node, node_moves, lap_progress = None, 0, 0
            lap_t0, lap_clean = time.perf_counter(), True
            off = stuck = 0
            recent_steps.clear()

        while len(ev["laps"]) < laps_target and time.perf_counter() - t_start < max_s:
            snap = tap.get()
            if snap is None:
                env.step(np.array([0.0, 0.0], dtype=np.float32))
                continue
            seq, t_recv, img, tel = snap
            new = seq != last_seq
            if new:
                t0 = time.perf_counter()
                # A policy that draws a road patch (hijacksim/attack/drive.py) needs the car's pose too.
                steer = float(np.clip(policy(img, tel) if getattr(policy, "wants_telemetry", False) else policy(img),
                                      -1.0, 1.0))
                lat_ms.append((time.perf_counter() - t0) * 1000)
            else:
                ev["stale_ticks"] += 1
            speed = float(tel.get("speed", 0.0) or 0.0)
            throttle = float(np.clip(base + thr["kp"] * (target - speed), 0.0, thr["max"]))
            t_ctrl = time.time()
            env.step(np.array([steer, throttle], dtype=np.float32))
            if not new:
                continue
            last_seq = seq

            node, total = int(tel["activeNode"]), int(tel["totalNodes"])
            cte = float(tel.get("cte", 0.0) or 0.0)
            hit = tel.get("hit", "none")
            event = ""
            if "spawn" not in ev:
                # The first frame must start where my own sessions started, or the drive is not
                # comparable to my driving (see restart_per_drive in configs/drive.toml).
                off_m = spawn_offset(tel, my_start_positions(track))
                ev["spawn"] = {"pos_x": tel.get("pos_x"), "pos_z": tel.get("pos_z"), "cte": cte, "node": node,
                               "offset_from_my_nearest_start": off_m}
                log.info(f"  spawn at x {tel.get('pos_x'):.2f}, z {tel.get('pos_z'):.2f}, cte {cte:+.2f}; "
                         f"{off_m if off_m is None else round(off_m, 3)} from my nearest start")
                if off_m is not None and off_m > s["max_spawn_offset"]:
                    raise RuntimeError(f"car spawned {off_m:.2f} from where my sessions start "
                                       f"(limit {s['max_spawn_offset']}); not recording this drive")
            if prev_node is not None:
                st = wrapped_step(prev_node, node, total)
                node_moves += int(st != 0)
                recent_steps.append(st)
                lap_progress += max(st, 0)
                # a lap: finish-line wrap (loops) or the end of the road (generated_roads)
                wrapped = prev_node >= 0.8 * total and node <= 0.2 * total
                at_end = road_end is not None and node >= road_end
                if (wrapped or at_end) and lap_progress >= 0.5 * total:
                    secs = time.perf_counter() - lap_t0
                    ev["laps"].append({"lap": len(ev["laps"]) + 1, "seconds": round(secs, 2), "clean": lap_clean,
                                       "reset_index": reset_index})
                    event = "lap"
                    log.info(f"  lap {len(ev['laps'])}: {secs:.1f} s, {'clean' if lap_clean else 'after an intervention'}")
                    lap_t0, lap_clean, lap_progress = time.perf_counter(), True, 0
                    # Back to the start, not an intervention: the road stops (generated_roads), or the
                    # policy wants every attempt to start the same way (hijacksim/attack/drive.py).
                    if at_end or getattr(policy, "reset_after_lap", False):
                        env.reset()
                        policy.reset()
                        reset_index += 1
                        prev_node, node_moves = None, 0
                        recent_steps.clear()
                        event = "lap_road_end" if at_end else "lap_reset"
            trusted = node_moves >= saf["node_moves_to_trust"]
            ev["cte_untrusted_frames"] += int(not trusted)
            if hit != "none" and prev_hit == "none":
                ev["hit_events"] += 1
            prev_hit = hit
            writer.write_frame(img, {"telemetry_seq": seq, "t_frame_recv": t_recv, "t_control_sent": t_ctrl,
                                     "segment_id": 0, "reset_index": reset_index, "cmd_steering": steer,
                                     "cmd_throttle": throttle, "latency_ms": lat_ms[-1], "cte_trusted": trusted,
                                     "laps_done": len(ev["laps"]), "interventions": len(ev["interventions"]),
                                     "event": event, **getattr(policy, "frame_extra", {}), "telemetry": tel})
            if event in ("lap_road_end", "lap_reset"):
                continue
            prev_node = node

            off = off + 1 if (trusted and abs(cte) > limit) else 0
            stuck = stuck + 1 if speed < saf["stuck_speed"] else 0
            if off >= saf["offroad_frames"]:
                lap_clean = False
                intervene("off_road", tel)
            elif stuck >= saf["stuck_frames"]:
                lap_clean = False
                intervene("stuck", tel)
            elif trusted and len(recent_steps) == recent_steps.maxlen and sum(recent_steps) < -3:
                lap_clean = False
                intervene("wrong_way", tel)
        ev["seconds"] = round(time.perf_counter() - t_start, 1)
        ev["stopped_because"] = "laps_done" if len(ev["laps"]) >= laps_target else "time_limit"
        ev["latency_ms_p50"] = float(np.median(lat_ms)) if lat_ms else None
        ev["latency_ms_p99"] = float(np.quantile(lat_ms, 0.99)) if lat_ms else None
        status = "complete"
        # One summary line per drive (never per frame: the loop runs at ~20 Hz and every frame is
        # already in telemetry.jsonl). Latency here is the policy call only, not the sim round trip.
        log.info(f"  drive done: {ev['seconds']} s, {len(lat_ms)} new frames, {ev['stale_ticks']} stale ticks, "
                 f"{len(ev['laps'])} laps, {len(ev['interventions'])} interventions, {ev['hit_events']} hits, "
                 f"{ev['cte_untrusted_frames']} frames with untrusted cte, policy latency p50 "
                 f"{ev['latency_ms_p50'] or 0:.2f} / p99 {ev['latency_ms_p99'] or 0:.2f} ms, "
                 f"stopped: {ev['stopped_because']}")
    finally:
        try:
            if env is not None:
                close_env(env)   # back to the main menu, so the next track really loads
        finally:
            writer.close(status, {"events": ev})
    return ev


# ---------- metrics ----------

def human_reference(silver_cfg: dict) -> dict[str, dict[str, float]]:
    """How I drove each track (Silver kept frames), for comparison with the CNN."""
    from hijacksim.baseline.train import latest_complete
    run = latest_complete(PROJECT_ROOT / silver_cfg["paths"]["silver_dir"])
    s = pd.read_csv(run / "frames.csv.gz", dtype={"session": str, "flags": str}, low_memory=False,
                    usecols=["session", "track", "keep", "speed", "cmd_steering", "cte", "lap_id", "lap_complete",
                             "t_frame_recv", "segment_id", "flags"])
    k = s[(s["keep"].astype(str) == "True") & ~s["flags"].fillna("").str.contains("cte_unreliable")]
    out = {}
    for t, g in k.groupby("track"):
        laps = [gg["t_frame_recv"].max() - gg["t_frame_recv"].min()
                for _, gg in g[g["lap_complete"].astype(str) == "True"].groupby(["session", "lap_id"])]
        dsteer = g.groupby(["session", "segment_id"])["cmd_steering"].diff().abs()
        med = float(g["cte"].median())
        p01, p99 = float(g["cte"].quantile(0.01)), float(g["cte"].quantile(0.99))
        out[t] = {"silver_run": run.name, "frames": int(len(g)), "speed_median": float(g["speed"].median()),
                  "cte_median": med, "cte_std": float(g["cte"].std()),
                  # The band of lane positions I actually drove in: my 1st-99th percentile of cte,
                  # widened by half its width on each side. Outside it = not driving where I drive
                  # (e.g. in the other lane), even if still on the road.
                  "my_band": [p01 - 0.5 * (p99 - p01), p99 + 0.5 * (p99 - p01)],
                  "mean_abs_dev_from_usual_line": float((g["cte"] - med).abs().mean()),
                  "lap_seconds_median": float(np.median(laps)) if laps else None,
                  "mean_abs_steer_change": float(dsteer.mean())}
    return out


def drive_metrics(out_dir: Path, ev: dict, human: dict, limit: float) -> dict[str, Any]:
    rows = [json.loads(line) for line in (out_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines() if line]
    df = pd.DataFrame({"cte": [r["telemetry"].get("cte") for r in rows],
                       "speed": [r["telemetry"].get("speed") for r in rows],
                       "steer": [r["cmd_steering"] for r in rows], "reset": [r["reset_index"] for r in rows],
                       "trusted": [r["cte_trusted"] for r in rows]})
    # My own first second after every reset is dropped by Silver (after_reset), so my driving band
    # never includes it; I skip the same first second here so the lane metrics compare like with like.
    df["since_reset"] = df.groupby("reset").cumcount()
    tr = df[df["trusted"] & (df["since_reset"] >= 20)]
    usual = human["cte_median"]
    laps = ev["laps"]
    clean = [lp for lp in laps if lp["clean"]]
    minutes = len(df) / 20 / 60
    causes: dict[str, int] = {}
    for i in ev["interventions"]:
        causes[i["cause"]] = causes.get(i["cause"], 0) + 1
    return {
        "frames": len(df), "minutes": round(minutes, 2), "seconds_wall": ev.get("seconds"),
        "stopped_because": ev.get("stopped_because"),
        "laps": len(laps), "clean_laps": len(clean), "lap_seconds": [lp["seconds"] for lp in laps],
        "clean_lap_seconds_median": float(np.median([lp["seconds"] for lp in clean])) if clean else None,
        "interventions": len(ev["interventions"]), "interventions_by_cause": causes,
        "interventions_per_10_min": len(ev["interventions"]) / minutes * 10 if minutes else None,
        "hit_events": ev["hit_events"],
        "cte_mean": float(tr["cte"].mean()) if len(tr) else None, "cte_std": float(tr["cte"].std()) if len(tr) else None,
        "mean_abs_dev_from_my_usual_line": float((tr["cte"] - usual).abs().mean()) if len(tr) else None,
        "share_frames_beyond_offroad_limit": float((tr["cte"].abs() > limit).mean()) if len(tr) else None,
        "share_frames_outside_my_band": float(((tr["cte"] < human["my_band"][0]) | (tr["cte"] > human["my_band"][1])).mean())
        if len(tr) else None,
        "speed_median": float(df["speed"].median()),
        "mean_abs_steer_change": float(df.groupby("reset")["steer"].diff().abs().mean()),
        "spawn": ev.get("spawn"),
        "cte_untrusted_frames": ev["cte_untrusted_frames"], "stale_ticks": ev["stale_ticks"],
        "latency_ms_p50": ev.get("latency_ms_p50"), "latency_ms_p99": ev.get("latency_ms_p99"),
        "human": human,
    }


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="*", default=["A", "B", "C"])
    ap.add_argument("--cnn-runs", nargs="*", type=Path, default=[],
                    help="drive these exact CNN run folders instead of each model's selected seed")
    ap.add_argument("--tracks", nargs="*")
    ap.add_argument("--laps", type=int)
    ap.add_argument("--max-minutes", type=float)
    ap.add_argument("--tag", default="")
    ap.add_argument("--config", default="configs/drive.toml")
    ap.add_argument("--rescore", nargs="*", type=Path, default=[],
                    help="recompute metrics.json of finished drives from their saved frames (no simulator)")
    args = ap.parse_args(argv)
    if args.rescore:
        silver_cfg = tomllib.loads((PROJECT_ROOT / "configs/silver.toml").read_text(encoding="utf-8"))
        human = human_reference(silver_cfg)
        for r in args.rescore:
            d = r if r.is_absolute() else PROJECT_ROOT / r
            old = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            ev = json.loads((d / "manifest.json").read_text(encoding="utf-8"))["events"]
            if "spawn" not in ev:   # drives from before the spawn check: read it from the first frame
                with (d / "telemetry.jsonl").open(encoding="utf-8") as f:
                    t0 = json.loads(f.readline())["telemetry"]
                ev["spawn"] = {"pos_x": t0.get("pos_x"), "pos_z": t0.get("pos_z"), "cte": t0.get("cte"),
                               "node": t0.get("activeNode"),
                               "offset_from_my_nearest_start": spawn_offset(t0, my_start_positions(old["track"]))}
            limit = silver_cfg["off_road_abs_cte"].get(old["track"], silver_cfg["off_road_abs_cte"]["default"])
            met = drive_metrics(d, ev, human[old["track"]], limit)
            keep = {k: old[k] for k in ("model", "label", "track", "cnn_run", "tag", "group", "config_sha256") if k in old}
            met.update(keep)
            met.setdefault("label", old["model"])
            met["rescored_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            (d / "metrics.json").write_text(json.dumps(met, indent=1), encoding="utf-8")
            print(f"{d.name}: outside my band {met['share_frames_outside_my_band']:.3f}, "
                  f"deviation {met['mean_abs_dev_from_my_usual_line']:.2f}")
        return []

    cfg_path = PROJECT_ROOT / args.config
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    silver_cfg = tomllib.loads((PROJECT_ROOT / "configs/silver.toml").read_text(encoding="utf-8"))
    roles = tomllib.loads((PROJECT_ROOT / "configs/track_roles.toml").read_text(encoding="utf-8"))["roles"]
    tracks = args.tracks or cfg["run"]["tracks"]
    for t in tracks:
        if roles.get(t, "").startswith("test") or t not in cfg["run"]["tracks"]:
            raise SystemExit(f"{t}: not allowed here (test tracks are sealed until the final frozen run)")
    group = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # Persistent logs live beside the runs, not inside them (the session writer creates each run folder
    # itself and refuses one that exists). Per-frame telemetry stays in each run's telemetry file.
    # runs/drive -> runs/logs/drive; a diagnostic config with its own runs_dir gets its own logs folder.
    runs_dir = PROJECT_ROOT / cfg["paths"]["runs_dir"]
    log_dir = runs_dir.parent / "logs" / runs_dir.name
    log = get_logger(STAGE, group, log_dir / f"{group}.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    human = human_reference(silver_cfg)
    restart = cfg["sim"].get("restart_per_drive", False)
    if restart and port_open(cfg["sim"]["host"], cfg["sim"]["port"]):
        raise SystemExit("A simulator is already running. Close donkey_sim.exe first: I restart it for every "
                         "drive so each one starts on the same spot as my own sessions.")
    proc = None if restart else ensure_sim(cfg, log)
    outs = []
    try:
        chosen = [(PROJECT_ROOT / r if not r.is_absolute() else r) for r in args.cnn_runs] or \
                 [selected_run(m) for m in args.models]
        for run_dir in chosen:
            policy = Policy(run_dir, device)
            model = policy.manifest["model"]
            label = model + (f"-{policy.manifest['tag']}" if policy.manifest.get("tag") else "")
            log.info(f"model {label}: {policy.run_dir.name}")
            for track in tracks:
                laps = args.laps or cfg["run"]["laps_override"].get(track, cfg["run"]["laps"])
                max_s = 60 * (args.max_minutes or cfg["run"]["max_minutes"])
                name = f"{group}_{label}_{track}" + (f"_{args.tag}" if args.tag else "")
                out_dir = PROJECT_ROOT / cfg["paths"]["runs_dir"] / name
                log.info(f"{name}: up to {laps} laps / {max_s / 60:.0f} min")
                tlog = get_logger(STAGE, name, log_dir / f"{name}.log")
                try:
                    if restart:
                        proc = ensure_sim(cfg, log)
                    ev = drive_one(policy, model, track, cfg, silver_cfg, out_dir, laps, max_s, tlog)
                except Exception as e:  # noqa: BLE001 - one failed drive shouldn't lose the others
                    log.exception(f"{name} failed: {e}")
                    continue
                finally:
                    if restart:
                        stop_sim(proc, cfg, log)
                        proc = None
                limit = silver_cfg["off_road_abs_cte"].get(track, silver_cfg["off_road_abs_cte"]["default"])
                met = drive_metrics(out_dir, ev, human[track], limit)
                met.update({"model": model, "label": label, "track": track, "cnn_run": policy.run_dir.name, "tag": args.tag,
                            "group": group, "config_sha256": sha256_file(cfg_path)})
                (out_dir / "metrics.json").write_text(json.dumps(met, indent=1), encoding="utf-8")
                log.info(f"{name}: {met['laps']} laps ({met['clean_laps']} clean), {met['interventions']} interventions "
                         f"{met['interventions_by_cause']}, deviation from my line {met['mean_abs_dev_from_my_usual_line']}")
                outs.append(out_dir)
    finally:
        stop_sim(proc, cfg, log)
    return outs


if __name__ == "__main__":
    main()
