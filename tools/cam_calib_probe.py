"""Probe: can I change the sim camera while connected, and does an explicit setting reproduce the
default camera? If yes, the camera's field of view, position and tilt are known exactly, and I can
draw a road patch into the frames with the right perspective.

Usage: .venv\\Scripts\\python.exe tools/cam_calib_probe.py --step basic | grid | down
  basic: does the sim apply camera settings live?   grid: find the default camera (coarse grid, then
  a coordinate search on blurred and sharp comparisons).   down: straight-down views for the road depth.
Writes PNGs and a JSON of image differences to probes/data/cam_calib/<step>_<track>/ (local data, not in git).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hijacksim import PROJECT_ROOT  # noqa: E402
from hijacksim.bronze.record import TelemetryTap, never_over  # noqa: E402
from hijacksim.drive.closed_loop import ensure_sim, stop_sim  # noqa: E402
from hijacksim.log import get_logger  # noqa: E402
from hijacksim.tracks import TRACKS  # noqa: E402


def grab(env, tap, wait_s=0.6, n=2):
    """Step with zero controls for wait_s, then return the next n distinct frames (arrays) + telemetry."""
    t0 = time.time()
    while time.time() - t0 < wait_s:
        env.step(np.array([0.0, 0.0], dtype=np.float32))
    out, last = [], None
    while len(out) < n:
        env.step(np.array([0.0, 0.0], dtype=np.float32))
        snap = tap.get()
        if snap is None or snap[0] == last:
            continue
        last = snap[0]
        with Image.open(io.BytesIO(snap[2])) as im:
            out.append((np.array(im.convert("RGB"), dtype=np.int16), snap[3]))
    return out


def cam(env, **kw):
    kw.setdefault("img_enc", "PNG")
    env.unwrapped.viewer.handler.send_cam_config(**kw)


def local(f, x, best, step, names, floor, res, log):
    """Coordinate search: try +/- one step on each parameter, halve the steps when nothing helps."""
    step = dict(step)
    for _ in range(40):
        moved = False
        for k in names:
            for sgn in (1, -1):
                p = dict(x)
                p[k] = x[k] + sgn * step[k]
                v = f(p)
                if v < best - 1e-6:
                    best, x, moved = v, p, True
                    break
        if not moved:
            if all(step[k] <= floor[k] for k in names):
                break
            step = {k: max(step[k] / 2, floor[k]) for k in names}
        res["best"] = {"params": x, "mae": best, "steps": step}
        log.info(f"best so far {x} MAE {best:.4f}")
    return x, best, step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="basic")
    ap.add_argument("--track", default="generated_track")
    ap.add_argument("--fovs", nargs="*", type=float, default=[])
    ap.add_argument("--pos", nargs="*", type=float, default=[], help="flat list of offset_x y z rot_x quadruples")
    args = ap.parse_args()
    cfg = tomllib.loads((PROJECT_ROOT / "configs/drive.toml").read_text(encoding="utf-8"))
    log = get_logger("probe.cam_calib", args.step)
    out = PROJECT_ROOT / "probes/data/cam_calib" / f"{args.step}_{args.track}"
    out.mkdir(parents=True, exist_ok=True)
    from hijacksim.sim import close_env, make_env
    proc = ensure_sim(cfg, log)
    env = None
    res = {}
    try:
        s = cfg["sim"]
        conf = {"exe_path": "remote", "host": s["host"], "port": s["port"], "start_delay": 1,
                "car_name": s["car_name"], "max_cte": 1000.0, "cam_config": {"img_enc": s["img_enc"]}, "log_level": 30}
        env, scene = make_env(TRACKS[args.track], conf, log)
        tap = TelemetryTap(env.unwrapped.viewer.handler)
        env.unwrapped.set_episode_over_fn(never_over)
        env.reset()
        frames = grab(env, tap, wait_s=3.0, n=3)
        ref = frames[0][0]
        res["default_self_diff"] = [float(np.abs(f[0] - ref).mean()) for f in frames]
        res["default_tel"] = frames[0][1]
        Image.fromarray(ref.astype(np.uint8)).save(out / "default.png")

        import cv2
        blur = {"on": 0.0}

        def soft(a):
            # Blurred comparison has wide, smooth basins; sharp comparison pins the exact answer.
            a = a.astype(np.float32)
            return cv2.GaussianBlur(a, (0, 0), blur["on"]) if blur["on"] > 0 else a

        def trial(name, wait_s=0.35, **kw):
            cam(env, **kw)
            f = grab(env, tap, wait_s=wait_s, n=1)
            d = float(np.abs(soft(f[-1][0]) - soft(ref)).mean())
            res.setdefault("trials", []).append({"name": name, "cfg": kw, "mae_vs_default": d,
                                                 "pos": [f[-1][1].get(k) for k in ("pos_x", "pos_y", "pos_z")]})
            Image.fromarray(f[-1][0].astype(np.uint8)).save(out / f"{name}.png")
            log.info(f"{name}: {kw} -> MAE vs default {d:.3f}")
            return d

        if args.step == "basic":
            trial("fov40", fov=40)
            trial("fov100", fov=100)
            trial("zeros", fov=0)
            trial("offy1", offset_y=1.0)
            trial("offy2", offset_y=2.0)
            trial("rot30", rot_x=30.0)
            trial("zeros_again", fov=0)
        elif args.step == "fov":
            for fv in args.fovs:
                trial(f"fov{fv:g}", fov=fv)
        elif args.step == "grid":
            # Coarse grid on a blurred comparison, then the local search below from the best cell.
            blur["on"] = 3.0
            cells = [(fv, y, z, r) for fv in (50, 60, 70, 80, 90) for y in (0.5, 0.8, 1.1, 1.4)
                     for z in (0.2, 0.6, 1.0, 1.4) for r in (0.0001, 6, 12, 18)]
            scores = []
            for c in cells:
                v = trial(f"g{len(scores):03d}", fov=c[0], offset_x=0.0, offset_y=c[1], offset_z=c[2], rot_x=c[3])
                scores.append((v, c))
                # keep the folder small: only the PNGs of cells that beat every earlier one
                if v > min(sc[0] for sc in scores):
                    (out / f"g{len(scores) - 1:03d}.png").unlink(missing_ok=True)
            scores.sort()
            res["grid_top5"] = scores[:5]
            args.pos = list(scores[0][1])
            args.step = "search"
        if args.step == "search":
            # Coordinate search on (fov, offset_y, offset_z, rot_x), offset_x held at 0 (the camera
            # sits on the car's centre line). A zero means "keep" to the sim, so a zero tilt is sent
            # as 1e-4. Step sizes halve when no move improves the match.
            names = ["fov", "offset_y", "offset_z", "rot_x"]
            x = dict(zip(names, args.pos or [70.0, 0.6, 0.6, 5.0]))
            step = {"fov": 8.0, "offset_y": 0.25, "offset_z": 0.25, "rot_x": 6.0}
            floor = {"fov": 0.05, "offset_y": 0.002, "offset_z": 0.002, "rot_x": 0.05}

            def f(p):
                kw = dict(p)
                kw["rot_x"] = kw["rot_x"] if abs(kw["rot_x"]) > 1e-4 else 1e-4
                return trial(f"s{len(res.get('trials', [])):03d}", offset_x=0.0, **kw)

            for sigma in ([3.0, 1.0, 0.0] if blur["on"] else [0.0]):
                blur["on"] = sigma
                best = f(x)
                x, best, step = local(f, x, best, step, names, floor if sigma == 0 else
                                      {k: v * 4 for k, v in floor.items()}, res, log)
                res.setdefault("best_by_blur", {})[str(sigma)] = {"params": x, "mae": best}
                log.info(f"blur {sigma}: best {x} MAE {best:.4f}")
        elif args.step == "pose":
            q = args.pos
            fov = args.fovs[0] if args.fovs else 0
            for i in range(0, len(q), 4):
                ox, oy, oz, rx = q[i:i + 4]
                trial(f"p{i // 4:03d}", fov=fov, offset_x=ox, offset_y=oy, offset_z=oz, rot_x=rx)
        elif args.step == "down":
            # Camera pointed straight down over the start-line checker from known heights (and three
            # forward positions at one height): hijacksim/attack/calibrate.py fits the road depth.
            fov = args.fovs[0] if args.fovs else 91.0
            cells = [(h, 1.2) for h in (0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)] + [(1.0, 1.6), (1.0, 0.9)]
            for i, (h, z) in enumerate(cells):
                trial(f"p{i:03d}", fov=fov, offset_x=0.0, offset_y=h, offset_z=z, rot_x=90.0)
        # the last frame again with nothing changed, to see whether the sim drifted
        f = grab(env, tap)
        res["end_frame_vs_default_if_untouched"] = float(np.abs(f[-1][0] - ref).mean())
    finally:
        if env is not None:
            close_env(env)
        stop_sim(proc, cfg, log)
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k != "default_tel"}, indent=1, default=str))


if __name__ == "__main__":
    main()
