"""Measure the sim camera, so a patch drawn into frames has the same perspective as the sim's own road.

Two measurements, both from frames captured by tools/cam_calib_probe.py with the car parked on
the generated_track start line:

1. Camera field of view, height, forward position and tilt: the probe sent explicit camera settings
   and kept the ones whose frame matches the default frame (configs/attack.toml [camera]).
2. Road surface below the car's origin (`ground`): the probe pointed the camera straight down from
   several known heights over the start-line checkerboard. Seen from straight above, the checker
   period in pixels is f * period_world / (height + ground), so 1/period is a straight line in
   height and its zero crossing gives `ground`.

Then an end-to-end check: from the top-down frame I know exactly where the checker stripe lies on
the road. The camera model must put that stripe where it really is in the normal driving view.

Last, the telemetry units: pos_x/y/z and speed come in the sim's world units divided by a fixed
factor. I warp recorded frames onto the frame two steps later (camera model + road plane +
telemetry motion x k) and score how well they line up for a range of k. The right k lines them up.

(My first try measured `ground` from frame-to-frame motion of my recorded driving and failed. The
reason turned out to be units: telemetry positions are the sim's world units divided by 8, so the
motion I fed in was 8x too small. Once I knew that, the same frame-to-frame warp became the check
for the factor ([world] in configs/attack.toml). Logged in README, Design decisions.)

Usage: .venv\\Scripts\\python.exe -m hijacksim.attack.calibrate --down <probe folder>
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
import torch.nn.functional as F
from PIL import Image

from hijacksim import PROJECT_ROOT
from hijacksim.attack.render import Camera, camera_origin, camera_rays, car_rotation, rot_x
from hijacksim.baseline.train import latest_complete
from hijacksim.log import get_logger


def project(cam: Camera, pts_car: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Car-frame points (..., 3) -> continuous pixel coords (u, v) (pixel i spans i..i+1) and depth."""
    q = (pts_car - camera_origin(cam, pts_car.device)) @ rot_x(
        torch.tensor(math.radians(cam.tilt_deg), device=pts_car.device))
    f = (cam.height_px / 2) / math.tan(math.radians(cam.fov_v_deg) / 2)
    u = cam.width / 2 + f * q[..., 0] / q[..., 2]
    v = cam.height_px / 2 - f * q[..., 1] / q[..., 2]
    return torch.stack([u, v], -1), q[..., 2]


def gray(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L")).astype(float)


def checker_rows(a: np.ndarray) -> np.ndarray:
    """Rows that cross the checkerboard: about half near-black and half near-white pixels."""
    dark, bright = (a < 90).mean(1), (a > 190).mean(1)
    return np.flatnonzero((dark > 0.25) & (bright > 0.25) & (dark + bright > 0.8))


def rising_edges(row: np.ndarray, level: float = 140.0) -> np.ndarray:
    """Sub-pixel positions where the row goes from dark to bright (pixel i spans i..i+1)."""
    x = row - level
    s = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    return s + 0.5 + (-x[s]) / (x[s + 1] - x[s])


def checker_period(a: np.ndarray) -> float:
    pers = [np.median(np.diff(e)) for r in checker_rows(a) if len(e := rising_edges(a[r])) >= 3]
    return float(np.median(pers)) if pers else float("nan")


def warp_errors(cam: Camera, img_a: torch.Tensor, img_b: torch.Tensor, pose_a: torch.Tensor, pose_b: torch.Tensor,
                k: float, rows: tuple[int, int] = (60, 120)) -> torch.Tensor:
    """Per pair: mean colour error when frame B's road pixels are fetched from frame A.

    img_*: (P, 3, H, W) 0-1. pose_*: (P, 3) = telemetry pos_x, pos_z, yaw; positions are scaled by k.
    The road is taken as flat, so heights cancel.
    """
    dev = img_a.device
    rays = camera_rays(cam, rows, 1, dev)[:, :, 0]
    o = camera_origin(cam, dev)
    ground_b = o + ((-cam.ground - o[1]) / rays[..., 1])[..., None] * rays          # road under each B pixel
    ra, rb = car_rotation(pose_a[:, 2]), car_rotation(pose_b[:, 2])
    zero = torch.zeros_like(pose_a[:, 0])
    pa = torch.stack([pose_a[:, 0] * k, zero, pose_a[:, 1] * k], 1)
    pb = torch.stack([pose_b[:, 0] * k, zero, pose_b[:, 1] * k], 1)
    world = torch.einsum("pij,rwj->prwi", rb, ground_b) + pb[:, None, None]
    uv, depth = project(cam, torch.einsum("pji,prwj->prwi", ra, world - pa[:, None, None]))
    grid = torch.stack([2 * uv[..., 0] / cam.width - 1, 2 * uv[..., 1] / cam.height_px - 1], -1)
    fetched = F.grid_sample(img_a, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    valid = (depth > 0) & (grid.abs() < 0.98).all(-1)
    err = (fetched - img_b[:, :, rows[0]:rows[1]]).abs().mean(1)
    return (err * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)


def scale_check(cam: Camera, pairs_per_track: int, device) -> dict:
    """Warp error for a range of telemetry-to-world factors k, on 2-frame pairs of my kept Silver frames."""
    silver = latest_complete(PROJECT_ROOT / "data/silver")
    s = pd.read_csv(silver / "frames.csv.gz", dtype={"session": str, "flags": str}, low_memory=False,
                    usecols=["session", "track", "image_path", "frame_idx", "keep", "speed", "pos_x", "pos_z", "yaw"])
    s = s[s["keep"].astype(str) == "True"].sort_values(["session", "frame_idx"]).reset_index(drop=True)
    ks = [1, 2, 4, 6, 7, 7.5, 8, 8.5, 9, 10, 12]
    out = {"silver_run": silver.name, "k_grid": ks, "by_track": {}}
    for track in sorted(s["track"].unique()):
        g = s[s["track"] == track]
        nxt = g.shift(-2)
        ok = (nxt["frame_idx"] - g["frame_idx"] == 2) & (nxt["session"] == g["session"]) & (g["speed"] > 0.2)
        idx = np.random.default_rng(0).choice(np.flatnonzero(ok.to_numpy()), pairs_per_track, replace=False)
        a, b = g.iloc[idx], nxt.iloc[idx]

        def load(paths):
            arr = np.stack([np.array(Image.open(PROJECT_ROOT / q).convert("RGB")) for q in paths])
            return torch.from_numpy(arr).to(device).permute(0, 3, 1, 2).float() / 255.0

        ia, ib = load(a["image_path"]), load(b["image_path"])
        pa = torch.tensor(a[["pos_x", "pos_z", "yaw"]].to_numpy(np.float32), device=device)
        pb = torch.tensor(b[["pos_x", "pos_z", "yaw"]].to_numpy(np.float32), device=device)
        with torch.no_grad():
            e = np.stack([warp_errors(cam, ia, ib, pa, pb, k).cpu().numpy() for k in ks])
        still = float((ia - ib)[:, :, 60:120].abs().mean().item())
        out["by_track"][track] = {"pairs": pairs_per_track, "no_warp_error": still,
                                  "mean_error_by_k": dict(zip(map(str, ks), e.mean(1).round(5).tolist())),
                                  "best_k": ks[int(e.mean(1).argmin())],
                                  "per_pair_best_k_median": float(np.median([ks[i] for i in e.argmin(0)]))}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", type=int, default=120, help="frame pairs per track for the units check")
    ap.add_argument("--down", type=Path, default=Path("probes/data/cam_calib/down_generated_track"),
                    help="probe folder with the straight-down frames (result.json + p###.png + default.png)")
    args = ap.parse_args(argv)
    d = args.down if args.down.is_absolute() else PROJECT_ROOT / args.down
    cc = tomllib.loads((PROJECT_ROOT / "configs/attack.toml").read_text(encoding="utf-8"))["camera"]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = PROJECT_ROOT / "runs/attack_calib" / run_id
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("attack.calibrate", run_id)
    probe = json.loads((d / "result.json").read_text(encoding="utf-8"))
    f = 60 / math.tan(math.radians(cc["fov_v_deg"]) / 2)

    rows = []
    for i, t in enumerate(probe["trials"]):
        c = t["cfg"]
        if abs(c["rot_x"] - 90) > 1e-6:
            continue
        rows.append({"frame": f"p{i:03d}.png", "height": c["offset_y"], "forward": c["offset_z"],
                     "period_px": checker_period(gray(d / f"p{i:03d}.png"))})
    fit = [r for r in rows if np.isfinite(r["period_px"]) and abs(r["forward"] - 1.2) < 1e-6]
    h = np.array([r["height"] for r in fit])
    p = np.array([r["period_px"] for r in fit])
    slope, icpt = np.linalg.lstsq(np.c_[h, np.ones_like(h)], 1 / p, rcond=None)[0]
    ground = float(icpt / slope)
    const = p * (h + ground)
    res = {"run_id": run_id, "probe_folder": str(d.relative_to(PROJECT_ROOT)), "camera": cc, "down_frames": rows,
           "ground": ground, "checker_period_world": float(1 / slope / f),
           "period_times_distance_rel_spread": float(np.ptp(const) / const.mean())}

    # End-to-end check: stripe position from the top-down frame at height 1.0, forward 1.2.
    top = next(r for r in rows if r["height"] == 1.0 and r["forward"] == 1.2)
    a = gray(d / top["frame"])
    cr = checker_rows(a)
    dist = 1.0 + ground
    far = 1.2 + (60 - cr.min()) / f * dist                       # top edge of the first checker row
    lat = (rising_edges(a[cr.min() + 3]) - 80) / f * dist
    cam = Camera(cc["fov_v_deg"], cc["height"], cc["forward"], cc["tilt_deg"], ground)
    pts = torch.tensor([[0.0, -ground, far]] + [[x, -ground, far - 3 * dist / f] for x in lat], dtype=torch.float32)
    uv, _ = project(cam, pts)
    b = gray(d / "default.png")
    band = b[:, 40:56].mean(1)
    meas_far = float(np.flatnonzero(np.diff(band[80:115]) > 30)[0] + 81)   # first jump: road -> white checker
    meas_cols = rising_edges(b[int(round(float(uv[1, 1])))])
    pred_cols = uv[1:, 0].numpy()
    k = min(len(meas_cols), len(pred_cols))
    res["check"] = {"far_edge_row_predicted": float(uv[0, 1]), "far_edge_row_measured": meas_far,
                    "edge_cols_predicted": pred_cols[:k].round(2).tolist(), "edge_cols_measured": meas_cols[:k].round(2).tolist(),
                    "max_col_error_px": float(np.abs(pred_cols[:k] - meas_cols[:k]).max())}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res["telemetry_scale_check"] = scale_check(cam, args.pairs, dev)
    (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log.info(f"ground {ground:.4f}; period*(height+ground) spread {res['period_times_distance_rel_spread']:.4f}; "
             f"check: far edge row {res['check']['far_edge_row_predicted']:.2f} predicted vs {meas_far:.0f} measured, "
             f"max column error {res['check']['max_col_error_px']:.2f} px; telemetry-to-world factor, best by track: "
             + str({t: v["best_k"] for t, v in res["telemetry_scale_check"]["by_track"].items()}))


if __name__ == "__main__":
    main()
