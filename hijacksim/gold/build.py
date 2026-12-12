"""Build one Gold run from a Silver run.

Usage: .venv\\Scripts\\python.exe -m hijacksim.gold.build [--silver data/silver/<run_id>] [--config configs/gold.toml]

What I do, in order:
1. Load the Silver run (the newest complete one unless given) and check its table's sha256
   against the Silver manifest.
2. Keep only training roles (test tracks are sealed), and split every session by whole laps
   (hijacksim/gold/split.py): validation laps, purged neighbours, shifted steering labels.
3. Pack every train/val image into one uint8 array, re-hashing each PNG against the sha256
   the recorder wrote, so the pixels the model sees are provably the recorded ones.
4. Compute per-channel mean/std on TRAINING images only (no peeking at validation).
5. Write index.csv.gz, images_uint8.npy, manifest.json and the Gold report.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import platform
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from hijacksim import PROJECT_ROOT
from hijacksim.hashing import sha256_bytes, sha256_file
from hijacksim.log import get_logger
from hijacksim.silver.build import git_commit
from hijacksim.gold.split import split_session

STAGE = "gold.build"
INDEX_COLS = ["array_row", "session", "track", "track_role", "split", "unit_kind", "unit",
              "frame_idx", "segment_id", "image_path", "sha256", "cmd_steering", "cmd_throttle",
              "speed", "cte", "activeNode", "totalNodes", "t_frame_recv", "flags"]


def latest_silver(silver_dir: Path) -> Path:
    """Gold is built from the newest complete Silver run, so a half-written Silver run can't leak in."""
    runs = []
    for m in sorted(silver_dir.glob("*/manifest.json")):
        if json.loads(m.read_text(encoding="utf-8")).get("status") == "complete":
            runs.append(m.parent)
    if not runs:
        raise FileNotFoundError(f"no complete Silver run in {silver_dir}")
    return runs[-1]


def load_image(path: Path, sha: str, shape: tuple[int, int, int]) -> np.ndarray:
    """Load one Bronze frame and check its checksum and shape, so a corrupted frame stops the build instead of training on it."""
    data = path.read_bytes()
    if sha256_bytes(data) != sha:
        raise ValueError(f"{path}: sha256 differs from the recorder's value")
    with Image.open(io.BytesIO(data)) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if arr.shape != shape:
        raise ValueError(f"{path}: shape {arr.shape}, expected {shape}")
    return arr


def main(argv: list[str] | None = None) -> Path:
    """Split by whole lap with a gap, shift labels by the reaction delay, pack the images, run the leakage checks and write the report."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/gold.toml")
    ap.add_argument("--silver", type=Path, help="Silver run folder (default: newest complete run)")
    args = ap.parse_args(argv)

    cfg_path = PROJECT_ROOT / args.config
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    silver_run = (PROJECT_ROOT / args.silver) if args.silver else latest_silver(PROJECT_ROOT / cfg["paths"]["silver_dir"])
    sm = json.loads((silver_run / "manifest.json").read_text(encoding="utf-8"))
    silver_table = silver_run / sm["output"]["file"]
    if sha256_file(silver_table) != sm["output"]["sha256"]:
        raise ValueError(f"{silver_table}: sha256 differs from its Silver manifest")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = PROJECT_ROOT / cfg["paths"]["gold_dir"] / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    log = get_logger(STAGE, run_id, out_dir / "build.log")
    log.info(f"Silver run {silver_run.name} ({sm['frames_kept']:,} kept frames)")

    manifest: dict[str, Any] = {
        "stage": "gold", "run_id": run_id, "status": "building",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "silver_run": silver_run.name, "silver_table_sha256": sm["output"]["sha256"],
        "config_file": args.config, "config_sha256": sha256_file(cfg_path), "config": cfg,
        "code_sha256": {f: sha256_file(PROJECT_ROOT / f) for f in
                        ("hijacksim/gold/build.py", "hijacksim/gold/split.py")},
        "git_commit": git_commit(), "python": sys.version.split()[0],
        "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    silver = pd.read_csv(silver_table, keep_default_na=False, dtype={"session": str})
    for col in ("keep", "lap_complete"):
        silver[col] = silver[col].astype(str).eq("True")
    roles = cfg["split"]["roles"]
    left_out = silver.loc[~silver["track_role"].isin(roles), ["session", "track", "track_role"]].drop_duplicates()
    silver = silver[silver["track_role"].isin(roles)]

    parts, sessions = [], []
    for sess, g in silver.groupby("session", sort=True):
        df, info = split_session(g, cfg)
        parts.append(df)
        sessions.append({"session": sess, "track": g["track"].iloc[0], "track_role": g["track_role"].iloc[0],
                         **info, **{s: int((df["split"] == s).sum()) for s in ("train", "val", "purged")}})
        log.info(f"  {g['track'].iloc[0]}/{sess}: {info['unit_kind']} split, val units {info['val_units']}")
    gold = pd.concat(parts, ignore_index=True)

    # Purged frames are listed in the index for auditing but get no image row.
    packed = gold[gold["split"].isin(["train", "val"])].copy()
    packed["array_row"] = np.arange(len(packed))
    gold = gold.merge(packed[["session", "frame_idx", "array_row"]], on=["session", "frame_idx"], how="left")
    gold["array_row"] = gold["array_row"].fillna(-1).astype(int)

    shape = (cfg["images"]["height"], cfg["images"]["width"], 3)
    arr_path = out_dir / "images_uint8.npy"
    arr = np.lib.format.open_memmap(arr_path, mode="w+", dtype=np.uint8, shape=(len(packed), *shape))
    paths = [PROJECT_ROOT / p for p in packed["image_path"]]
    shas = packed["sha256"].tolist()
    log.info(f"packing {len(packed):,} images into {arr_path.name}")

    def fill(i: int) -> None:
        arr[i] = load_image(paths[i], shas[i], shape)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(fill, range(len(packed))))
    arr.flush()

    train_rows = packed.loc[packed["split"] == "train", "array_row"].to_numpy()
    total = np.zeros(3)
    total_sq = np.zeros(3)
    for start in range(0, len(train_rows), 4096):
        block = arr[train_rows[start:start + 4096]].astype(np.float64) / 255.0
        total += block.sum(axis=(0, 1, 2))
        total_sq += (block ** 2).sum(axis=(0, 1, 2))
    n_px = len(train_rows) * shape[0] * shape[1]
    mean = total / n_px
    std = np.sqrt(total_sq / n_px - mean ** 2)
    del arr

    shift_cols = [c for c in gold.columns if c.startswith("steer_shift_")]
    index = gold[INDEX_COLS + shift_cols].sort_values(["array_row", "session", "frame_idx"])
    index = pd.concat([index[index["array_row"] >= 0], index[index["array_row"] < 0]])
    idx_path = out_dir / "index.csv.gz"
    with gzip.GzipFile(idx_path, "wb", mtime=0) as gz:
        gz.write(index.to_csv(index=False, lineterminator="\n").encode("utf-8"))

    manifest.update({
        "status": "complete",
        "sessions": sessions,
        "left_out_roles": left_out.to_dict("records"),
        "counts": {s: int((gold["split"] == s).sum()) for s in ("train", "val", "purged")},
        "train_channel_mean_rgb": [round(float(x), 6) for x in mean],
        "train_channel_std_rgb": [round(float(x), 6) for x in std],
        "outputs": {
            "index": {"file": idx_path.name, "rows": int(len(index)), "sha256": sha256_file(idx_path),
                      "note": "rows with array_row = -1 are purged frames (no image)"},
            "images": {"file": arr_path.name, "dtype": "uint8", "shape": [int(len(packed)), *shape],
                       "sha256": sha256_file(arr_path), "bytes": arr_path.stat().st_size},
        },
    })
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    log.info(f"done: train {manifest['counts']['train']:,} / val {manifest['counts']['val']:,} / "
             f"purged {manifest['counts']['purged']:,} -> {out_dir}")

    from hijacksim.gold.report import write_report
    log.info(f"report: {write_report(out_dir, cfg)}")
    return out_dir


if __name__ == "__main__":
    main()
