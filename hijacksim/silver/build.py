"""Build one Silver run from every Bronze session.

Usage: .venv\\Scripts\\python.exe -m hijacksim.silver.build [--config configs/silver.toml]

What I do, in order:
1. Inventory every Bronze session. Only "complete" sessions go in; the rest are listed
   in the manifest with the reason they were left out.
2. Check each session: telemetry sha256 and row count match the Bronze manifest, the
   track is the one claimed (scene_loaded and the node-count fingerprint), and every
   frame file exists with the right size, sha256 and image dimensions.
3. Apply the rules in hijacksim/silver/rules.py and write one table row per frame
   (kept AND dropped, with reasons) to data/silver/<run_id>/frames.csv.gz.
4. Write manifest.json (inputs, config, code hashes, counts) and the quality report.

Bronze is only ever read. Silver points at Bronze frames by path; it doesn't copy them.
"""
from __future__ import annotations

import argparse
import gzip
import json
import platform
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from hijacksim import PROJECT_ROOT
from hijacksim.hashing import sha256_bytes, sha256_file
from hijacksim.log import get_logger
from hijacksim.silver.rules import DROP_REASONS, FLAGS, apply_rules

STAGE = "silver.build"
TEL_COLS = ["speed", "cte", "hit", "activeNode", "totalNodes", "steering_angle", "throttle",
            "pos_x", "pos_y", "pos_z", "yaw", "time"]
ROW_COLS = ["frame_idx", "file", "bytes", "sha256", "telemetry_seq", "t_frame_recv",
            "t_control_sent", "segment_id", "reset_index", "lap_count", "cmd_steering",
            "cmd_throttle", "raw_stick_x"]


def git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                           text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def check_frame(session_dir: Path, row: dict, size: tuple[int, int]) -> str:
    """Return "" if the frame file is good, else what's wrong with it."""
    p = session_dir / row["file"]
    if not p.exists():
        return "missing"
    data = p.read_bytes()
    if len(data) != row["bytes"]:
        return "size_mismatch"
    if sha256_bytes(data) != row["sha256"]:
        return "sha_mismatch"
    try:
        with Image.open(p) as im:  # reads the header only
            if im.size != size:
                return f"dims_{im.size[0]}x{im.size[1]}"
    except OSError:
        return "unreadable"
    return ""


def load_session(session_dir: Path, manifest: dict, cfg: dict, log) -> tuple[pd.DataFrame, dict]:
    """Verify one complete Bronze session and return its frames as a flat table."""
    tel_path = session_dir / "telemetry.jsonl"
    tel_sha = sha256_file(tel_path)
    if tel_sha != manifest["telemetry_sha256"]:
        raise ValueError(f"{session_dir.name}: telemetry sha256 differs from its manifest")
    with open(tel_path, encoding="utf-8") as f:
        raw = [json.loads(line) for line in f if line.strip()]
    if len(raw) != manifest["telemetry_rows"]:
        raise ValueError(f"{session_dir.name}: {len(raw)} rows, manifest says {manifest['telemetry_rows']}")

    track = manifest["track"]
    scene = manifest.get("sim", {}).get("scene_loaded")
    nodes_seen = {r["telemetry"]["totalNodes"] for r in raw}
    expected_nodes = cfg["track_total_nodes"].get(track)
    track_check = {
        "scene_loaded": scene,
        # The sim names a few scenes differently from the gym track id (generated_roads loads
        # scene 'generated_road'), so I compare against the alias when there is one.
        "scene_matches": None if scene is None else scene == cfg.get("scene_names", {}).get(track, track),
        "total_nodes_seen": sorted(nodes_seen),
        "total_nodes_expected": expected_nodes,
        "fingerprint_matches": nodes_seen == {expected_nodes},
    }
    if track_check["scene_matches"] is False or not track_check["fingerprint_matches"]:
        raise ValueError(f"{session_dir.name}: track check failed {track_check}")

    size = tuple(cfg["rules"]["image_size"])
    with ThreadPoolExecutor(max_workers=16) as pool:
        problems = list(pool.map(lambda r: check_frame(session_dir, r, size), raw))
    bad = [(r["frame_idx"], p) for r, p in zip(raw, problems) if p]
    if bad:
        log.warning(f"{session_dir.name}: {len(bad)} bad frame files, first: {bad[:3]}")

    rows = []
    for r, problem in zip(raw, problems):
        row = {k: r.get(k) for k in ROW_COLS}
        row.update({k: r["telemetry"].get(k) for k in TEL_COLS})
        row["frame_ok"] = problem == ""
        row["frame_problem"] = problem
        rows.append(row)
    df = pd.DataFrame(rows)
    info = {"telemetry_sha256": tel_sha, "track_check": track_check, "bad_frames": len(bad)}
    return df, info


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/silver.toml")
    args = ap.parse_args(argv)

    cfg_path = PROJECT_ROOT / args.config
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    roles = tomllib.loads((PROJECT_ROOT / "configs/track_roles.toml").read_text(encoding="utf-8"))["roles"]
    bronze_dir = PROJECT_ROOT / cfg["paths"]["bronze_dir"]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = PROJECT_ROOT / cfg["paths"]["silver_dir"] / run_id
    out_dir.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    log = get_logger(STAGE, run_id, out_dir / "build.log")

    manifest: dict[str, Any] = {
        "stage": "silver", "run_id": run_id, "status": "building",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_file": args.config, "config_sha256": sha256_file(cfg_path), "config": cfg,
        "track_roles": roles,
        "code_sha256": {f: sha256_file(PROJECT_ROOT / f) for f in
                        ("hijacksim/silver/build.py", "hijacksim/silver/rules.py")},
        "git_commit": git_commit(), "python": sys.version.split()[0],
        "platform": platform.platform(), "pandas": pd.__version__,
        "drop_reasons": DROP_REASONS, "flags": FLAGS,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    included, excluded, tables = [], [], []
    for mpath in sorted(bronze_dir.glob("*/*/manifest.json")):
        sdir = mpath.parent
        m = json.loads(mpath.read_text(encoding="utf-8"))
        n_rows = m.get("telemetry_rows")
        if n_rows is None:  # incomplete sessions never got their counts written
            tel = sdir / "telemetry.jsonl"
            n_rows = sum(1 for _ in open(tel, encoding="utf-8")) if tel.exists() else 0
        # "recovered" = the recorder died, and hijacksim/bronze/recover.py later verified every row.
        if m.get("status") not in ("complete", "recovered"):
            excluded.append({"session": sdir.name, "track": m.get("track"),
                             "status": m.get("status"), "frames": n_rows,
                             "reason": f"Bronze status is '{m.get('status')}', not 'complete' or 'recovered'"})
            log.info(f"skip {m.get('track')}/{sdir.name}: status={m.get('status')} frames={n_rows}")
            continue
        if not n_rows:
            # A clean save with recording never switched on: nothing to clean, but I list it.
            excluded.append({"session": sdir.name, "track": m.get("track"), "status": m.get("status"),
                             "frames": 0, "reason": "complete but no frames were recorded"})
            log.info(f"skip {m.get('track')}/{sdir.name}: complete with 0 frames")
            continue
        log.info(f"checking {m['track']}/{sdir.name} ({n_rows} frames)")
        df, info = load_session(sdir, m, cfg, log)
        track = m["track"]
        role = m.get("track_role") or roles.get(track)
        df = apply_rules(df, track, sdir.name, cfg)
        df.insert(0, "session", sdir.name)
        df.insert(1, "track", track)
        df.insert(2, "track_role", role)
        df.insert(3, "image_path", [str((sdir / f).relative_to(PROJECT_ROOT).as_posix()) for f in df["file"]])
        tables.append(df)
        included.append({
            "session": sdir.name, "track": track, "track_role": role, "bronze_status": m["status"],
            "role_source": "manifest" if m.get("track_role") else "configs/track_roles.toml (manifest predates role tagging)",
            "frames_in": len(df), "frames_kept": int(df["keep"].sum()),
            "laps_complete": int(df.loc[df["lap_complete"], "lap_id"].nunique()),
            **info,
        })
        log.info(f"  kept {int(df['keep'].sum())}/{len(df)}")

    frames = pd.concat(tables, ignore_index=True)
    out_csv = out_dir / "frames.csv.gz"
    # mtime=0 so the same input gives byte-identical output (the hash is then meaningful).
    with gzip.GzipFile(out_csv, "wb", mtime=0) as gz:
        gz.write(frames.to_csv(index=False, lineterminator="\n").encode("utf-8"))

    manifest.update({
        "status": "complete",
        "sessions_included": included, "sessions_excluded": excluded,
        "frames_in": int(len(frames)), "frames_kept": int(frames["keep"].sum()),
        "output": {"file": "frames.csv.gz", "rows": int(len(frames)),
                   "sha256": sha256_file(out_csv), "columns": list(frames.columns)},
    })
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    log.info(f"done: kept {manifest['frames_kept']}/{manifest['frames_in']} frames -> {out_dir}")

    from hijacksim.silver.report import write_report
    report = write_report(out_dir, cfg, log)
    log.info(f"report: {report}")
    return out_dir


if __name__ == "__main__":
    main()
