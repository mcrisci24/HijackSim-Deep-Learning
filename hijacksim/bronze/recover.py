"""Finish the manifest of a Bronze session whose recorder died before it could close.

Usage: .venv\\Scripts\\python.exe -m hijacksim.bronze.recover data/bronze/<track>/<session_id>

When the recorder process dies (a freeze, a killed window) the manifest stays at "recording"
and every later stage skips the session. The frames and telemetry rows written before that
are still good: I write the image first and its row second, so every row points at a file
that was fully written. This tool checks that and stamps the session "recovered".

What I touch and what I don't:
- frames/ and telemetry.jsonl are never changed. If the telemetry file ends in half a line,
  I refuse instead of trimming it.
- The original "recording" manifest is kept as manifest.recording.json.
- Frame files with no telemetry row (written after the last flush) are listed in the new
  manifest as orphans. They are not deleted, and Silver never reads them because it only
  follows telemetry rows.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

from hijacksim import PROJECT_ROOT
from hijacksim.hashing import sha256_bytes, sha256_file

SCENE_LINE = re.compile(r"simulator loaded scene '([^']+)'")


def _scene_from_log(log_path: Path) -> str | None:
    if not log_path.exists():
        return None
    m = SCENE_LINE.search(log_path.read_text(encoding="utf-8", errors="replace"))
    return m.group(1) if m else None


def recover_session(session_dir: Path) -> Path:
    """Verify an unfinished session and write a "recovered" manifest. Returns its path."""
    mpath = session_dir / "manifest.json"
    meta = json.loads(mpath.read_text(encoding="utf-8"))
    if meta.get("status") != "recording":
        raise ValueError(f"{session_dir.name}: status is {meta.get('status')!r}; I only recover "
                         "sessions left at 'recording'")

    tel_path = session_dir / "telemetry.jsonl"
    raw = tel_path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError(f"{session_dir.name}: telemetry.jsonl ends in a partial line; not recovering")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{session_dir.name}: no telemetry rows to recover")

    # Every row must be the next frame in order and point at a file with the right bytes.
    formats: dict[str, int] = {}
    total_bytes = 0
    for i, r in enumerate(rows):
        if r["frame_idx"] != i:
            raise ValueError(f"{session_dir.name}: row {i} has frame_idx {r['frame_idx']}")
        data = (session_dir / r["file"]).read_bytes()
        if len(data) != r["bytes"] or sha256_bytes(data) != r["sha256"]:
            raise ValueError(f"{session_dir.name}: frame {r['file']} doesn't match its telemetry row")
        ext = Path(r["file"]).suffix.lstrip(".")
        formats[ext] = formats.get(ext, 0) + 1
        total_bytes += len(data)

    listed = {r["file"] for r in rows}
    orphans = sorted(f"frames/{p.name}" for p in (session_dir / "frames").iterdir()
                     if f"frames/{p.name}" not in listed)

    # Keep the original manifest byte for byte before I write the new one.
    original = session_dir / "manifest.recording.json"
    if original.exists():
        raise FileExistsError(f"{original} already exists")
    shutil.copy2(mpath, original)

    scene = _scene_from_log(session_dir / "record.log")
    if scene and not meta.get("sim", {}).get("scene_loaded"):
        meta.setdefault("sim", {})["scene_loaded"] = scene
    last_t = rows[-1].get("t_frame_recv")
    tool = "hijacksim/bronze/recover.py"
    meta.update({
        "status": "recovered",
        "stop_reason": "recorder_died",
        "error": None,
        "ended_utc": None,  # unknown: the recorder never got to write it
        "last_frame_utc": (datetime.fromtimestamp(last_t, timezone.utc).isoformat(timespec="milliseconds")
                           if last_t else None),
        "frames_saved": len(rows),
        "frame_bytes_total": total_bytes,
        "frame_formats": formats,
        "telemetry_rows": len(rows),
        "telemetry_sha256": sha256_file(tel_path),
        "telemetry_bytes": tel_path.stat().st_size,
        "stats": {"recording_segments": len({r["segment_id"] for r in rows}),
                  "resets": max(r["reset_index"] for r in rows)},
        "recovery": {
            "recovered_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tool": tool,
            "tool_sha256": sha256_file(PROJECT_ROOT / tool),
            "original_manifest": {"file": original.name, "sha256": sha256_file(original)},
            "rows_verified": len(rows),
            "orphan_frames": orphans,
            "scene_loaded_source": "record.log" if scene else None,
            "note": "recorder process died before closing; every telemetry row was checked "
                    "against its frame file (size and sha256). Orphan frames have no row and "
                    "are not used.",
        },
    })
    tmp = session_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, mpath)

    for p in session_dir.rglob("*"):
        if p.is_file() and p.name != "record.log":
            os.chmod(p, stat.S_IREAD)
    return mpath


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("session_dir", type=Path)
    args = ap.parse_args(argv)
    sdir = args.session_dir if args.session_dir.is_absolute() else PROJECT_ROOT / args.session_dir
    path = recover_session(sdir)
    m = json.loads(path.read_text(encoding="utf-8"))
    print(f"recovered {sdir.name}: {m['telemetry_rows']} rows verified, "
          f"{len(m['recovery']['orphan_frames'])} orphan frames listed, scene {m['sim'].get('scene_loaded')!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
