"""Writes one Bronze session folder: raw frames, one telemetry row per frame, and a manifest.

Layout:
    <root>/<track>/<session_id>/
        frames/000000.png ...   exact image bytes the simulator sent (no re-encoding)
        telemetry.jsonl         one JSON row per saved frame
        manifest.json           provenance + counts; status is "complete" only after a clean close
        record.log              the session log

Bronze is immutable: the folder must not exist yet, and on a clean close I mark every file
read-only so nothing edits it by accident later.
"""
import json
import os
import stat
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hijacksim.hashing import sha256_bytes, sha256_file

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPG_MAGIC = b"\xff\xd8\xff"


def image_ext(data: bytes) -> str:
    """Pick the file extension from the bytes themselves, not from what I asked the sim for."""
    if data.startswith(PNG_MAGIC):
        return "png"
    if data.startswith(JPG_MAGIC):
        return "jpg"
    raise ValueError(f"Unknown image format, first bytes {data[:8]!r}")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class BronzeSessionWriter:
    def __init__(self, session_dir: Path, meta: dict[str, Any], flush_every: int = 20) -> None:
        """Create the session folder and write a 'recording' manifest straight away.

        If the process dies mid-session, the manifest still says "recording", which every later
        stage must treat as incomplete. Raises FileExistsError if the folder already exists.
        """
        self.dir = session_dir
        self.frames_dir = session_dir / "frames"
        # exist_ok=False on purpose: I never write into an existing Bronze session.
        session_dir.mkdir(parents=True, exist_ok=False)
        self.frames_dir.mkdir()
        self.meta = dict(meta)
        self.meta["started_utc"] = utc_now_iso()
        self.meta["status"] = "recording"
        self.n_frames = 0
        self.n_bytes_frames = 0
        self.formats: dict[str, int] = {}
        self.flush_every = flush_every
        self._tel = open(session_dir / "telemetry.jsonl", "w", encoding="utf-8", newline="\n")
        self._t0 = time.perf_counter()
        self._write_manifest()

    def write_frame(self, image_bytes: bytes, row: dict[str, Any]) -> int:
        """Save one frame's exact bytes and its telemetry row. Returns the frame index."""
        ext = image_ext(image_bytes)
        idx = self.n_frames
        name = f"{idx:06d}.{ext}"
        # I write the image first, then the row, so a row never points at a missing file.
        with open(self.frames_dir / name, "wb") as f:
            f.write(image_bytes)
        out = {"frame_idx": idx, "file": f"frames/{name}", "bytes": len(image_bytes),
               "sha256": sha256_bytes(image_bytes), **row}
        self._tel.write(json.dumps(out, separators=(",", ":")) + "\n")
        self.n_frames += 1
        self.n_bytes_frames += len(image_bytes)
        self.formats[ext] = self.formats.get(ext, 0) + 1
        if self.n_frames % self.flush_every == 0:
            self._tel.flush()
        return idx

    def close(self, status: str, summary: dict[str, Any] | None = None) -> Path:
        """Finish the session. status is "complete" or "failed" (never "complete" after an error)."""
        if status not in ("complete", "failed"):
            raise ValueError(f"bad status {status!r}")
        self._tel.flush()
        self._tel.close()
        tel_path = self.dir / "telemetry.jsonl"
        self.meta.update(summary or {})
        self.meta.update({
            "status": status,
            "ended_utc": utc_now_iso(),
            "duration_s": round(time.perf_counter() - self._t0, 3),
            "frames_saved": self.n_frames,
            "frame_bytes_total": self.n_bytes_frames,
            "frame_formats": self.formats,
            "telemetry_rows": self.n_frames,
            "telemetry_sha256": sha256_file(tel_path),
            "telemetry_bytes": tel_path.stat().st_size,
        })
        manifest = self._write_manifest()
        if status == "complete":
            self._make_read_only()
        return manifest

    def _write_manifest(self) -> Path:
        # I write to a temp file and rename, so a crash can't leave half a manifest behind.
        path = self.dir / "manifest.json"
        tmp = self.dir / "manifest.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, path)
        return path

    def _make_read_only(self) -> None:
        for p in self.dir.rglob("*"):
            # I leave record.log writable so the last log lines after close still land.
            if p.is_file() and p.name != "record.log":
                os.chmod(p, stat.S_IREAD)
