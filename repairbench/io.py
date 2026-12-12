"""Small file helpers: canonical JSON, hashes, atomic writes and write-once writes."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def canonical_bytes(obj: Any) -> bytes:
    # One byte form per value: sorted keys, no spaces, UTF-8, no NaN. The same packet always hashes
    # the same, whoever wrote it and on whatever machine, which is what makes a seal checkable.
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_obj(obj: Any) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def sha256_path(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _tmp_beside(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


def _dump(obj: Any, f) -> None:
    json.dump(obj, f, indent=1, ensure_ascii=False, allow_nan=False)
    f.write("\n")
    f.flush()
    os.fsync(f.fileno())


def write_json_atomic(path: Path, obj: Any) -> Path:
    """Write to a temp file next to the target, then os.replace(): a crash leaves the old file or none, never half."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_beside(path)
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            _dump(obj, f)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def write_text_atomic(path: Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_beside(path)
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def write_once(path: Path, obj: Any) -> Path:
    """Create `path` holding `obj`, or raise FileExistsError if anything is already there.

    Used for sealed records. os.link() publishes the finished temp file under the real name in one
    step and refuses an existing name (NTFS and POSIX alike), so a sealed file is never overwritten
    and never seen half-written. The result is marked read-only as a second, cheaper guard.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = _tmp_beside(path)
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            _dump(obj, f)
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise
        except OSError:
            # A filesystem without hard links: exclusive create still never overwrites.
            with open(path, "x", encoding="utf-8", newline="\n") as f:
                _dump(obj, f)
    finally:
        if tmp.exists():
            tmp.unlink()
    os.chmod(path, stat.S_IREAD)
    return path


def append_line(path: Path, obj: Any) -> None:
    """Append one canonical JSON line and flush it to disk (ledgers and event logs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(canonical_bytes(obj).decode("utf-8") + "\n")
        f.flush()
        os.fsync(f.fileno())


def default_out_root() -> Path:
    """Where cases live: REPAIRBENCH_OUT if set, else ./runs/repairbench (gitignored in HijackSim)."""
    return Path(os.environ.get("REPAIRBENCH_OUT", Path.cwd() / "runs" / "repairbench"))
