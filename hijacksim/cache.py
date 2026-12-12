"""A small disposable on-disk cache for derived arrays (today: the occlusion maps in the model report).

What's a cache here and what isn't:
- Disposable (this module): data/.cache/<namespace>/*.npz. Deleting it only costs recompute time.
- Permanent: Bronze/Silver/Gold runs, runs/** (weights, predictions, metrics, manifests), docs/results.
  Nothing in this module reads from or deletes anything outside its own cache folder.

How an entry stays honest:
- The key is a dict of everything that can change the result (weights sha256, the exact input bytes,
  normalisation, settings, the code that computes it, torch version, device type). I hash its canonical
  JSON; the file name is that hash, and the full key is stored inside the file and checked on read.
- A file that won't load, has the wrong key or is missing an array is rejected with the reason logged,
  then recomputed and replaced. A rejected entry is never used.
- Writes go to a unique temp file and then os.replace(), so an interrupted write leaves either the old
  entry or nothing, never half a file under the real name. Two workers writing the same key both
  write the same content; the last replace wins.

Switches (environment variables, so they work from PyCharm run configs too):
- HIJACKSIM_CACHE=on (default) | off (never read or write) | rebuild (ignore entries, write fresh ones)
- HIJACKSIM_CACHE_DIR  (default data/.cache)
- HIJACKSIM_CACHE_MAX_MB (default 512): after a write, the oldest entries of that namespace are pruned
  until it fits.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hijacksim import PROJECT_ROOT

MODES = ("on", "off", "rebuild")


def cache_root() -> Path:
    return Path(os.environ.get("HIJACKSIM_CACHE_DIR", PROJECT_ROOT / "data" / ".cache"))


def cache_mode() -> str:
    mode = os.environ.get("HIJACKSIM_CACHE", "on").strip().lower()
    if mode not in MODES:
        raise ValueError(f"HIJACKSIM_CACHE={mode!r}; use one of {MODES}")
    return mode


def key_digest(key: dict[str, Any]) -> str:
    """sha256 of the key's canonical JSON (sorted keys, no whitespace), so equal keys give equal names."""
    return hashlib.sha256(json.dumps(key, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


@dataclass
class ArrayCache:
    namespace: str
    log: logging.Logger | None = None
    root: Path | None = None
    max_mb: float | None = None
    mode: str | None = None
    stats: dict[str, int] = field(default_factory=lambda: {"hit": 0, "miss": 0, "rejected": 0, "written": 0,
                                                            "pruned": 0, "bypassed": 0})

    def __post_init__(self) -> None:
        self.mode = self.mode or cache_mode()
        self.dir = (self.root or cache_root()) / self.namespace
        self.max_mb = self.max_mb if self.max_mb is not None else float(os.environ.get("HIJACKSIM_CACHE_MAX_MB", 512))

    def _say(self, level: int, msg: str) -> None:
        if self.log:
            self.log.log(level, f"cache {self.namespace}: {msg}")

    def path_for(self, key: dict[str, Any]) -> Path:
        return self.dir / f"{key_digest(key)}.npz"

    def get(self, key: dict[str, Any], names: tuple[str, ...]) -> dict[str, np.ndarray] | None:
        """The cached arrays for this key, or None (miss, bypass, or a rejected entry)."""
        if self.mode != "on":
            self.stats["bypassed"] += 1
            return None
        path = self.path_for(key)
        if not path.exists():
            self.stats["miss"] += 1
            return None
        try:
            with np.load(path, allow_pickle=False) as z:
                stored_key = json.loads(str(z["__key__"]))
                arrays = {n: z[n] for n in names}
        except Exception as e:  # noqa: BLE001 - any unreadable entry is simply not trusted
            return self._reject(path, f"unreadable ({type(e).__name__}: {e})")
        if stored_key != json.loads(json.dumps(key, sort_keys=True, default=str)):
            return self._reject(path, "stored key differs from the requested key")
        self.stats["hit"] += 1
        os.utime(path)   # mark as recently used, so pruning drops the least recently used first
        return arrays

    def _reject(self, path: Path, why: str) -> None:
        self.stats["rejected"] += 1
        self._say(logging.WARNING, f"rejected {path.name}: {why}; recomputing")
        return None

    def put(self, key: dict[str, Any], arrays: dict[str, np.ndarray]) -> Path | None:
        if self.mode == "off":
            return None
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.path_for(key)
        tmp = self.dir / f".{path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz"
        try:
            np.savez(tmp, __key__=np.array(json.dumps(key, sort_keys=True, default=str)), **arrays)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        self.stats["written"] += 1
        self.prune()
        return path

    def prune(self) -> None:
        """Drop the least recently used entries of this namespace until it's under max_mb.

        Only *.npz files directly in this namespace's folder are ever touched.
        """
        files = sorted(self.dir.glob("*.npz"), key=lambda p: p.stat().st_mtime)
        files = [f for f in files if not f.name.startswith(".")]
        total = sum(f.stat().st_size for f in files)
        limit = self.max_mb * 1e6
        while files and total > limit:
            f = files.pop(0)
            size = f.stat().st_size
            try:
                f.unlink()
            except OSError:
                continue   # another worker has it open (Windows); it goes next time
            total -= size
            self.stats["pruned"] += 1
        # I don't touch temp files here: another worker may be about to publish one. clear() removes
        # leftovers from killed processes, and they are never read as entries anyway.

    def summary(self) -> str:
        s = self.stats
        return (f"mode {self.mode}, {s['hit']} hit, {s['miss']} miss, {s['rejected']} rejected, "
                f"{s['written']} written, {s['pruned']} pruned, {s['bypassed']} bypassed ({self.dir})")


def clear(namespace: str | None = None, root: Path | None = None) -> list[Path]:
    """Delete cache entries (one namespace or all). Refuses anything that isn't a cache file in the cache root."""
    base = (root or cache_root()).resolve()
    targets = [base / namespace] if namespace else [p for p in base.iterdir() if p.is_dir()] if base.exists() else []
    removed = []
    for d in targets:
        d = d.resolve()
        if base not in d.parents:
            raise ValueError(f"{d} is not inside the cache root {base}")
        for f in list(d.glob("*.npz")) + list(d.glob(".*.tmp.npz")):
            f.unlink()
            removed.append(f)
    return removed
