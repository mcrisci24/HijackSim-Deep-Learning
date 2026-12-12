"""sha256 helpers, with a small on-disk cache for big files (the 225 MB simulator zip)."""
import hashlib
import json
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def cached_sha256(path: Path, cache_file: Path) -> str:
    """sha256 of `path`, reused from `cache_file` only if path, size and mtime all match.

    Cache key = absolute path + size in bytes + modification time (ns). If the file is
    replaced or touched, the key changes and I re-hash, so a stale hash is never served.
    """
    st = path.stat()
    key = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    cache: dict[str, str] = {}
    if cache_file.exists():
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            # I treat a corrupt cache as empty rather than trusting any of it.
            cache = {}
    if key in cache:
        return cache[key]
    digest = sha256_file(path)
    cache[key] = digest
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return digest
