"""Sealing: write a record once, hash it, and chain it into an append-only ledger.

A sealed decision can't silently change: the file is created once (never overwritten), marked
read-only, and its sha256 sits in ledger.jsonl, where every line also hashes the line before it.
Loading a sealed record re-hashes it and refuses a mismatch. Changing a decision means sealing a
new version with a reason, and the old one stays.
"""
from __future__ import annotations

import json
from pathlib import Path

from repairbench.io import append_line, read_json, sha256_obj, utc_now, write_once

LEDGER = "ledger.jsonl"
SEALED_DIR = "sealed"


class SealError(RuntimeError):
    pass


def read_ledger(case_dir: Path) -> list[dict]:
    p = Path(case_dir) / LEDGER
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def sealed_path(case_dir: Path, name: str) -> Path:
    return Path(case_dir) / SEALED_DIR / f"{name}.json"


def seal(case_dir: Path, name: str, kind: str, body: dict) -> dict:
    """Seal `body` as sealed/<name>.json and return its ledger entry. Refuses a name that's already sealed."""
    case_dir = Path(case_dir)
    path = sealed_path(case_dir, name)
    if path.exists() or any(e["name"] == name for e in read_ledger(case_dir)):
        raise SealError(f"'{name}' is already sealed ({path}). A sealed record can't be changed; "
                        f"seal a new version (for example '{name}_v2') and record why.")
    rec = dict(body)
    rec["sealed_utc"] = utc_now()
    digest = sha256_obj(rec)
    entries = read_ledger(case_dir)
    entry = {"index": len(entries), "name": name, "kind": kind, "sha256": digest, "sealed_utc": rec["sealed_utc"],
             "prev_entry_sha256": entries[-1]["entry_sha256"] if entries else None}
    entry["entry_sha256"] = sha256_obj(entry)
    write_once(path, rec)
    append_line(case_dir / LEDGER, entry)
    return entry


def load_sealed(case_dir: Path, name: str) -> tuple[dict, dict]:
    """(record, ledger entry), after checking the file still hashes to what was sealed."""
    entries = [e for e in read_ledger(case_dir) if e["name"] == name]
    if not entries:
        raise SealError(f"'{name}' was never sealed in {case_dir}")
    entry = entries[-1]
    path = sealed_path(case_dir, name)
    if not path.exists():
        raise SealError(f"sealed file missing: {path}")
    rec = read_json(path)
    if sha256_obj(rec) != entry["sha256"]:
        raise SealError(f"{path} changed after it was sealed (sha256 no longer matches the ledger)")
    return rec, entry


def is_sealed(case_dir: Path, name: str) -> bool:
    return any(e["name"] == name for e in read_ledger(case_dir))


def verify_case(case_dir: Path) -> list[str]:
    """Every problem with the ledger and sealed files (empty list = intact)."""
    case_dir = Path(case_dir)
    problems, prev = [], None
    names = set()
    for i, e in enumerate(read_ledger(case_dir)):
        body = {k: v for k, v in e.items() if k != "entry_sha256"}
        if e.get("index") != i:
            problems.append(f"ledger line {i}: index {e.get('index')}")
        if e.get("prev_entry_sha256") != prev:
            problems.append(f"ledger line {i}: chain broken")
        if sha256_obj(body) != e.get("entry_sha256"):
            problems.append(f"ledger line {i}: entry hash mismatch")
        prev = e.get("entry_sha256")
        names.add(e["name"])
        p = sealed_path(case_dir, e["name"])
        if not p.exists():
            problems.append(f"{e['name']}: sealed file missing")
        elif sha256_obj(read_json(p)) != e["sha256"]:
            problems.append(f"{e['name']}: file changed after sealing")
    sd = case_dir / SEALED_DIR
    if sd.exists():
        for p in sd.glob("*.json"):
            if p.stem not in names:
                problems.append(f"{p.name}: in sealed/ but not in the ledger")
    return problems
