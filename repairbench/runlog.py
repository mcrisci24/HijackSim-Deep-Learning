"""Structured event log: one JSON line per event, carrying run id, stage, duration, counts and tracebacks."""
from __future__ import annotations

import time
import traceback
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from repairbench.io import append_line, utc_now


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:4]


class RunLog:
    """Events go to <log_dir>/<run_id>.jsonl and, briefly, to the console.

    log_dir=None means console only: that's what --help, inventory and every --dry-run use, so they
    never create a file.
    """

    def __init__(self, stage: str, log_dir: Path | None, run_id: str | None = None, echo: bool = True) -> None:
        self.stage = stage
        self.run_id = run_id or new_run_id()
        self.path = Path(log_dir) / f"{self.run_id}.jsonl" if log_dir is not None else None
        self.echo = echo

    def event(self, event: str, level: str = "info", **fields: Any) -> dict:
        rec = {"t": utc_now(), "run_id": self.run_id, "stage": self.stage, "level": level, "event": event, **fields}
        if self.path is not None:
            append_line(self.path, rec)
        if self.echo:
            brief = {k: v for k, v in fields.items() if k != "traceback" and not isinstance(v, (dict, list))}
            print(f"{rec['t']} | {level} | {self.stage} | {self.run_id} | {event} {brief if brief else ''}".rstrip())
        return rec

    @contextmanager
    def step(self, name: str, **fields: Any) -> Iterator[None]:
        t0 = time.perf_counter()
        self.event(f"{name}.start", **fields)
        try:
            yield
        except BaseException as e:
            # The traceback goes into the persistent log, not only the console, so a crashed run's own
            # log says why it stopped.
            self.event(f"{name}.failed", level="error", seconds=round(time.perf_counter() - t0, 3),
                       error=repr(e), traceback=traceback.format_exc())
            raise
        self.event(f"{name}.done", seconds=round(time.perf_counter() - t0, 3))
