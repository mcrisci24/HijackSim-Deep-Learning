"""Shared logging: every line carries a timestamp, level, pipeline stage and run id.

- Console level: HIJACKSIM_LOG_LEVEL (DEBUG, INFO, WARNING...; default INFO). Run-log files always
  get INFO and up, so turning the console down never thins the persistent record.
- Calling get_logger twice for the same name closes the old handlers first (no duplicate lines,
  no file handles left open on Windows).
- An uncaught exception is written, with its stack trace, into the newest run-log file before
  Python prints it, so a crashed run's own log says why it stopped. The manifest still says
  "building"/"training"/"recording" in that case, which is what marks it as not complete.
"""
import logging
import os
import sys
from pathlib import Path

_FILE_LOGGERS: list[logging.Logger] = []   # loggers with a run-log file, newest last
_HOOK_INSTALLED = False


def console_level() -> int:
    name = os.environ.get("HIJACKSIM_LOG_LEVEL", "INFO").strip().upper()
    level = logging.getLevelName(name)
    if not isinstance(level, int):
        raise ValueError(f"HIJACKSIM_LOG_LEVEL={name!r} isn't a logging level")
    return level


def _excepthook(exc_type, exc, tb) -> None:
    if not issubclass(exc_type, KeyboardInterrupt):
        for logger in reversed(_FILE_LOGGERS):
            files = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
            if files:
                rec = logger.makeRecord(logger.name, logging.ERROR, "(uncaught)", 0,
                                        "uncaught exception; the run stopped here", None, (exc_type, exc, tb))
                for h in files:
                    h.handle(rec)
                break
    sys.__excepthook__(exc_type, exc, tb)


def get_logger(stage: str, run_id: str, log_file: Path | None = None) -> logging.Logger:
    """Return a logger that writes `time | level | stage | run_id | message`.

    Inputs:  stage (e.g. "bronze.record"), run_id (session/run id), optional log file path.
    Outputs: a configured logging.Logger (console + optional file).
    """
    global _HOOK_INSTALLED
    logger = logging.getLogger(f"hijacksim.{stage}.{run_id}")
    logger.setLevel(min(logging.INFO, console_level()))
    logger.propagate = False
    # I close and drop old handlers so calling this twice doesn't print every line twice
    # or keep the old log file open.
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)
    fmt = logging.Formatter(f"%(asctime)s | %(levelname)s | {stage} | {run_id} | %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(console_level())
    console.setFormatter(fmt)
    logger.addHandler(console)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        if logger in _FILE_LOGGERS:
            _FILE_LOGGERS.remove(logger)
        _FILE_LOGGERS.append(logger)
    if not _HOOK_INSTALLED:
        sys.excepthook = _excepthook
        _HOOK_INSTALLED = True
    return logger
