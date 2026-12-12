"""Gold split rules: pure functions on one session's Silver table, so I can unit-test them.

A session's frames are grouped into units (complete laps, or time blocks for roads that don't
loop). Whole units go to train or validation, never single frames, and training frames right
next to validation frames are purged.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def assign_units(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, str]:
    """Return (unit id per frame, whether that unit can be validation, unit kind).

    By lap when the session has enough complete laps: unit = lap_id, and only complete
    laps are eligible for validation (the partial laps at each end stay in training).
    Otherwise by time block: unit = whole `block_seconds` since the session's first frame.
    """
    s = cfg["split"]
    complete_laps = df.loc[df["lap_complete"], "lap_id"].unique()
    if len(complete_laps) >= s["min_complete_laps"]:
        units = df["lap_id"].to_numpy()
        eligible = df["lap_complete"].to_numpy(dtype=bool)
        return units, eligible, "lap"
    t = df["t_frame_recv"].to_numpy()
    units = np.floor((t - t.min()) / s["block_seconds"]).astype(int)
    last = units.max()
    # The last block is usually short, so I keep it in training like a partial lap.
    eligible = units < last
    return units, eligible, "time_block"


def is_val_unit(unit: np.ndarray, eligible: np.ndarray, every: int, offset: int) -> np.ndarray:
    """Validation if the unit is eligible and unit = offset, offset + every, offset + 2*every, ..."""
    unit = np.asarray(unit)
    return eligible & (unit >= offset) & ((unit - offset) % every == 0)


def purge_mask(frame_idx: np.ndarray, is_train: np.ndarray, is_val: np.ndarray, gap: int) -> np.ndarray:
    """True for training frames within `gap` frames of any validation frame (same session)."""
    val_idx = np.sort(np.asarray(frame_idx)[is_val])
    out = np.zeros(len(frame_idx), dtype=bool)
    if len(val_idx) == 0 or gap <= 0:
        return out
    fi = np.asarray(frame_idx)
    pos = np.searchsorted(val_idx, fi)
    left = val_idx[np.clip(pos - 1, 0, len(val_idx) - 1)]
    right = val_idx[np.clip(pos, 0, len(val_idx) - 1)]
    dist = np.minimum(np.abs(fi - left), np.abs(fi - right))
    return is_train & (dist <= gap)


def shifted_steering(df_all: pd.DataFrame, max_shift: int) -> dict[int, pd.Series]:
    """Steering command k frames later, for every Silver frame of ONE session (kept or not).

    I shift on the full Silver table because the later command is a real label even if that
    later frame's image was dropped. NaN if the later frame is missing or in another segment.
    Returns {k: Series indexed by frame_idx}.
    """
    d = df_all.sort_values("frame_idx")
    fi = d["frame_idx"].to_numpy()
    seg = d["segment_id"].to_numpy()
    steer = d["cmd_steering"].to_numpy(dtype=float)
    pos_of = {f: i for i, f in enumerate(fi)}
    out = {}
    for k in range(max_shift + 1):
        vals = np.full(len(fi), np.nan)
        for i, f in enumerate(fi):
            j = pos_of.get(f + k)
            if j is not None and seg[j] == seg[i]:
                vals[i] = steer[j]
        out[k] = pd.Series(vals, index=fi)
    return out


def split_session(df_all: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict]:
    """Split one session. Input: its full Silver table. Output: kept frames with split columns.

    Columns added: unit, unit_kind, split ("train" / "val" / "purged"), steer_shift_0..K.
    """
    s = cfg["split"]
    shifts = shifted_steering(df_all, cfg["labels"]["max_shift"])
    df = df_all[df_all["keep"]].sort_values("frame_idx").reset_index(drop=True).copy()
    units, eligible, kind = assign_units(df, cfg)
    val = is_val_unit(units, eligible, s["val_every"], s["val_offset"])
    train = ~val
    purged = purge_mask(df["frame_idx"].to_numpy(), train, val, s["purge_frames"])
    df["unit"] = units
    df["unit_kind"] = kind
    df["split"] = np.where(val, "val", np.where(purged, "purged", "train"))
    for k, ser in shifts.items():
        df[f"steer_shift_{k}"] = ser.reindex(df["frame_idx"]).to_numpy()
    info = {"unit_kind": kind, "units": int(len(np.unique(units))),
            "val_units": sorted(int(u) for u in np.unique(units[val]))}
    return df, info
