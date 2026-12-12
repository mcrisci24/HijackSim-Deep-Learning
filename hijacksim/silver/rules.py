"""Silver cleaning rules. Pure functions on one session's table, so I can unit-test them.

Each rule either DROPS a frame (it goes in `drop_reasons`) or FLAGS it (kept, but noted in
`flags`). A frame can hit several rules; I keep all reasons so the report can count them.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Drop reasons in the order I report them. Order doesn't change the result.
DROP_REASONS = ["bad_frame", "not_moving", "hit", "after_hit", "after_reset",
                "off_road", "obstacle_zone", "road_end", "duplicate_image"]
FLAGS = ["time_gap", "seq_gap", "brake_or_reverse", "partial_lap", "cte_unreliable"]


def lap_ids(nodes: np.ndarray, total: int) -> np.ndarray:
    """Lap number for every frame, counted from activeNode wrap-arounds.

    Lap 0 = frames before the first finish-line crossing. A wrap is a jump from the
    last 20% of the track to the first 20%, so a wobble around one node isn't a lap.
    I don't use the sim's lap_count: it also counts unrecorded practice laps.
    """
    nodes = np.asarray(nodes)
    wraps = np.zeros(len(nodes), dtype=int)
    if len(nodes) > 1:
        wraps[1:] = (nodes[:-1] >= 0.8 * total) & (nodes[1:] <= 0.2 * total)
    return np.cumsum(wraps)


def after_event(event: np.ndarray, segment: np.ndarray, n_after: int) -> np.ndarray:
    """True for the n_after frames following each event, inside the same segment.

    The event frame itself is not included (it gets its own reason).
    """
    out = np.zeros(len(event), dtype=bool)
    for i in np.flatnonzero(event):
        j = i + 1
        while j < len(event) and j <= i + n_after and segment[j] == segment[i]:
            out[j] = True
            j += 1
    return out


def apply_rules(df: pd.DataFrame, track: str, session: str, cfg: dict[str, Any]) -> pd.DataFrame:
    """Add lap_id, lap_complete, drop_reasons, flags and keep to one session's frames.

    Inputs:  df with Bronze columns (one row per frame, in frame order), the track and
             session id, and the parsed configs/silver.toml.
    Outputs: a copy of df with the new columns. Nothing is removed here.
    """
    r = cfg["rules"]
    df = df.sort_values("frame_idx").reset_index(drop=True).copy()
    n = len(df)
    seg = df["segment_id"].to_numpy()
    same_seg = np.r_[False, seg[1:] == seg[:-1]]

    drops: dict[str, np.ndarray] = {}
    drops["bad_frame"] = ~df["frame_ok"].to_numpy(dtype=bool)
    drops["not_moving"] = df["speed"].to_numpy() < r["min_speed"]

    hit = (df["hit"].fillna("none") != "none").to_numpy()
    drops["hit"] = hit
    drops["after_hit"] = after_event(hit, seg, r["after_hit_frames"]) & ~hit

    reset_idx = df["reset_index"].to_numpy()
    reset_event = np.r_[False, reset_idx[1:] != reset_idx[:-1]]
    # The first frame after a reset is itself the car on the start line, so I count it too.
    drops["after_reset"] = reset_event | after_event(reset_event, seg, r["after_reset_frames"] - 1)

    limits = cfg["off_road_abs_cte"]
    limit = limits.get(track, limits["default"])
    # Listed stretches where the sim's track progress was stuck, so cte is measured from the
    # wrong node. The images show the car on the road, so I don't judge off-road there.
    frame_idx = df["frame_idx"].to_numpy()
    cte_bad = np.zeros(n, dtype=bool)
    for f in cfg.get("cte_faults", []):
        if f["session"] == session and f["track"] == track:
            cte_bad |= (frame_idx >= f["frame_min"]) & (frame_idx <= f["frame_max"])
    drops["off_road"] = (np.abs(df["cte"].to_numpy()) > limit) & ~cte_bad

    zone = np.zeros(n, dtype=bool)
    nodes = df["activeNode"].to_numpy()
    for z in cfg.get("obstacle_zones", []):
        if z["session"] == session and z["track"] == track:
            zone |= (nodes >= z["node_min"]) & (nodes <= z["node_max"])
    drops["obstacle_zone"] = zone

    # On a road that ends (generated_roads), the last stretch shows the end of the road and the
    # driver braking for it. That isn't lane-keeping, so I drop it from the listed node on.
    end_node = cfg.get("road_end_node", {}).get(track)
    drops["road_end"] = (nodes >= end_node) if end_node is not None else np.zeros(n, dtype=bool)

    sha = df["sha256"].to_numpy()
    drops["duplicate_image"] = np.r_[False, sha[1:] == sha[:-1]] & same_seg

    flags: dict[str, np.ndarray] = {}
    dt = np.r_[0.0, np.diff(df["t_frame_recv"].to_numpy())]
    flags["time_gap"] = same_seg & (dt > r["max_frame_gap_s"])
    dseq = np.r_[1, np.diff(df["telemetry_seq"].to_numpy())]
    flags["seq_gap"] = same_seg & (dseq != 1)
    flags["brake_or_reverse"] = df["cmd_throttle"].to_numpy() < 0
    flags["cte_unreliable"] = cte_bad

    total = int(df["totalNodes"].iloc[0])
    laps = lap_ids(nodes, total)
    last = laps.max() if n else 0
    # A lap is complete only if I saw both of its ends: lap 0 and the last lap are partial.
    complete = (laps > 0) & (laps < last)
    flags["partial_lap"] = ~complete

    df["lap_id"] = laps
    df["lap_complete"] = complete
    df["drop_reasons"] = _join(drops, DROP_REASONS, n)
    df["flags"] = _join(flags, FLAGS, n)
    df["keep"] = df["drop_reasons"] == ""
    return df


def _join(masks: dict[str, np.ndarray], order: list[str], n: int) -> list[str]:
    out = [[] for _ in range(n)]
    for name in order:
        for i in np.flatnonzero(masks[name]):
            out[i].append(name)
    return [";".join(x) for x in out]
