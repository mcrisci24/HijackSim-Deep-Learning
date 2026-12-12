"""Tests for the Gold split rules on small hand-made sessions."""
import numpy as np
import pandas as pd

from hijacksim.gold.split import is_val_unit, purge_mask, shifted_steering, split_session

CFG = {
    "split": {"val_every": 5, "val_offset": 3, "min_complete_laps": 3, "block_seconds": 1.0,
              "purge_frames": 2},
    "labels": {"max_shift": 2},
}


def session(laps=8, per_lap=10, complete=True):
    # laps 0..laps, 10 frames each; lap 0 and the last lap are partial like a real session
    n = (laps + 1) * per_lap
    lap = np.repeat(np.arange(laps + 1), per_lap)
    return pd.DataFrame({
        "frame_idx": np.arange(n), "segment_id": 0, "keep": True,
        "lap_id": lap, "lap_complete": (lap > 0) & (lap < laps) if complete else False,
        "t_frame_recv": np.arange(n) * 0.05, "cmd_steering": np.arange(n) / 100.0,
    })


def test_val_units_follow_every_and_offset():
    u = np.arange(15)
    elig = np.ones(15, dtype=bool)
    assert np.flatnonzero(is_val_unit(u, elig, 5, 3)).tolist() == [3, 8, 13]
    elig[8] = False
    assert np.flatnonzero(is_val_unit(u, elig, 5, 3)).tolist() == [3, 13]


def test_whole_laps_go_to_one_split_and_partials_stay_in_train():
    df, info = split_session(session(), CFG)
    assert info["unit_kind"] == "lap"
    assert info["val_units"] == [3]          # lap 8 is the partial last lap, so it can't be val
    for _, g in df.groupby("unit"):
        assert len(set(g["split"]) - {"purged"}) == 1   # never train and val in one lap
    assert (df.loc[df["unit"] == 3, "split"] == "val").all()
    assert (df.loc[df["unit"].isin([0, 8]), "split"] != "val").all()


def test_training_frames_next_to_validation_are_purged():
    df, _ = split_session(session(), CFG)
    # lap 3 = frames 30..39, gap 2 -> frames 28, 29, 40, 41 purged
    assert df.loc[df["split"] == "purged", "frame_idx"].tolist() == [28, 29, 40, 41]


def test_purge_mask_handles_no_validation():
    fi = np.arange(5)
    assert not purge_mask(fi, np.ones(5, bool), np.zeros(5, bool), 3).any()


def test_short_sessions_fall_back_to_time_blocks():
    df, info = split_session(session(laps=2, complete=False), CFG)
    assert info["unit_kind"] == "time_block"
    assert set(df["split"]) >= {"train"}


def test_shifted_labels_use_dropped_frames_but_never_cross_a_pause():
    df = session(laps=1)
    df.loc[5, "keep"] = False            # dropped frame still supplies a later label
    df.loc[10:, "segment_id"] = 1        # pause after frame 9
    sh = shifted_steering(df, 2)
    assert sh[1][4] == df.loc[5, "cmd_steering"]
    assert np.isnan(sh[1][9])            # frame 10 is after the pause
    assert sh[0][9] == df.loc[9, "cmd_steering"]
