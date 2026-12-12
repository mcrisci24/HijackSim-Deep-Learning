"""Tests for the Silver cleaning rules on small hand-made sessions."""
import numpy as np
import pandas as pd

from hijacksim.silver.rules import after_event, apply_rules, lap_ids

CFG = {
    "rules": {"min_speed": 0.1, "after_hit_frames": 2, "after_reset_frames": 2,
              "max_frame_gap_s": 0.1, "image_size": [160, 120]},
    "off_road_abs_cte": {"default": 8.0, "mountain_track": 10.0},
    "obstacle_zones": [{"session": "S1", "track": "generated_track", "node_min": 5, "node_max": 6,
                        "reason": "test"}],
    "road_end_node": {"generated_roads": 9},
    "cte_faults": [{"session": "S1", "track": "generated_roads", "frame_min": 0, "frame_max": 2,
                    "reason": "test"}],
}


def make(n=12, **over):
    # A clean session: moving, centred, one segment, steady 20 Hz, unique frames.
    df = pd.DataFrame({
        "frame_idx": range(n), "segment_id": 0, "reset_index": 0, "speed": 1.0, "cte": 0.0,
        "hit": "none", "activeNode": range(n), "totalNodes": 100, "sha256": [f"h{i}" for i in range(n)],
        "t_frame_recv": np.arange(n) * 0.05, "telemetry_seq": range(n), "cmd_throttle": 0.3,
        "frame_ok": True,
    })
    for k, v in over.items():
        df[k] = v
    return df


def test_clean_session_keeps_everything():
    out = apply_rules(make(), "generated_track", "S0", CFG)
    assert out["keep"].all()
    assert (out["drop_reasons"] == "").all()


def test_not_moving_and_bad_frame_dropped():
    df = make()
    df.loc[3, "speed"] = 0.05
    df.loc[4, "frame_ok"] = False
    out = apply_rules(df, "generated_track", "S0", CFG)
    assert out.loc[3, "drop_reasons"] == "not_moving"
    assert out.loc[4, "drop_reasons"] == "bad_frame"
    assert out["keep"].sum() == 10


def test_hit_drops_the_hit_and_the_next_frames_in_the_same_segment():
    df = make()
    df.loc[2, "hit"] = "Line01"
    out = apply_rules(df, "generated_track", "S0", CFG)
    assert out.loc[2, "drop_reasons"] == "hit"
    assert out.loc[3, "drop_reasons"] == "after_hit"
    assert out.loc[4, "drop_reasons"] == "after_hit"
    assert out.loc[5, "keep"]


def test_after_event_stops_at_segment_boundary():
    ev = np.array([0, 1, 0, 0, 0], dtype=bool)
    seg = np.array([0, 0, 0, 1, 1])
    assert after_event(ev, seg, 5).tolist() == [False, False, True, False, False]


def test_reset_drops_start_line_frames():
    df = make()
    df.loc[6:, "reset_index"] = 1
    out = apply_rules(df, "generated_track", "S0", CFG)
    assert out.loc[5, "keep"]
    assert out.loc[6, "drop_reasons"] == "after_reset"
    assert out.loc[7, "drop_reasons"] == "after_reset"
    assert out.loc[8, "keep"]


def test_off_road_limit_is_per_track():
    df = make()
    df.loc[1, "cte"] = 9.0
    assert "off_road" in apply_rules(df, "generated_track", "S0", CFG).loc[1, "drop_reasons"]
    assert apply_rules(df, "mountain_track", "S0", CFG).loc[1, "keep"]


def test_obstacle_zone_only_hits_its_own_session():
    out = apply_rules(make(), "generated_track", "S1", CFG)
    assert out.loc[out["activeNode"].isin([5, 6]), "drop_reasons"].eq("obstacle_zone").all()
    assert out["keep"].sum() == 10
    assert apply_rules(make(), "generated_track", "S2", CFG)["keep"].all()


def test_duplicate_image_and_gaps():
    df = make()
    df.loc[5, "sha256"] = "h4"
    df.loc[8:, "t_frame_recv"] += 0.5
    df.loc[10:, "telemetry_seq"] += 3
    out = apply_rules(df, "generated_track", "S0", CFG)
    assert out.loc[5, "drop_reasons"] == "duplicate_image"
    assert "time_gap" in out.loc[8, "flags"] and out.loc[8, "keep"]
    assert "seq_gap" in out.loc[10, "flags"]


def test_laps_from_node_wraparound():
    nodes = [90, 95, 99, 0, 5, 50, 98, 1, 2]
    assert lap_ids(np.array(nodes), 100).tolist() == [0, 0, 0, 1, 1, 1, 1, 2, 2]
    # a wobble back and forth near one node is not a lap
    assert lap_ids(np.array([50, 49, 50, 49]), 100).max() == 0


def test_partial_laps_flagged():
    nodes = [90, 99, 0, 50, 99, 0, 10]
    df = make(n=7, activeNode=nodes)
    out = apply_rules(df, "generated_track", "S0", CFG)
    assert out["lap_complete"].tolist() == [False, False, True, True, True, False, False]
    assert out["keep"].all()  # partial laps are flagged, not dropped


def test_road_end_drops_the_last_nodes_only_on_its_track():
    out = apply_rules(make(), "generated_roads", "S0", CFG)
    assert out.loc[out["activeNode"] >= 9, "drop_reasons"].eq("road_end").all()
    assert out.loc[out["activeNode"] < 9, "keep"].all()
    assert apply_rules(make(), "generated_track", "S0", CFG)["keep"].all()


def test_cte_fault_skips_off_road_only_in_its_stretch():
    out = apply_rules(make(cte=50.0), "generated_roads", "S1", CFG)
    assert out.loc[:2, "keep"].all() and out.loc[:2, "flags"].str.contains("cte_unreliable").all()
    assert out.loc[3:8, "drop_reasons"].eq("off_road").all()
    other = apply_rules(make(cte=50.0), "generated_roads", "S0", CFG)   # other session: no exception
    assert not other["keep"].any()
