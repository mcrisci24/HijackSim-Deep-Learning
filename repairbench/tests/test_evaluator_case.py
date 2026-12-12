"""The evaluator case: the replayed rules, the blinded scoring, and the sealed decision rule."""
import json
from pathlib import Path

import pytest

he = pytest.importorskip("repairbench.adapters.hijacksim_evaluator")

EV = {"off_road_abs_cte": 8.0, "offroad_frames": 10, "stuck_frames": 60, "stuck_speed": 0.05,
      "wrong_way_frames": 40, "node_moves_to_trust": 2}


def _rows(ctes, speeds=None, reset_index=0, t0=0.0, node0=0):
    speeds = speeds or [0.4] * len(ctes)
    return [{"reset_index": reset_index, "t_frame_recv": t0 + 0.05 * i, "cmd_steering": 0.0, "file": f"f{i}.png",
             "telemetry": {"activeNode": node0 + i // 5, "totalNodes": 108, "cte": c, "speed": s}}
            for i, (c, s) in enumerate(zip(ctes, speeds))]


def test_off_road_needs_ten_trusted_frames_beyond_the_limit():
    assert he.replay_evaluator(_rows([9.0] * 9 + [0.0] * 30), EV) == []
    f = he.replay_evaluator(_rows([0.0] * 20 + [9.0] * 10 + [0.0] * 5), EV)
    assert [x["cause"] for x in f] == ["off_road"] and f[0]["frame"] == 29


def test_untrusted_frames_do_not_count():
    rows = _rows([9.0] * 12)
    for r in rows:
        r["telemetry"]["activeNode"] = 0          # the node never moves, so cte is never trusted
    assert he.replay_evaluator(rows, EV) == []


def test_stuck_and_the_two_views():
    rows = _rows([0.0] * 70, speeds=[0.0] * 70)
    assert [x["cause"] for x in he.replay_evaluator(rows, EV)] == ["stuck"]
    lower = {**EV, "off_road_abs_cte": 3.0}
    many = _rows([0.0] * 20 + [4.0] * 10 + [0.0] * 20 + [4.0] * 10)
    assert len(he.replay_evaluator(many, lower, first_only=True)) == 1
    assert len(he.replay_evaluator(many, lower, first_only=False)) == 2


def _launch(tmp_path, name, rows):
    d = tmp_path / name
    d.mkdir()
    (d / "telemetry.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return d


def _clip(d, cid, rows, first, split="evaluation"):
    panels = [{"panel": k + 1, "frame": first + 10 * k, "t": rows[first + 10 * k]["t_frame_recv"]} for k in range(12)]
    return {"clip_id": cid, "launch": d.name, "launch_path": str(d), "split": split, "panels": panels}


def test_misses_false_alarms_and_time_to_flag(tmp_path):
    dep = _rows([0.0] * 60 + [min(10.0, 0.2 * k) for k in range(80)])          # leaves slowly; crosses 8.0 at k = 41
    dd = _launch(tmp_path, "dep", dep)
    calm = _rows([5.0] * 150)                                                    # big |cte|, never flagged at 8.0
    dc = _launch(tmp_path, "calm", calm)
    clips = [_clip(dd, "AAAA", dep, 20), _clip(dc, "BBBB", calm, 10)]
    labels = {"AAAA": {"label": "yes", "first_off_panel": 6}, "BBBB": {"label": "no", "first_off_panel": None}}
    cur = he.evaluate_clips(clips, labels, EV, 5.0)
    assert cur["departures"] == 1 and cur["missed"] == [] and cur["false_alarms"] == []
    onset = dep[20 + 50]["t_frame_recv"]
    assert cur["time_to_flag_s"][0] == pytest.approx(dep[60 + 41 + 9]["t_frame_recv"] - onset)
    alt = he.evaluate_clips(clips, labels, {**EV, "off_road_abs_cte": 4.0}, 5.0)
    assert alt["false_alarms"] == ["BBBB"] and alt["time_to_flag_s"][0] < cur["time_to_flag_s"][0]


def test_decision_rule_branches():
    ok = {"departures": 4, "missed": [], "median_time_to_flag_s": 0.6, "false_alarms": [], "unclear": 0}
    slow = {**ok, "median_time_to_flag_s": 2.0}
    assert he.decide(ok, {**ok, "departures": 2}, None, 20, 0)[0] == "collect specific missing evidence"
    assert he.decide(ok, ok, None, 20, 0)[0] == "keep the evaluator"
    assert he.decide(slow, slow, None, 20, 0)[0] == "collect specific missing evidence"
    assert he.decide(slow, slow, {**ok, "median_time_to_flag_s": 1.0}, 20, 0)[0] == "advance the change to a fresh trial"
    assert he.decide(slow, slow, {**ok, "median_time_to_flag_s": 1.0, "false_alarms": ["X"]}, 20, 0)[0] == "keep the evaluator"
    assert he.decide(ok, ok, None, 20, 5)[0] == "collect specific missing evidence"


def test_labels_are_checked_before_scoring(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_text("clip_id,left_drivable_surface,first_off_panel,notes\nAAAA,yes,,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        he.read_labels(p, ["AAAA"])                          # a 'yes' needs a panel
    p.write_text("clip_id,left_drivable_surface,first_off_panel,notes\nAAAA,maybe,,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        he.read_labels(p, ["AAAA"])
    with pytest.raises(ValueError):
        he.read_labels(p, ["AAAA", "BBBB"])                  # a clip without a label


def test_the_instructions_show_no_telemetry_or_verdict():
    text = he.INSTRUCTIONS.lower()
    assert "unclear" in text and "first_off_panel" in text
    assert not any(w in text for w in ("cte", "8.0", "stuck", "intervention", "flag"))
