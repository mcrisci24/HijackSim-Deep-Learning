"""Frame check after the trial: item plan, frame choice on the sealed clock, answer rules, gates, lock and score.
Synthetic only; nothing here reads a real video or Mark's answers."""
import numpy as np
import pytest

fcm = pytest.importorskip("repairbench.adapters.roadedge_framecheck")


def _ev(seg, side, start, end, launch="L1", source="timed"):
    return {"launch": launch, "attempt": 0, "side": side, "segment": seg, "start": start, "start_range": [start, start],
            "end": end, "end_range": [end, end], "note": None, "end_source": source}


def test_plan_has_targets_start_controls_and_matched_controls():
    events = [_ev("A", "right", 100.0, 104.0), _ev("B", "right", 200.0, 201.0), _ev("C", "left", 300.0, 302.0),
              _ev("D", "right", 400.0, 410.0, source="reset")]
    flagged = [{"segment": "A", "side": "right", "alerts": [101.5, 102.0, 102.5], "timing_error_s": 1.5}]
    items = fcm.plan_items(events, flagged)
    kinds = [i["kind"] for i in items]
    assert kinds.count("target") == 1 and kinds.count("start control") == 1 and kinds.count("matched control") == 2
    t = next(i for i in items if i["kind"] == "target")
    s = next(i for i in items if i["kind"] == "start control")
    assert t["t"] == 101.5 and s["t"] == 100.0
    for m in (i for i in items if i["kind"] == "matched control"):       # same time after the start as the target
        assert m["offset_s"] == 1.5 and m["segment"] in ("B", "C")         # reset crossings are not used


def test_plan_refuses_an_alert_that_is_not_the_matched_one():
    events = [_ev("A", "right", 100.0, 104.0)]
    with pytest.raises(ValueError):
        fcm.plan_items(events, [{"segment": "A", "side": "right", "alerts": [101.5], "timing_error_s": 1.2}])


def test_frames_cover_the_whole_half_second_and_end_nearest_the_moment():
    stamps = np.round(np.arange(1000.0, 1010.0, 0.05), 3)
    stamps = np.delete(stamps, [41, 42])                                  # a 0.15-s gap, as captures sometimes have
    i0, i1 = fcm.frames_for(stamps, 1002.01, 0.0)
    assert abs(stamps[i1] - 1002.0) < 1e-9                                # nearest frame to 1002.01
    assert stamps[i0] <= 1002.01 - 0.5 and stamps[i0 + 1] > 1002.01 - 0.5
    assert fcm.segment_delta(stamps, 1000.02) == pytest.approx(0.03)


def test_outcomes_follow_the_rules():
    assert fcm.target_outcome("yes", "yes") == "stands"
    assert fcm.target_outcome("no", "yes") == "stands"                  # ended within the half-second: still counts
    assert fcm.target_outcome("unclear", "yes") == "stands"
    assert fcm.target_outcome("no", "no") == "fails"
    assert fcm.target_outcome("no", "unclear") == "unresolved"
    assert fcm.target_outcome("yes", "no").startswith("unresolved")     # a new crossing inside the half-second
    a = [10.0, 10.5, 11.0, 11.5, 12.0]
    assert fcm.alert_outcomes("no", "no", a) == ["false"] * 5
    assert fcm.alert_outcomes("yes", "yes", a) == ["matched", "matched", "unresolved", "unresolved", "unresolved"]
    assert fcm.alert_outcomes("no", "yes", a) == ["matched", "false", "false", "false", "false"]
    assert fcm.alert_outcomes("unclear", "unclear", a) == ["unresolved"] * 5
    assert fcm.alert_outcomes("yes", "yes", [10.0, 10.7]) == ["matched", "unresolved"]   # not 0.5 s apart


def test_gates_turn_untrusted_answers_unclear():
    assert fcm._trusted("no", trust_yes=True, trust_no=False) == "unclear"
    assert fcm._trusted("yes", trust_yes=False, trust_no=True) == "unclear"
    assert fcm._trusted("yes", trust_yes=True, trust_no=False) == "yes"


def test_known_answers_come_only_from_the_labels():
    own = _ev("B", "right", 200.0, 201.0)
    events = [own, _ev("E", "right", 205.0, 206.0)]
    inside = fcm.expected_answers({"kind": "matched control", "launch": "L1", "t": 201.9},
                                  np.array([201.4, 201.9]), events, own)
    early = fcm.expected_answers({"kind": "matched control", "launch": "L1", "t": 201.3},
                                 np.array([200.8, 201.3]), events, own)
    assert inside == ["no", "no"] and early is None                      # before the recorded return: descriptive
    start = fcm.expected_answers({"kind": "start control", "launch": "L1", "t": 205.0},
                                 np.array([204.5, 205.004]), events, events[1])
    assert start == ["yes", "no"]
    near = [events[1], _ev("F", "left", 203.0, 204.7)]                   # another crossing in that half-second
    start = fcm.expected_answers({"kind": "start control", "launch": "L1", "t": 205.0},
                                 np.array([204.5, 205.004]), near, near[0])
    assert start == ["yes", None]


def test_answers_reader_refuses_bad_values_missing_and_repeated(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("item,final_frame_past,half_second_past,notes\nF01,yes,no,\nF02,maybe,no,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        fcm.read_answers(p, ["F01", "F02"])
    p.write_text("item,final_frame_past,half_second_past,notes\nF01,yes,no,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        fcm.read_answers(p, ["F01", "F02"])
    p.write_text("item,final_frame_past,half_second_past,notes\nF01,yes,no,\nF01,no,no,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        fcm.read_answers(p, ["F01"])
    p.write_text("item,final_frame_past,half_second_past,notes\nF01, Yes ,UNCLEAR,x\n", encoding="utf-8")
    assert fcm.read_answers(p, ["F01"])[0]["final_frame_past"] == "yes"


def _case(tmp_path, answers):
    """A tiny case: 1 target (2 alerts), 9 start controls, 1 known-inside control, sealed answers."""
    from repairbench.io import write_json_atomic
    case = tmp_path / "case"
    items = [{"item": "F01", "kind": "target", "segment": "A", "launch": "L1", "alerts": [10.0, 10.5], "expected": None}]
    items += [{"item": f"F{n:02d}", "kind": "start control", "segment": "A", "launch": "L1", "expected": ["yes", "no"]}
              for n in range(2, 11)]
    items += [{"item": "F11", "kind": "matched control", "segment": "B", "launch": "L1", "expected": ["no", "no"]}]
    write_json_atomic(case / "withheld" / "frame_check_key.json", {"items": items})
    p = tmp_path / "answers.csv"
    p.write_text("item,final_frame_past,half_second_past,notes\n" + "\n".join(answers) + "\n", encoding="utf-8")
    return case, p


def test_score_refuses_before_lock_and_runs_once(tmp_path):
    rows = ["F01,yes,yes,"] + [f"F{n:02d},yes,no," for n in range(2, 11)] + ["F11,no,no,"]
    case, p = _case(tmp_path, rows)
    with pytest.raises(RuntimeError):
        fcm.score(case)
    fcm.lock_answers(case, p)
    r = fcm.score(case)
    assert r["height_roll_self_recovering"]["confirmed"] == 1 and r["calibration"]["trust_no"]
    assert r["height_roll_alerts_on_those_crossings"]["matched"] == 2
    with pytest.raises(RuntimeError):
        fcm.score(case)


def test_failed_under_reading_gate_turns_a_fail_into_unresolved(tmp_path):
    rows = ["F01,no,no,"] + [f"F{n:02d},unclear,no," for n in range(2, 11)] + ["F11,no,no,"]
    case, p = _case(tmp_path, rows)
    fcm.lock_answers(case, p)
    r = fcm.score(case)
    assert not r["calibration"]["trust_no"] and r["targets"][0]["outcome"] == "unresolved"
    assert r["height_roll_self_recovering"]["range"] == [0, 1]


def test_over_reading_gate_turns_a_stand_into_unresolved(tmp_path):
    rows = ["F01,yes,yes,"] + [f"F{n:02d},yes,no," for n in range(2, 11)] + ["F11,yes,no,"]
    case, p = _case(tmp_path, rows)
    fcm.lock_answers(case, p)
    r = fcm.score(case)
    assert not r["calibration"]["trust_yes"] and r["targets"][0]["outcome"] == "unresolved"
