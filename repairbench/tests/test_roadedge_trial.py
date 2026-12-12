"""Road-edge trial v3: segments, joining crossings across clips, matching rules, and the launch bootstrap.
Synthetic only; nothing here launches, cuts video or computes a real alert."""
import pytest

rt = pytest.importorskip("repairbench.adapters.roadedge_trial")
from repairbench import cli  # noqa: E402

BASE = {"start_s": None, "end_s": None, "end_after_clip": False, "start_range": None, "end_range": None,
        "hidden": [], "notes": ""}


def _key():
    return [{"segment_id": "A", "launch": "L01", "attempt": 0, "index": 0, "core": [0.0, 20.0], "clip": [0.0, 22.0]},
            {"segment_id": "B", "launch": "L01", "attempt": 0, "index": 1, "core": [20.0, 40.0], "clip": [18.0, 42.0]}]


def test_segments_cover_each_attempt_and_never_cross_a_reset():
    segs = rt.plan_segments([(0.0, 70.0), (70.1, 185.0)])
    cores = [s["core"] for s in segs if s["attempt"] == 0]
    assert cores == [[0.0, 20.0], [20.0, 40.0], [40.0, 60.0], [60.0, 70.0]]
    for s in segs:
        a0, a1 = [(0.0, 70.0), (70.1, 185.0)][s["attempt"]]
        assert a0 <= s["clip"][0] and s["clip"][1] <= a1                 # no clip shows the reset
    assert segs[4]["clip"][0] == 70.1 and segs[0]["clip"] == [0.0, 22.0]


def test_crossing_spanning_two_clips_is_counted_once():
    labels = [dict(BASE, segment_id="A", event="crossing", side="right", start_s=18.0, end_after_clip=True),
              dict(BASE, segment_id="B", event="continuing", side="right", end_s=3.5)]
    j = rt.join_events(_key(), labels)
    assert len(j["events"]) == 1 and j["events"][0]["start"] == 18.0 and j["events"][0]["end"] == 21.5
    assert not j["problems"]


def test_a_crossing_seen_in_a_lead_in_is_not_counted_twice():
    labels = [dict(BASE, segment_id="A", event="crossing", side="right", start_s=18.0, end_s=19.0),
              dict(BASE, segment_id="B", event="crossing", side="right", start_s=0.0, end_s=1.0)]  # 18.0 in B's BEFORE
    j = rt.join_events(_key(), labels)
    assert len(j["events"]) == 1 and j["problems"]


def test_alert_after_half_a_second_is_detected_but_late():
    labels = [dict(BASE, segment_id="A", event="crossing", side="right", start_s=18.0, end_after_clip=True),
              dict(BASE, segment_id="B", event="continuing", side="right", end_s=3.5)]
    j = rt.join_events(_key(), labels)
    m = rt.match(j["events"], [{"t": 19.0, "side": "right"}], j["ambiguous"])
    e = m["events"][0]
    assert e["detected"] and e["late"] and e["timing_error_s"] == 1.0 and not m["false_alerts"]
    m = rt.match(j["events"], [{"t": 18.3, "side": "right"}], j["ambiguous"])
    assert m["events"][0]["detected"] and not m["events"][0]["late"]


def test_duplicates_false_alerts_wrong_side_and_ambiguous():
    labels = [dict(BASE, segment_id="A", event="crossing", side="right", start_s=5.0, end_s=8.0, hidden=[(14.0, 15.0)]),
              dict(BASE, segment_id="B", event="none")]
    j = rt.join_events(_key(), labels)
    alerts = [{"t": 6.0, "side": "right"}, {"t": 7.0, "side": "right"},      # match + duplicate
              {"t": 6.0, "side": "left"},                                    # wrong side: false
              {"t": 14.8, "side": "right"},                                  # in a hidden interval: excluded
              {"t": 30.0, "side": "right"}]                                  # nothing there: false
    m = rt.match(j["events"], alerts, j["ambiguous"])
    assert m["events"][0]["detected"] and m["events"][0]["duplicates"] == 1
    assert len(m["false_alerts"]) == 2 and len(m["excluded_alerts"]) == 1


def test_labels_reader_refuses_missing_segments(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_text(",".join(rt.LABEL_COLUMNS) + "\nA,none,,,,,,,,,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        rt.read_labels(p, ["A", "B"])
    p.write_text(",".join(rt.LABEL_COLUMNS) + "\nA,crossing,right,5,after_clip,,,,,,\nB,continuing,right,,2.5,,,,,,\n",
                 encoding="utf-8")
    labs = rt.read_labels(p, ["A", "B"])
    assert labs[0]["end_after_clip"] and labs[1]["end_s"] == 2.5


def test_launch_bootstrap_resamples_launches():
    ci = rt.launch_bootstrap([(1, 2), (0, 1), (2, 2), (1, 1)], 500, 1)
    assert 0.0 <= ci[0] <= ci[1] <= 1.0


def test_trial_dry_run_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("REPAIRBENCH_OUT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Exception):
        cli.main(["hijacksim", "surface-trial-dry-run", "--case", "c9"])  # no capture evidence in an empty case
    assert list(tmp_path.rglob("*")) == []


def _rows(tmp_path, lines):
    p = tmp_path / "labels.csv"
    p.write_text("\n".join([",".join(rt.LABEL_COLUMNS)] + lines) + "\n", encoding="utf-8")
    return rt.read_labels(p, ["A", "B"])


def test_case1_end_visible_in_after_is_taken_from_a(tmp_path):
    labels = _rows(tmp_path, ["A,crossing,right,18.00,21.50,,,,,,", "B,continuing,right,,3.50,,,,,,"])
    j = rt.join_events(_key(), labels)
    assert [(e["start"], e["end"]) for e in j["events"]] == [(18.0, 21.5)] and not j["problems"]


def test_case2_crossing_beyond_a_visible_clip_counted_once_with_b_end(tmp_path):
    labels = _rows(tmp_path, ["A,crossing,right,18.00,after_clip,,,,,,", "B,continuing,right,,5.00,,,,,,"])
    j = rt.join_events(_key(), labels)
    assert [(e["start"], e["end"]) for e in j["events"]] == [(18.0, 23.0)] and not j["problems"]


def test_disagreeing_ends_use_the_owner_and_are_reported(tmp_path):
    labels = _rows(tmp_path, ["A,crossing,right,18.00,21.50,,,,,,", "B,continuing,right,,4.20,,,,,,"])
    j = rt.join_events(_key(), labels)
    assert j["events"][0]["end"] == 21.5 and any("disagree" in p for p in j["problems"])


def test_orphan_continuing_row_becomes_an_ambiguous_crossing(tmp_path):
    labels = _rows(tmp_path, ["A,none,,,,,,,,,", "B,continuing,right,,3.00,,,,,,"])
    j = rt.join_events(_key(), labels)
    e = j["events"][0]
    assert len(j["events"]) == 1 and e["start_range"] == [0.0, 20.0] and e["end"] == 21.0
    assert any("no owning crossing" in p for p in j["problems"])


def test_after_clip_at_a_reset_ends_at_the_reset(tmp_path):
    key = [dict(_key()[0], clip=[0.0, 20.0])]                         # last segment of an attempt: no AFTER
    p = tmp_path / "l.csv"
    p.write_text(",".join(rt.LABEL_COLUMNS) + "\nA,crossing,right,18.00,after_clip,,,,,,\n", encoding="utf-8")
    j = rt.join_events(key, rt.read_labels(p, ["A"]))
    assert j["events"][0]["end"] == 20.0 and j["events"][0]["note"] == "ends at a reset"


def test_alignment_basis_splits_verified_and_carried():
    ev = [{"launch": "L", "attempt": 0, "side": "right", "segment": "A", "start": 10.0, "start_range": [10.0, 10.0],
           "end": 12.0, "end_range": [12.0, 12.0]},
          {"launch": "L", "attempt": 1, "side": "right", "segment": "C", "start": 90.0, "start_range": [90.0, 90.0],
           "end": 92.0, "end_range": [92.0, 92.0]}]
    alerts = {"rule_8": [{"t": 10.2, "side": "right"}, {"t": 91.0, "side": "right"}], "height_roll": []}
    row = rt.launch_report(ev, alerts, [], 3.0, 70.0)
    c = row["right"]["rule_8"]
    assert c["detected"] == 2 and c["verified"]["detected"] == 1 and c["carried"]["detected"] == 1
    assert c["carried"]["timing_errors_s"] == [1.0] and c["verified"]["timing_errors_s"] == [0.2]


def test_protocol_states_the_alignment_rules():
    assert "excluded from every total" in rt.ALIGNMENT_RULES and "no replacement launch" in rt.ALIGNMENT_RULES
    assert "carried" in rt.ALIGNMENT_RULES and "verified" in rt.ALIGNMENT_RULES
    assert "AFTER footage included" in rt.labeling_text() and "after_clip" in rt.join_events.__doc__


# ---------- added 2026-11-27, before the label lock: chained after_clip rows, and the uncertain return times ----------

def _key_last_b():
    """A then B, and B is the last segment of its attempt (its clip ends at the reset, 40.0 s)."""
    return [_key()[0], dict(_key()[1], clip=[18.0, 40.0])]


def test_after_clip_then_continuing_after_clip_ends_at_the_reset(tmp_path):
    labels = _rows(tmp_path, ["A,crossing,left,18.00,after_clip,,,,,,", "B,continuing,left,,after_clip,,,,,,"])
    j = rt.join_events(_key_last_b(), labels)
    e = j["events"][0]
    assert len(j["events"]) == 1 and e["end"] == 40.0 and e["note"] == "ends at a reset" and e["end_source"] == "reset"
    assert not any("already ended" in p for p in j["problems"])           # the continuing row is used, not orphaned
    assert any("through B" in p for p in j["problems"])


def test_timed_end_is_tagged_and_other_ends_are_not(tmp_path):
    j = rt.join_events(_key(), _rows(tmp_path, ["A,crossing,right,5.00,8.00,,,,,,", "B,none,,,,,,,,,"]))
    assert j["events"][0]["end_source"] == "timed"
    j = rt.join_events(_key(), _rows(tmp_path, ["A,crossing,right,18.00,after_clip,,,,,,",
                                                "B,continuing,right,,3.50,,,,,,"]))
    assert j["events"][0]["end_source"] == "timed"                       # B's timed return closes it


def test_alert_matched_only_through_the_recorded_return_is_flagged(tmp_path):
    j = rt.join_events(_key(), _rows(tmp_path, ["A,crossing,right,5.00,8.00,,,,,,", "B,none,,,,,,,,,"]))
    # 5.3 s is within 0.5 s of the start: matches whatever the true end was. 7.0 s is a duplicate only because the
    # recorded return is 8.0 s; if the crossing had ended right after 5.0 s it would be a false alert.
    f = rt.end_time_flags(j["events"], [{"t": 5.3, "side": "right"}, {"t": 7.0, "side": "right"}], j["ambiguous"])
    assert [(a["t"], a["recorded_ends"], a["earliest_ends"]) for a in f["flagged_alerts"]] == \
        [(7.0, "matched", "false alert")]
    assert f["flagged_alerts"][0]["crossings"] == [{"segment": "A", "s_after_start": 2.0, "s_before_recorded_end": 1.0}]
    assert f["flagged_crossings"][0]["recorded_ends"]["duplicates"] == 1
    assert f["flagged_crossings"][0]["earliest_ends"]["duplicates"] == 0
    assert f["detected_recorded_ends"] == f["detected_earliest_ends"] == 1


def test_late_detection_that_needs_the_recorded_return_is_flagged(tmp_path):
    j = rt.join_events(_key(), _rows(tmp_path, ["A,crossing,right,5.00,8.00,,,,,,", "B,none,,,,,,,,,"]))
    alerts = [{"t": 7.0, "side": "right"}]
    official = rt.match(j["events"], alerts, j["ambiguous"])
    f = rt.end_time_flags(j["events"], alerts, j["ambiguous"])
    assert official["events"][0]["detected"] and official["events"][0]["late"]          # the official result
    assert f["detected_recorded_ends"] == 1 and f["detected_earliest_ends"] == 0
    c = f["flagged_crossings"][0]
    assert c["recorded_ends"]["detected"] and not c["earliest_ends"]["detected"]
    assert rt.match(j["events"], alerts, j["ambiguous"]) == official                    # flags never change it


def test_start_range_late_end_is_the_earliest_end(tmp_path):
    j = rt.join_events(_key(), _rows(tmp_path, ["A,crossing,left,5.40,8.00,no,,5.10-5.40,,,", "B,none,,,,,,,,,"]))
    early = rt.earliest_end_events(j["events"])[0]
    assert early["end"] == 5.4 and early["end_range"] == [5.4, 5.4]
    f = rt.end_time_flags(j["events"], [{"t": 5.85, "side": "left"}], j["ambiguous"])       # within 5.4 + 0.5
    assert not f["flagged_alerts"] and not f["flagged_crossings"]


def test_reset_ends_are_not_moved(tmp_path):
    j = rt.join_events(_key_last_b(), _rows(tmp_path, ["A,crossing,left,18.00,after_clip,,,,,,",
                                                       "B,continuing,left,,after_clip,,,,,,"]))
    f = rt.end_time_flags(j["events"], [{"t": 30.0, "side": "left"}], j["ambiguous"])
    assert not f["flagged_alerts"] and not f["flagged_crossings"] and f["detected_earliest_ends"] == 1


def test_lock_seals_the_labeling_note_word_for_word(tmp_path):
    from repairbench.io import write_json_atomic
    from repairbench.seal import load_sealed, verify_case
    case = tmp_path / "case"
    write_json_atomic(case / "withheld" / "trial_segment_key.json", {"key": _key()})
    labels = tmp_path / "labels.csv"
    labels.write_text(",".join(rt.LABEL_COLUMNS) + "\nA,crossing,right,5.00,8.00,,,,,,\nB,none,,,,,,,,,\n",
                      encoding="utf-8")
    note = tmp_path / "NOTE.md"
    note.write_text("returns timed when all four tyres were fully back in the lane\n", encoding="utf-8")
    res = rt.lock_labels(case, labels, note)
    rec = load_sealed(case, rt.TRIAL["labels_name"])[0]
    assert res["rows"] == 2 and rec["labeling_note"]["text"] == note.read_text(encoding="utf-8")
    assert rec["labeling_note"]["end_flag_rule"] == rt.END_FLAG_RULE and verify_case(case) == []
    with pytest.raises(Exception):
        rt.lock_labels(case, labels, note)                                # locks once
