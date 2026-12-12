"""The evaluator result page: escaped table cells, counts from the saved score only, and no overwriting."""
import json

import pytest

from repairbench import cli
from repairbench.io import sha256_obj, write_json_atomic
from repairbench.report import _md_row, evaluator_report
from repairbench.seal import seal

EV = {"off_road_abs_cte": 8.0, "offroad_frames": 10, "stuck_frames": 60, "stuck_speed": 0.05,
      "wrong_way_frames": 40, "node_moves_to_trust": 2}


def _unescaped_pipes(line: str) -> int:
    return sum(1 for i, ch in enumerate(line) if ch == "|" and (i == 0 or line[i - 1] != "\\"))


def _clip(cid: str, split: str, kind: str) -> dict:
    return {"clip_id": cid, "split": split, "kind": kind, "launch": "L", "launch_path": "x",
            "panels": [{"panel": k + 1, "frame": 10 * k, "t": 100.0 + 0.5 * k} for k in range(12)]}


def _case(tmp_path, tweak=None):
    """A tiny scored evaluator case: 3 held-out clips (2 departures, 1 caught) and 2 development clips."""
    case = tmp_path / "out" / "evc"
    clips = [_clip("AAAA", "evaluation", "logged_departure"), _clip("BBBB", "evaluation", "largest_cte_no_flag"),
             _clip("CCCC", "evaluation", "random_no_flag"), _clip("DDDD", "development", "largest_cte_no_flag"),
             _clip("EEEE", "development", "ordinary_turn")]
    labels = {"AAAA": {"label": "yes", "first_off_panel": 9, "notes": ""},
              "BBBB": {"label": "yes", "first_off_panel": 4, "notes": ""},
              "CCCC": {"label": "no", "first_off_panel": None, "notes": ""},
              "DDDD": {"label": "yes", "first_off_panel": 6, "notes": ""},
              "EEEE": {"label": "no", "first_off_panel": None, "notes": ""}}
    score = {"development_current": {"departures": 1, "missed": ["DDDD"], "time_to_flag_s": [],
                                     "median_time_to_flag_s": None, "ordinary_clips": 1, "false_alarms": [], "unclear": 0},
             "change_warranted": True,
             "alternative": {"limit": None, "on_surface_max_cte": 4.27, "first_off_min_cte": 2.1, "why": "overlap"},
             "evaluation_current": {"departures": 2, "missed": ["BBBB"], "time_to_flag_s": [1.4999],
                                    "median_time_to_flag_s": 1.4999, "ordinary_clips": 1, "false_alarms": [], "unclear": 0},
             "evaluation_alternative": None, "decision": "collect specific missing evidence",
             "why": "the evaluation clips show missed or slow flags, but no |cte| limit separates on from off"}
    if tweak:
        tweak(score)
    seal(case, "protocol_v1", "protocol", {"evaluation": {"current_evaluator": EV}})
    seal(case, "clip_key_v1", "key", {"clips": clips, "split": {}})
    seal(case, "labels_v1", "labels", {"labels": labels, "source_file": "labels.csv"})
    write_json_atomic(case / "score.json", score)
    seal(case, "decision_s2", "decision", {"stage": 2, "decision": score["decision"], "why": score["why"],
                                            "score_sha256": sha256_obj(score)})
    return case


def test_a_pipe_in_a_cell_cannot_open_a_new_column():
    line = _md_row(["current: |cte| > 8 for 10 frames", "3 (A, B)"])
    assert _unescaped_pipes(line) == 3 and "\\|cte\\|" in line


def test_every_table_row_keeps_its_columns(tmp_path):
    text = evaluator_report(_case(tmp_path))
    widths, tables = [], 0
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            widths.append(_unescaped_pipes(line))
        elif widths:
            assert len(set(widths)) == 1, (line, widths)
            widths, tables = [], tables + 1
    assert tables >= 4      # held-out counts, held-out departures, development counts, development departures (+ records)


def test_held_out_counts_and_times_come_from_the_saved_score(tmp_path):
    text = evaluator_report(_case(tmp_path))
    held = text.split("## Held-out")[1].split("## Development")[0]
    assert "| Clips | 3 |" in held and "| Labeled departures | 2 |" in held
    assert "| Missed | 1 (BBBB) |" in held and "| False alarms in ordinary clips | 0 |" in held
    assert "| Time to flag, each flagged departure | 1.50 s |" in held and "| Median time to flag | 1.50 s |" in held
    assert "| AAAA | window ends on a logged flag | 9 | flagged, 1.50 s |" in held
    assert "| BBBB | largest \\|cte\\| with no flag | 4 | missed |" in held
    assert "DDDD" not in held and "None" not in held


def test_a_score_that_does_not_match_the_seal_is_refused(tmp_path):
    case = _case(tmp_path)
    s = json.loads((case / "score.json").read_text(encoding="utf-8"))
    s["evaluation_current"]["missed"] = []
    write_json_atomic(case / "score.json", s)
    with pytest.raises(ValueError, match="not the score sealed"):
        evaluator_report(case)


def test_counts_that_disagree_with_the_sealed_labels_are_refused(tmp_path):
    case = _case(tmp_path, tweak=lambda s: s["evaluation_current"].update(missed=["CCCC"]))
    with pytest.raises(ValueError, match="disagree"):
        evaluator_report(case)


def test_the_report_command_writes_a_new_version_and_changes_nothing_else(tmp_path, monkeypatch):
    case = _case(tmp_path)
    monkeypatch.setenv("REPAIRBENCH_OUT", str(tmp_path / "out"))
    (case / "EVALUATOR_RESULT.md").write_text("the old page\n", encoding="utf-8")
    before = {p.relative_to(case).as_posix(): p.read_bytes() for p in case.rglob("*") if p.is_file()}
    assert cli.main(["hijacksim", "evaluator-report", "--case", "evc"]) == 0
    after = {p.relative_to(case).as_posix(): p.read_bytes() for p in case.rglob("*") if p.is_file()}
    assert all(after[k] == v for k, v in before.items())          # the old page, score and seals are untouched
    new = sorted(set(after) - set(before))
    assert "EVALUATOR_RESULT_v2.md" in new and all(k == "EVALUATOR_RESULT_v2.md" or k.startswith("logs/") for k in new)
    assert cli.main(["hijacksim", "evaluator-report", "--case", "evc"]) == 0   # same text again: no _v3
    assert not (case / "EVALUATOR_RESULT_v3.md").exists()


def test_the_report_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    case = _case(tmp_path)
    monkeypatch.setenv("REPAIRBENCH_OUT", str(tmp_path / "out"))
    before = sorted(p.as_posix() for p in case.rglob("*"))
    assert cli.main(["hijacksim", "evaluator-report", "--case", "evc", "--dry-run"]) == 0
    assert sorted(p.as_posix() for p in case.rglob("*")) == before
    assert "Held-out evaluation clips" in capsys.readouterr().out
