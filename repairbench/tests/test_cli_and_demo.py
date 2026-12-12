"""Side-effect-free commands, the fixture demo end to end, the blind challenge and the second consumer."""
import json
from pathlib import Path

import pytest

from repairbench import cli
from repairbench.contracts import selector_view
from repairbench.io import read_json, sha256_obj, write_json_atomic
from repairbench.report import case_verdict
from repairbench.scorer import score_case, score_digest
from repairbench.seal import load_sealed, read_ledger
from repairbench.selector import repairbench_rule

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def _tree(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.stat().st_size for p in root.rglob("*")} if root.exists() else {}


@pytest.fixture
def demo_case(tmp_path, monkeypatch):
    monkeypatch.setenv("REPAIRBENCH_OUT", str(tmp_path / "out"))
    return cli.demo(tmp_path / "out" / "demo")


@pytest.mark.parametrize("argv", [["--help"], ["decide", "--help"], ["hijacksim", "--help"], ["hijacksim", "recurrence", "--help"]])
def test_help_writes_nothing(tmp_path, monkeypatch, argv):
    monkeypatch.setenv("REPAIRBENCH_OUT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 0 and _tree(tmp_path) == {}


def test_doctor_and_inventory_write_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REPAIRBENCH_OUT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    cli.main(["doctor"])
    cli.main(["inventory"])
    assert _tree(tmp_path) == {}


def test_dry_runs_write_nothing(demo_case):
    before = _tree(demo_case)
    for argv in (["decide", "--case", str(demo_case), "--dry-run"], ["evaluate", "--case", str(demo_case), "--dry-run"],
                 ["report", "--case", str(demo_case), "--dry-run"], ["challenge", "--case", str(demo_case), "--dry-run"]):
        cli.main(argv)
    assert _tree(demo_case) == before


def test_demo_runs_end_to_end_in_a_fresh_folder(demo_case):
    names = [e["name"] for e in read_ledger(demo_case)]
    assert names[:3] == ["protocol_v1", "receipt_rule_s1", "receipt_ordinary_s1"]
    assert "receipt_external_fixture-team_s1" in names and "receipt_rule_s2" in names
    s2, _ = load_sealed(demo_case, "receipt_rule_s2")
    assert s2["chosen_action"] == "keep_current"
    score = score_case(demo_case)
    assert score["integrity_problems"] == [] and case_verdict(score)["verdict"] == "keep current policy"
    sheet = (demo_case / "RESULT_SHEET.md").read_text(encoding="utf-8")
    assert "FIXTURE" in sheet and "unobserved" in sheet and "unanswered" in sheet
    with pytest.raises(SystemExit):
        cli.demo(demo_case)                     # never reuses a folder


def test_two_scorers_agree(demo_case):
    assert score_digest(score_case(demo_case)) == score_digest(score_case(demo_case))
    stored = read_json(demo_case / "score.json")
    assert stored["score_sha256"] == score_digest({k: v for k, v in stored.items() if k != "score_sha256"})


def test_known_answer_replays_first_steps():
    answers = read_json(FIX / "known_answers.json")
    warren = read_json(FIX / "known_warren_spawn.json")
    flip = read_json(FIX / "known_mirror_flip.json")
    w = repairbench_rule(selector_view(warren), sha256_obj(warren))
    f = repairbench_rule(selector_view(flip), sha256_obj(flip))
    assert w["chosen_action"] == answers[warren["incident_id"]]["known_answer"] == "fix_evaluator"
    assert f["chosen_action"] == "recurrence_check"      # it doesn't retrain on two launches (see known_answers.json)
