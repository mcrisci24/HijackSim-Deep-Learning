"""Core guarantees: no outcome reaches a decision maker, seals hold, counts can't be inflated, scorers agree."""
import inspect
import json
import os
import stat
from pathlib import Path

import pytest

from repairbench import selector
from repairbench.contracts import LeakError, selector_view, validate_decision
from repairbench.io import sha256_obj
from repairbench.scorer import (diff_paired, diff_unpaired, primary_missions, summarise_recurrence, unique_missions,
                                wilson)
from repairbench.seal import SealError, load_sealed, read_ledger, seal, sealed_path, verify_case

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def demo_incident() -> dict:
    return json.loads((FIX / "demo_incident.json").read_text(encoding="utf-8"))


# ---------- the selector can't consume outcomes ----------

def test_selector_view_refuses_outcome_fields_at_any_depth():
    inc = demo_incident()
    inc["observations"][0]["value"]["outcome"] = "left the road"
    with pytest.raises(LeakError):
        selector_view(inc)
    inc = demo_incident()
    inc["withheld"] = {"anything": 1}
    with pytest.raises(LeakError):
        selector_view(inc)


def test_selector_view_drops_keys_outside_the_whitelist():
    inc = demo_incident()
    inc["artifacts"] = [{"path": "x", "sha256": "y", "role": "z"}]
    assert "artifacts" not in selector_view(inc)


def test_rule_reads_only_its_own_diagnostic_summaries():
    inc = demo_incident()
    view, sha = selector_view(inc), sha256_obj(inc)
    with pytest.raises(LeakError):
        selector.repairbench_rule(view, sha, diagnostics={"recurrence_check": {"purpose": "evaluation"}})
    with pytest.raises(LeakError):
        selector.repairbench_rule(view, sha, diagnostics={"evaluation_v1": {"purpose": "diagnostic"}})
    with pytest.raises(LeakError):
        selector.repairbench_rule(view, sha, diagnostics={"recurrence_check": {"purpose": "diagnostic", "verdict": "x"}})


def test_selector_module_imports_no_outcome_or_simulator_code():
    src = inspect.getsource(selector)
    imports = [line.strip() for line in src.splitlines() if line.strip().startswith(("import ", "from "))]
    assert not [i for i in imports if any(bad in i for bad in ("scorer", "adapters", "hijacksim", "report"))], imports


def test_stage_one_decisions_validate_and_differ():
    inc = demo_incident()
    view, sha = selector_view(inc), sha256_obj(inc)
    rb, od = validate_decision(selector.repairbench_rule(view, sha)), validate_decision(selector.ordinary_response(view, sha))
    assert rb["chosen_action"] == "recurrence_check" and rb["plan"] and rb["blind"]
    assert od["chosen_action"] == "ordinary_recording" and od["decision_maker"]["kind"] == "heuristic"


def test_sealed_plan_is_applied_mechanically():
    p = selector.RULE_DEFAULTS
    base = {"purpose": "diagnostic"}
    assert selector.apply_recurrence({**base, "decisive_reached": 8, "left_road_in_segment": 0}, p)[0] == "keep_current"
    assert selector.apply_recurrence({**base, "decisive_reached": 8, "left_road_in_segment": 4}, p)[0] == "paired_comparator_check"
    assert selector.apply_recurrence({**base, "decisive_reached": 8, "left_road_in_segment": 2}, p)[0] == "abstain"
    assert selector.apply_recurrence({**base, "decisive_reached": 5, "left_road_in_segment": 5}, p)[0] == "abstain"


# ---------- seals ----------

def test_a_sealed_choice_cannot_change_silently(tmp_path):
    seal(tmp_path, "receipt_x_s1", "decision", {"chosen_action": "keep_current"})
    with pytest.raises(SealError):
        seal(tmp_path, "receipt_x_s1", "decision", {"chosen_action": "targeted_demos"})
    p = sealed_path(tmp_path, "receipt_x_s1")
    assert not os.access(p, os.W_OK)          # sealed files are read-only
    os.chmod(p, stat.S_IREAD | stat.S_IWRITE)
    rec = json.loads(p.read_text(encoding="utf-8"))
    rec["chosen_action"] = "targeted_demos"
    p.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(SealError):
        load_sealed(tmp_path, "receipt_x_s1")
    assert any("changed after sealing" in x for x in verify_case(tmp_path))


def test_ledger_chain_detects_a_rewritten_line(tmp_path):
    seal(tmp_path, "a", "decision", {"v": 1})
    seal(tmp_path, "b", "decision", {"v": 2})
    assert verify_case(tmp_path) == []
    lines = (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["sealed_utc"] = "2000-01-01T00:00:00.000+00:00"
    (tmp_path / "ledger.jsonl").write_text("\n".join([json.dumps(first)] + lines[1:]) + "\n", encoding="utf-8")
    assert verify_case(tmp_path)
    assert len(read_ledger(tmp_path)) == 2


# ---------- intervals ----------

def test_wilson_known_values():
    assert wilson(0, 8)[0] == 0.0 and wilson(0, 8)[1] == pytest.approx(0.3244, abs=1e-4)
    lo, hi = wilson(4, 8)
    assert lo == pytest.approx(0.2152, abs=1e-4) and hi == pytest.approx(0.7848, abs=1e-4)
    assert wilson(0, 0) == (0.0, 1.0)


def test_paired_interval_matches_unpaired_when_pairs_are_uncorrelated():
    a, b, c, d = 4, 2, 2, 1      # ad == bc  ->  phi = 0
    pd_, ud = diff_paired(a, b, c, d), diff_unpaired(a + b, 9, a + c, 9)
    assert pd_["diff"] == pytest.approx(ud["diff"]) and pd_["lo"] == pytest.approx(ud["lo"]) and pd_["hi"] == pytest.approx(ud["hi"])
    x = diff_paired(2, 6, 0, 2)
    assert x["lo"] <= x["diff"] <= x["hi"] and x["mcnemar_exact_p"] == pytest.approx(2 / 2 ** 6 * 1)


# ---------- counts can't be inflated ----------

def _packet(missions):
    return {"schema": "repairbench.outcome/1", "outcome_id": "t", "incident_id": "t", "provenance": "fixture",
            "purpose": "diagnostic", "diagnostic": "recurrence_check", "status": "complete", "protocol_sha256": "x",
            "arms": [{"arm_id": "unchanged", "action": "keep_current"}], "missions": missions, "costs": {}}


def _m(launch, n=1, outcome="left_road_in_segment", order=0):
    return {"mission_id": f"{launch}/unchanged/{n}", "launch_id": launch, "arm_id": "unchanged", "group": "diagnostic",
            "scored": True, "order_in_launch": order, "outcome": "failure", "segment_outcome": outcome, "segment": {"entered": True}}


def test_repeated_rows_and_attempts_in_one_launch_count_once():
    one = _m("L1")
    repeats = [dict(one) for _ in range(31)]                                   # the same row 31 times
    attempts = [_m("L1", n=k, order=k) for k in range(2, 33)]                  # 31 later attempts, same launch
    s = summarise_recurrence(_packet(repeats + attempts))
    assert s["valid_launches"] == 1 and s["left_road_in_segment"] == 1 and s["duplicate_rows_dropped"] == 30


def test_conflicting_duplicate_rows_are_refused():
    a, b = _m("L1"), _m("L1", outcome="cleared_segment")
    with pytest.raises(ValueError):
        unique_missions([a, b])


def test_reached_and_decisive_counts_follow_the_sealed_definitions():
    ms = [_m("L1"), _m("L2", outcome="cleared_segment"), _m("L3", outcome="did_not_reach_segment"),
          _m("L4", outcome="inconclusive_telemetry"),
          {**_m("L5", outcome="inconclusive_telemetry"), "segment": {"entered": False}},
          {**_m("L6"), "outcome": "excluded", "exclusion_reason": "spawn check refused", "segment_outcome": None}]
    s = summarise_recurrence(_packet(ms))
    assert (s["valid_launches"], s["reached_segment"], s["decisive_reached"]) == (5, 3, 2)
    assert s["excluded"] == {"spawn check refused": 1} and s["left_road_share_of_decisive"] == 0.5


def test_an_independent_count_agrees_with_the_scorer():
    fx = json.loads((FIX / "demo_hidden_recurrence.json").read_text(encoding="utf-8"))
    first = {}
    for m in fx["missions"]:                                                   # plain Python, no scorer code
        if m["scored"] and m["launch_id"] not in first and m.get("order_in_launch", 0) <= 1:
            first[m["launch_id"]] = m["segment_outcome"]
    s = summarise_recurrence(fx)
    assert s["cleared_segment"] == sum(v == "cleared_segment" for v in first.values())
    assert s["left_road_in_segment"] == sum(v == "left_road_in_segment" for v in first.values()) == 0
    assert len(primary_missions(unique_missions(fx["missions"])[0])) == len(first) == 8
