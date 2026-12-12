"""The decision makers. Each one reads only selector_view(incident), plus (for the rule) the summaries
of diagnostics it asked for itself, and returns an unsealed decision receipt.

- repairbench_rule: the executable default. Check the harness and the failure flag, then check whether
  the failure recurs in fresh scenes, then (only if it does) compare against an existing policy in the
  same launches, and only then pick a repair. Every step's thresholds are written into the first
  receipt as a plan, so later steps are mechanical, not judgement calls made after seeing the data.
- ordinary_response: a named heuristic standing in for an engineer's usual reaction ("record more data
  and retrain"). It isn't a person; reports call it a heuristic.
- external_decision: a decision submitted by someone else (the blind challenge), checked and wrapped.

Nothing here imports the scorer, outcome packets or any simulator code.
"""
from __future__ import annotations

import hashlib
import inspect
import sys
from typing import Any

from repairbench import SCHEMA_DECISION
from repairbench.contracts import ContractError, LeakError, find_forbidden, is_action, over_budget

RULE_NAME, RULE_VERSION = "repairbench-default-rule", "1"
ORDINARY_NAME, ORDINARY_VERSION = "ordinary-response-heuristic", "1"

# The rule's thresholds. They're sealed into the stage-1 receipt (rule_parameters), so changing them
# afterwards means a new protocol version, not a quiet edit.
RULE_DEFAULTS: dict[str, Any] = {
    # Fresh launches for the recurrence check, and how many of them must reach the segment with a
    # decisive outcome (cleared it, or left the road there) before I read the check at all.
    "recurrence_launches": 8,
    "recurrence_min_decisive": 6,
    # I'd only spend a repair and its evaluation on a failure that shows up in at least half of fresh
    # scenes: below that, a 30-point improvement can't be shown in a 12-launch evaluation anyway.
    "recur_share": 0.5,
    # Stage 3: in the launches where the policy failed, how often the comparator got through.
    "comparator_pass_share_for_recipe": 2 / 3,
    "comparator_fail_share_for_data": 1 / 2,
    "comparator_min_policy_failures": 2,
}


def _code_sha256() -> str:
    return hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode("utf-8")).hexdigest()


def _menu(view: dict) -> dict[str, dict]:
    return {a["action"]: a for a in view["action_menu"]}


def _obs(view: dict) -> dict[str, Any]:
    return {o["name"]: o["value"] for o in view["observations"]}


def _receipt(view: dict, incident_sha256: str, kind: str, name: str, version: str, stage: int, chosen: str,
             rationale: str, expected_benefit: str, abstention: str, plan: list | None = None,
             observation: dict | None = None, inputs_seen: list | None = None, extra: dict | None = None) -> dict:
    menu = _menu(view)
    costs = dict(menu[chosen]["costs"]) if chosen in menu else {}
    r = {
        "schema": SCHEMA_DECISION,
        "receipt_id": f"{view['incident_id']}.{name}.s{stage}",
        "incident_id": view["incident_id"],
        "incident_sha256": incident_sha256,
        "decision_maker": {"kind": kind, "name": name, "version": version},
        "blind": True,
        "stage": stage,
        "inputs_seen": [{"what": "selector view of the public incident packet", "sha256": incident_sha256}] + (inputs_seen or []),
        "candidate_actions": list(menu),
        "chosen_action": chosen,
        "needs_operator": bool(menu.get(chosen, {}).get("needs_operator", False)),
        "discriminating_observation": observation,
        "plan": plan or [],
        "expected_benefit": expected_benefit,
        "costs_committed": costs,
        "over_budget": over_budget(costs, view["budget"]),
        "abstention_condition": abstention,
        "rationale": rationale,
    }
    if kind == "rule":
        r["decision_maker"]["code_sha256"] = _code_sha256()
    r.update(extra or {})
    return r


def _check_diagnostics(diagnostics: dict) -> None:
    # The rule may read the summaries of diagnostics it asked for, never an evaluation result.
    for name, summary in diagnostics.items():
        if name not in ("recurrence_check", "paired_comparator_check"):
            raise LeakError(f"the rule only reads its own diagnostic summaries, not {name!r}")
        if summary.get("purpose") != "diagnostic" or find_forbidden(summary):
            raise LeakError(f"{name}: not a diagnostic summary, or it carries evaluator-only keys")


def recurrence_plan(p: dict) -> list[dict]:
    return [
        {"stage": 2, "reads": "recurrence_check",
         "if": f"launches that reached the segment with a decisive outcome (cleared / left the road there) < {p['recurrence_min_decisive']}",
         "then": "abstain"},
        {"stage": 2, "reads": "recurrence_check", "if": f"left the road there / decisive launches >= {p['recur_share']}",
         "then": "paired_comparator_check"},
        {"stage": 2, "reads": "recurrence_check", "if": "left the road there == 0", "then": "keep_current"},
        {"stage": 2, "reads": "recurrence_check", "if": "otherwise (it recurs, but rarely)", "then": "abstain"},
        {"stage": 3, "reads": "paired_comparator_check",
         "if": f"launches where the policy failed the segment < {p['comparator_min_policy_failures']}", "then": "abstain"},
        {"stage": 3, "reads": "paired_comparator_check",
         "if": f"comparator passed in >= {p['comparator_pass_share_for_recipe']:.3f} of the launches where the policy failed",
         "then": "retrain_recipe"},
        {"stage": 3, "reads": "paired_comparator_check",
         "if": f"comparator failed in >= {p['comparator_fail_share_for_data']:.3f} of those launches", "then": "targeted_demos"},
        {"stage": 3, "reads": "paired_comparator_check", "if": "otherwise", "then": "abstain"},
    ]


def apply_recurrence(summary: dict, p: dict) -> tuple[str, str]:
    """Stage 2, mechanically: (action, the plan line that fired).

    The denominator is launches whose first attempt reached the segment with a decisive outcome.
    Launches that never reached it, or whose telemetry can't tell, say nothing about the segment.
    """
    n, fails = summary["decisive_reached"], summary["left_road_in_segment"]
    if n < p["recurrence_min_decisive"]:
        return "abstain", f"only {n} fresh launches reached the segment with a decisive outcome (< {p['recurrence_min_decisive']})"
    if fails / n >= p["recur_share"]:
        return "paired_comparator_check", f"left the road there in {fails} of {n} decisive fresh launches (>= {p['recur_share']})"
    if fails == 0:
        return "keep_current", f"cleared the segment in all {n} decisive fresh launches"
    return "abstain", f"left the road there in {fails} of {n} decisive fresh launches: it recurs, but rarely"


def apply_comparator(summary: dict, p: dict) -> tuple[str, str]:
    """Stage 3, mechanically."""
    n = summary["launches_policy_failed"]
    if n < p["comparator_min_policy_failures"]:
        return "abstain", f"the policy failed the segment in only {n} paired launches"
    passed, failed = summary["comparator_passed_where_policy_failed"], summary["comparator_failed_where_policy_failed"]
    if passed / n >= p["comparator_pass_share_for_recipe"]:
        return "retrain_recipe", f"comparator got through in {passed} of {n} launches where the policy failed"
    if failed / n >= p["comparator_fail_share_for_data"]:
        return "targeted_demos", f"comparator also failed in {failed} of {n} launches where the policy failed"
    return "abstain", f"comparator mixed: passed {passed}, failed {failed} of {n}"


def repairbench_rule(view: dict, incident_sha256: str, diagnostics: dict | None = None,
                     params: dict | None = None, diagnostics_sha256: dict | None = None) -> dict:
    """The default RepairBench decision, at whatever stage the available diagnostics allow."""
    p = {**RULE_DEFAULTS, **(params or {})}
    menu, obs = _menu(view), _obs(view)
    common = dict(view=view, incident_sha256=incident_sha256, kind="rule", name=RULE_NAME, version=RULE_VERSION)
    plan = recurrence_plan(p)
    extra = {"rule_parameters": p}

    # Stage 0: before blaming the steering, check the harness and the failure flag with evidence that
    # doesn't come from the flag itself. If either is wrong, the fix is the evaluator, not the policy.
    harness, failure = obs.get("harness_check", {}), obs.get("failure_check", {})
    if (harness.get("passed") is False or failure.get("confirmed") is False) and "fix_evaluator" in menu:
        why = "harness check failed" if harness.get("passed") is False else "failure not confirmed by independent evidence"
        return _receipt(**common, stage=1, chosen="fix_evaluator", plan=[], extra=extra,
                        rationale=f"{why}: {harness.get('detail') or failure.get('detail') or ''}".strip(),
                        expected_benefit="Stops a false failure flag from sending the team to retrain a policy that isn't broken.",
                        abstention="Abstain instead if the independent evidence is itself missing.")

    if not diagnostics:
        if "recurrence_check" not in menu:
            return _receipt(**common, stage=1, chosen="abstain", plan=[], extra=extra,
                            rationale="No recurrence check is on the menu, so nothing cheap can tell a one-scene failure from a real one.",
                            expected_benefit="Avoids paying for a repair on one unreplicated failure.",
                            abstention="This is the abstention.")
        rc = menu["recurrence_check"]
        return _receipt(
            **common, stage=1, chosen="recurrence_check", plan=plan, extra=extra,
            observation={"name": "recurrence_check", "what": rc["description"], "cost": rc["costs"],
                         "changes_decision": "never leaves the road there -> leave the policy alone; leaves it in at "
                                             "least half of the decisive launches -> compare against an existing "
                                             "policy in the same launches before any retraining; in between, or "
                                             "too few decisive launches -> abstain."},
            rationale="The spawn check passed and the frames show a real departure, but every flagged attempt came "
                      "from one launch (one scene), so there is one independent observation, not 31. One scene "
                      "can't tell a policy weakness from an unlucky scene, and a repair can't be judged on a "
                      "failure that doesn't reproduce. The cheapest check that separates them is the unchanged "
                      "policy's first attempt in fresh launches.",
            expected_benefit="If it doesn't recur, no operator minutes, GPU time or evaluation launches are spent "
                             "on a repair. If it recurs in at least half of fresh scenes, a repair can be evaluated "
                             "within the budget.",
            abstention="Abstain if fewer than the minimum valid fresh launches, or if it recurs in some but "
                        "fewer than half of them.")

    _check_diagnostics(diagnostics)
    seen = [{"what": f"own diagnostic: {k}", "sha256": (diagnostics_sha256 or {}).get(k, "")} for k in diagnostics]
    if "paired_comparator_check" in diagnostics:
        chosen, why = apply_comparator(diagnostics["paired_comparator_check"], p)
        stage = 3
    else:
        chosen, why = apply_recurrence(diagnostics["recurrence_check"], p)
        stage = 2
    if chosen not in menu:
        chosen, why = "abstain", f"plan said {chosen}, which isn't on this incident's menu ({why})"
    return _receipt(**common, stage=stage, chosen=chosen, plan=plan, inputs_seen=seen, extra=extra,
                    rationale=f"Applied the stage-1 plan mechanically: {why}.",
                    expected_benefit=menu[chosen]["description"],
                    abstention="As sealed in the stage-1 plan.")


def ordinary_response(view: dict, incident_sha256: str) -> dict:
    """Named heuristic: a lane departure on a training track -> record more ordinary laps there and fine-tune."""
    menu = _menu(view)
    chosen = next((a for a in ("ordinary_recording", "targeted_demos", "retrain_recipe", "keep_current") if a in menu), None)
    if chosen is None:
        raise ContractError("ordinary_response: the menu has none of its actions")
    return _receipt(view, incident_sha256, "heuristic", ORDINARY_NAME, ORDINARY_VERSION, 1, chosen,
                    rationale="Named heuristic, not a person: when a behaviour-cloned policy leaves the road on a "
                              "training track, record more ordinary driving on that track and fine-tune from the "
                              "current checkpoint. No diagnostic first.",
                    expected_benefit="More examples of the track the policy failed on.",
                    abstention="None: the heuristic always acts.")


def external_decision(view: dict, incident_sha256: str, submitted: dict) -> dict:
    """Wrap a decision submitted from outside (blind challenge). It must name an action on the menu."""
    if find_forbidden(submitted):
        raise LeakError("a submitted decision can't carry outcome or evaluator-only keys")
    name = str(submitted.get("decision_maker", "")).strip()
    chosen = submitted.get("chosen_action")
    if not name or not is_action(str(chosen)) or chosen not in _menu(view):
        raise ContractError("submitted decision needs decision_maker and a chosen_action from the incident's action_menu")
    if submitted.get("incident_sha256") not in (None, incident_sha256):
        raise ContractError("submitted decision was made on a different incident packet (sha256 mismatch)")
    safe = "".join(c if c.isalnum() or c in "._-" else "-" for c in name)[:40]
    return _receipt(view, incident_sha256, "external", safe, str(submitted.get("version", "1")), 1, chosen,
                    rationale=str(submitted.get("rationale", "")),
                    expected_benefit=str(submitted.get("expected_benefit", "")),
                    abstention=str(submitted.get("abstention_condition", "")),
                    plan=list(submitted.get("plan", [])),
                    extra={"blind_claimed_by_submitter": bool(submitted.get("blind", True))})
