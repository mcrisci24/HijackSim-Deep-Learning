"""The three data contracts (incident packet, decision receipt, outcome packet), plus the protocol.

Plain dicts that round-trip through JSON, checked by small validators, so a second team can write
packets in any language. Version strings live in the `schema` field of every packet.

The one rule that matters most here: a decision maker only ever sees selector_view(incident),
a whitelisted copy of the public incident packet. Outcomes, known answers and evaluator-only
details live in other files, and selector_view refuses a packet that has any of them inside.
"""
from __future__ import annotations

import copy
import re
from typing import Any

from repairbench import SCHEMA_DECISION, SCHEMA_INCIDENT, SCHEMA_OUTCOME, SCHEMA_PROTOCOL

PROVENANCE = ("fixture", "historical_replay", "prospective")

# The shared action vocabulary. Other teams can add their own as "x-<name>".
DIAGNOSTIC_ACTIONS = ("recurrence_check", "paired_comparator_check")
REPAIR_ACTIONS = ("fix_evaluator", "retrain_recipe", "ordinary_recording", "targeted_demos")
TERMINAL_ACTIONS = ("keep_current", "abstain")
ACTIONS = DIAGNOSTIC_ACTIONS + REPAIR_ACTIONS + TERMINAL_ACTIONS

COST_KEYS = ("operator_minutes", "gpu_minutes", "sim_launches", "sim_minutes")
MISSION_OUTCOMES = ("success", "failure", "inconclusive", "excluded")

# Top-level keys a decision maker may read.
SELECTOR_KEYS = ("schema", "incident_id", "provenance", "summary", "system", "mission", "failure_rule",
                 "observations", "context", "excluded_evidence", "action_menu", "budget", "explanations")
# Keys that must never reach a decision maker, at any depth of the packet.
FORBIDDEN_KEYS = {"outcome", "outcomes", "answer", "known_answer", "hidden", "withheld", "verdict",
                  "evaluator_only", "missions", "evaluation_groups", "result", "results"}

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ContractError(ValueError):
    pass


class LeakError(ContractError):
    """A packet handed to a decision maker carried outcome or evaluator-only information."""


def _need(obj: dict, key: str, typ: type | tuple, where: str) -> Any:
    if key not in obj:
        raise ContractError(f"{where}: missing '{key}'")
    if not isinstance(obj[key], typ):
        raise ContractError(f"{where}.{key}: expected {typ}, got {type(obj[key]).__name__}")
    return obj[key]


def find_forbidden(obj: Any, path: str = "$") -> list[str]:
    """Every path in obj whose key is in FORBIDDEN_KEYS."""
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}"
            if str(k).lower() in FORBIDDEN_KEYS:
                hits.append(p)
            hits += find_forbidden(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits += find_forbidden(v, f"{path}[{i}]")
    return hits


def is_action(name: str) -> bool:
    return name in ACTIONS or (isinstance(name, str) and name.startswith("x-") and len(name) > 2)


def _costs(obj: Any, where: str) -> dict:
    if not isinstance(obj, dict):
        raise ContractError(f"{where}: costs must be a dict")
    for k, v in obj.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
            raise ContractError(f"{where}.{k}: costs are non-negative numbers")
    return obj


def validate_incident(p: dict) -> dict:
    w = "incident"
    if not isinstance(p, dict):
        raise ContractError("incident: not an object")
    if _need(p, "schema", str, w) != SCHEMA_INCIDENT:
        raise ContractError(f"incident: schema must be {SCHEMA_INCIDENT}")
    if not _ID.match(_need(p, "incident_id", str, w)):
        raise ContractError("incident.incident_id: letters, digits, . _ - only")
    if _need(p, "provenance", str, w) not in PROVENANCE:
        raise ContractError(f"incident.provenance: one of {PROVENANCE}")
    _need(p, "summary", str, w)
    for k in ("system", "mission", "failure_rule", "budget"):
        _need(p, k, dict, w)
    for i, o in enumerate(_need(p, "observations", list, w)):
        if not isinstance(o, dict) or "name" not in o or "value" not in o:
            raise ContractError(f"incident.observations[{i}]: needs name and value")
    menu = _need(p, "action_menu", list, w)
    if not menu:
        raise ContractError("incident.action_menu: empty")
    for i, a in enumerate(menu):
        ww = f"incident.action_menu[{i}]"
        if not is_action(_need(a, "action", str, ww)):
            raise ContractError(f"{ww}: unknown action {a['action']!r} (use the shared names or x-<name>)")
        _need(a, "description", str, ww)
        _costs(_need(a, "costs", dict, ww), ww)
        _need(a, "needs_operator", bool, ww)
    _costs(p["budget"], "incident.budget")
    for i, e in enumerate(_need(p, "explanations", list, w)):
        if not isinstance(e, dict) or not {"id", "text", "suggests"} <= set(e):
            raise ContractError(f"incident.explanations[{i}]: needs id, text, suggests")
    bad = find_forbidden(p)
    if bad:
        raise LeakError(f"incident packet carries evaluator-only keys: {bad}")
    return p


def selector_view(incident: dict) -> dict:
    """The only thing a decision maker gets: a copy of the whitelisted public keys.

    I scan the whole packet for outcome-like keys before copying. If one slipped into a public
    packet, refusing to decide is better than deciding with the answer in hand.
    """
    bad = find_forbidden(incident)
    if bad:
        raise LeakError(f"refusing to build a selector view: evaluator-only keys at {bad}")
    validate_incident(incident)
    return copy.deepcopy({k: incident[k] for k in SELECTOR_KEYS if k in incident})


def validate_decision(r: dict) -> dict:
    w = "decision"
    if _need(r, "schema", str, w) != SCHEMA_DECISION:
        raise ContractError(f"decision: schema must be {SCHEMA_DECISION}")
    if not _ID.match(_need(r, "receipt_id", str, w)):
        raise ContractError("decision.receipt_id: letters, digits, . _ - only")
    _need(r, "incident_id", str, w)
    if not _HEX64.match(_need(r, "incident_sha256", str, w)):
        raise ContractError("decision.incident_sha256: 64 hex characters")
    dm = _need(r, "decision_maker", dict, w)
    if dm.get("kind") not in ("rule", "heuristic", "human", "external"):
        raise ContractError("decision.decision_maker.kind: rule, heuristic, human or external")
    for k in ("name", "version"):
        _need(dm, k, str, "decision.decision_maker")
    _need(r, "blind", bool, w)
    if _need(r, "stage", int, w) < 1:
        raise ContractError("decision.stage: 1 or more")
    cands = _need(r, "candidate_actions", list, w)
    chosen = _need(r, "chosen_action", str, w)
    if not is_action(chosen) or chosen not in cands:
        raise ContractError(f"decision.chosen_action {chosen!r} must be one of candidate_actions")
    _need(r, "plan", list, w)
    _need(r, "inputs_seen", list, w)
    for k in ("expected_benefit", "abstention_condition", "rationale"):
        _need(r, k, str, w)
    _costs(_need(r, "costs_committed", dict, w), "decision.costs_committed")
    bad = find_forbidden(r)
    if bad:
        raise LeakError(f"decision receipt carries evaluator-only keys: {bad}")
    return r


def validate_outcome(o: dict) -> dict:
    w = "outcome"
    if _need(o, "schema", str, w) != SCHEMA_OUTCOME:
        raise ContractError(f"outcome: schema must be {SCHEMA_OUTCOME}")
    _need(o, "outcome_id", str, w)
    _need(o, "incident_id", str, w)
    if _need(o, "provenance", str, w) not in PROVENANCE:
        raise ContractError(f"outcome.provenance: one of {PROVENANCE}")
    if _need(o, "purpose", str, w) not in ("diagnostic", "evaluation"):
        raise ContractError("outcome.purpose: diagnostic or evaluation")
    if _need(o, "status", str, w) not in ("running", "complete", "aborted"):
        raise ContractError("outcome.status: running, complete or aborted")
    _need(o, "protocol_sha256", str, w)
    for i, a in enumerate(_need(o, "arms", list, w)):
        _need(a, "arm_id", str, f"outcome.arms[{i}]")
        _need(a, "action", str, f"outcome.arms[{i}]")
    for i, m in enumerate(_need(o, "missions", list, w)):
        ww = f"outcome.missions[{i}]"
        for k in ("mission_id", "launch_id", "arm_id", "group"):
            _need(m, k, str, ww)
        _need(m, "scored", bool, ww)
        if _need(m, "outcome", str, ww) not in MISSION_OUTCOMES:
            raise ContractError(f"{ww}.outcome: one of {MISSION_OUTCOMES}")
    _costs(_need(o, "costs", dict, w), "outcome.costs")
    return o


def validate_protocol(p: dict) -> dict:
    w = "protocol"
    if _need(p, "schema", str, w) != SCHEMA_PROTOCOL:
        raise ContractError(f"protocol: schema must be {SCHEMA_PROTOCOL}")
    for k in ("protocol_id", "incident_id", "version"):
        _need(p, k, str, w)
    for k in ("hashes", "decision_makers", "budgets", "diagnostics", "evaluation", "analysis"):
        _need(p, k, dict, w)
    return p


def over_budget(costs: dict, budget: dict) -> list[str]:
    """Cost dimensions where `costs` exceeds the equal ceiling in `budget` (a missing ceiling means 0 allowed)."""
    return [f"{k}: {v} > {budget.get(k, 0)}" for k, v in sorted(costs.items()) if v > budget.get(k, 0)]
