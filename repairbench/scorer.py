"""Scoring: turn outcome packets into counts, intervals and verdicts, using only what was sealed first.

Units: the independent unit is a launch (a fresh scene). Frames, repeated attempts inside a launch and
duplicate mission rows never add to a count: missions are de-duplicated by id, and only the first
scored mission per (launch, arm) is primary.

Everything here is deterministic and pure (no file writes), so two scorers given the same packets
get byte-identical results; the CLI does the writing.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from repairbench import SCHEMA_SCORE, __version__
from repairbench.contracts import ContractError, validate_outcome
from repairbench.io import canonical_bytes, read_json, sha256_obj
from repairbench.seal import load_sealed, read_ledger, verify_case
from repairbench.selector import apply_comparator, apply_recurrence

Z95 = 1.959963984540054


# ---------- intervals ----------

def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n (n = 0 gives the uninformative (0, 1))."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def diff_unpaired(k1: int, n1: int, k2: int, n2: int) -> dict:
    """p1 - p2 with Newcombe's hybrid score interval (method 10) for independent samples."""
    p1, p2 = (k1 / n1 if n1 else float("nan")), (k2 / n2 if n2 else float("nan"))
    if not n1 or not n2:
        return {"diff": None, "lo": None, "hi": None, "method": "newcombe10-unpaired", "note": "an arm has no missions"}
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return {"diff": d, "lo": max(-1.0, lo), "hi": min(1.0, hi), "method": "newcombe10-unpaired"}


def diff_paired(a: int, b: int, c: int, d: int) -> dict:
    """p1 - p2 for paired binary outcomes (Newcombe 1998, method 10).

    a = both succeed, b = arm 1 only, c = arm 2 only, d = both fail; one pair per launch.
    """
    n = a + b + c + d
    if n == 0:
        return {"diff": None, "lo": None, "hi": None, "method": "newcombe10-paired", "note": "no pairs"}
    k1, k2 = a + b, a + c
    p1, p2 = k1 / n, k2 / n
    l1, u1 = wilson(k1, n)
    l2, u2 = wilson(k2, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    phi = (a * d - b * c) / math.sqrt(den) if den > 0 else 0.0
    dd = p1 - p2
    delta = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    eps = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return {"diff": dd, "lo": max(-1.0, dd - delta), "hi": min(1.0, dd + eps), "method": "newcombe10-paired",
            "pairs": {"both": a, "arm1_only": b, "arm2_only": c, "neither": d}, "mcnemar_exact_p": mcnemar_exact(b, c)}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# ---------- missions ----------

def unique_missions(missions: list[dict]) -> tuple[list[dict], int]:
    """De-duplicate by mission_id. Identical repeats are dropped and counted; conflicting repeats are an error."""
    seen: dict[str, dict] = {}
    dropped = 0
    for m in missions:
        mid = m["mission_id"]
        if mid in seen:
            if canonical_bytes(seen[mid]) != canonical_bytes(m):
                raise ContractError(f"mission {mid} appears twice with different contents")
            dropped += 1
            continue
        seen[mid] = m
    return list(seen.values()), dropped


def primary_missions(missions: list[dict]) -> list[dict]:
    """First scored, non-excluded mission per (launch, arm): the launch is the unit, whatever else was logged."""
    out: dict[tuple[str, str], dict] = {}
    for m in sorted(missions, key=lambda m: (m["launch_id"], m["arm_id"], m.get("order_in_launch", 0), m["mission_id"])):
        if m["scored"] and (m["launch_id"], m["arm_id"]) not in out:
            out[(m["launch_id"], m["arm_id"])] = m
    return list(out.values())


# ---------- diagnostics ----------

SEGMENT_OUTCOMES = ("did_not_reach_segment", "cleared_segment", "left_road_in_segment", "inconclusive_telemetry")


def summarise_recurrence(outcome: dict) -> dict:
    """The recurrence check, one sealed outcome per valid launch (first attempt only).

    Reports two things separately, as sealed: how many launches reached the segment, and what happened
    among those that reached it. The share the rule reads is "left the road there" over the launches
    that reached the segment with a decisive outcome. Excluded launches (harness failures, refused
    spawns, repeated scenes) get no outcome and are listed with their reasons.
    """
    validate_outcome(outcome)
    ms, dropped = unique_missions(outcome["missions"])
    prim = primary_missions(ms)
    counts = {k: 0 for k in SEGMENT_OUTCOMES}
    excluded: dict[str, int] = {}
    reached_inconclusive, rows = 0, []
    for m in sorted(prim, key=lambda m: m["launch_id"]):
        if m["outcome"] == "excluded":
            why = m.get("exclusion_reason") or "unspecified"
            excluded[why] = excluded.get(why, 0) + 1
            rows.append({"launch_id": m["launch_id"], "segment_outcome": None, "excluded": why})
            continue
        d = m.get("segment_outcome")
        if d not in SEGMENT_OUTCOMES:
            raise ContractError(f"{m['mission_id']}: segment_outcome must be one of {SEGMENT_OUTCOMES}")
        counts[d] += 1
        entered = bool(m.get("segment", {}).get("entered"))
        if d == "inconclusive_telemetry" and entered:
            reached_inconclusive += 1
        rows.append({"launch_id": m["launch_id"], "segment_outcome": d, "entered_segment": entered,
                     "flag_node": m.get("failure", {}).get("node") if m.get("failure") else None,
                     "reason": m.get("segment", {}).get("reason")})
    reached = counts["cleared_segment"] + counts["left_road_in_segment"] + reached_inconclusive
    decisive = counts["cleared_segment"] + counts["left_road_in_segment"]
    lo, hi = wilson(counts["left_road_in_segment"], decisive)
    return {"purpose": "diagnostic", "name": "recurrence_check", "outcome_id": outcome["outcome_id"],
            "status": outcome["status"], "launches_run": len(prim), "valid_launches": sum(counts.values()),
            "excluded": excluded, **counts, "reached_segment": reached, "inconclusive_after_reaching": reached_inconclusive,
            "decisive_reached": decisive,
            "left_road_share_of_decisive": (counts["left_road_in_segment"] / decisive) if decisive else None,
            "left_road_share_wilson95": [lo, hi], "duplicate_rows_dropped": dropped, "per_launch": rows}


def summarise_comparator(outcome: dict, policy_arm: str = "policy", comparator_arm: str = "comparator") -> dict:
    """Paired launches: where the policy failed the segment, did the comparator get through?"""
    validate_outcome(outcome)
    ms, dropped = unique_missions(outcome["missions"])
    by_launch: dict[str, dict[str, dict]] = {}
    for m in primary_missions(ms):
        by_launch.setdefault(m["launch_id"], {})[m["arm_id"]] = m
    pf = cp = cf = unpaired = 0
    for lid, arms in sorted(by_launch.items()):
        if policy_arm not in arms or comparator_arm not in arms or not arms[policy_arm].get("pairing_verified", False):
            unpaired += 1
            continue
        pol, com = arms[policy_arm], arms[comparator_arm]
        if pol.get("failure", {}).get("in_segment"):
            pf += 1
            if com.get("failure", {}).get("in_segment") or com["outcome"] == "failure":
                cf += 1
            elif com.get("segment", {}).get("passes", 0) >= 1:
                cp += 1
    return {"purpose": "diagnostic", "name": "paired_comparator_check", "outcome_id": outcome["outcome_id"],
            "status": outcome["status"], "launches_policy_failed": pf, "comparator_passed_where_policy_failed": cp,
            "comparator_failed_where_policy_failed": cf, "launches_not_paired": unpaired, "duplicate_rows_dropped": dropped}


# ---------- evaluation (repair arms on fresh missions) ----------

def group_table(outcome: dict, arms: list[str]) -> dict:
    """Per group and arm: missions completed / missions, launch-level, plus paired differences vs the first arm."""
    validate_outcome(outcome)
    ms, dropped = unique_missions(outcome["missions"])
    prim = [m for m in primary_missions(ms) if m["outcome"] != "excluded"]
    groups: dict[str, Any] = {}
    for g in sorted({m["group"] for m in prim}):
        gm = [m for m in prim if m["group"] == g]
        cell = {}
        for a in arms:
            am = [m for m in gm if m["arm_id"] == a]
            k = sum(m["outcome"] == "success" for m in am)
            cell[a] = {"success": k, "missions": len(am), "wilson95": list(wilson(k, len(am)))}
        base = arms[0]
        diffs = {}
        for a in arms[1:]:
            pairs = {}
            for m in gm:
                pairs.setdefault(m["launch_id"], {})[m["arm_id"]] = m
            both = [v for v in pairs.values() if a in v and base in v and v[a].get("pairing_verified") and v[base].get("pairing_verified")]
            if both and len(both) == len({m["launch_id"] for m in gm}):
                s = lambda m: m["outcome"] == "success"   # noqa: E731
                cnt = [sum(s(v[a]) and s(v[base]) for v in both), sum(s(v[a]) and not s(v[base]) for v in both),
                       sum(not s(v[a]) and s(v[base]) for v in both), sum(not s(v[a]) and not s(v[base]) for v in both)]
                diffs[a] = diff_paired(*cnt)
            else:
                diffs[a] = diff_unpaired(cell[a]["success"], cell[a]["missions"], cell[base]["success"], cell[base]["missions"])
        groups[g] = {"arms": cell, f"diff_vs_{base}": diffs}
    return {"groups": groups, "duplicate_rows_dropped": dropped}


def repair_verdict(table: dict, base: str, arm: str, analysis: dict) -> dict:
    """Question 1, by the sealed margins: is the repair worth another trial, and did it hold up elsewhere?"""
    m, tol = analysis["target_margin"], analysis["max_regression"]
    g = table["groups"]
    get = lambda grp: g.get(grp, {}).get(f"diff_vs_{base}", {}).get(arm)   # noqa: E731
    t, x, r = get("target"), get("transfer"), get("routine")
    if not t or t.get("diff") is None:
        return {"verdict": "insufficient evidence", "why": "no target missions for this arm"}
    regress = [(name, d) for name, d in (("transfer", x), ("routine", r)) if d and d.get("diff") is not None]
    if t["diff"] >= m and t["lo"] > 0 and all(d["diff"] >= -tol for _, d in regress):
        v, why = "advance to another sim trial", f"target gain {t['diff']:+.2f} (95% {t['lo']:+.2f} to {t['hi']:+.2f}) >= {m}"
    elif t["hi"] < m or any(d["diff"] < -tol and d["hi"] < 0 for _, d in regress):
        v, why = "keep current policy", "the gain can't reach the margin, or a regression elsewhere is clear"
    else:
        v, why = "insufficient evidence", "the intervals are too wide to decide at this sample size"
    missing = [n for n, d in (("transfer", x), ("routine", r)) if not d or d.get("diff") is None]
    return {"verdict": v, "why": why, "target": t, "transfer": x, "routine": r, "not_measured": missing}


# ---------- the whole case ----------

def _outcomes(case_dir: Path) -> list[tuple[Path, dict]]:
    out = []
    for p in sorted(case_dir.glob("*/*/outcome.json")):
        out.append((p, read_json(p)))
    return out


def score_case(case_dir: Path) -> dict:
    """Everything the report needs, from sealed records and complete outcome packets only."""
    case_dir = Path(case_dir)
    problems = verify_case(case_dir)
    protocol, pentry = load_sealed(case_dir, "protocol_v1")
    receipts = {}
    for e in read_ledger(case_dir):
        if e["kind"] == "decision":
            rec, _ = load_sealed(case_dir, e["name"])
            receipts[e["name"]] = {"receipt": rec, "sha256": e["sha256"], "sealed_utc": e["sealed_utc"]}
    incomplete, diagnostics, evaluations = [], {}, []
    for p, o in _outcomes(case_dir):
        validate_outcome(o)
        rel = p.relative_to(case_dir).as_posix()
        if o["protocol_sha256"] != pentry["sha256"]:
            problems.append(f"{rel}: made under a different protocol")
            continue
        if o["status"] != "complete":
            incomplete.append({"packet": rel, "status": o["status"]})
            continue
        first = min((m.get("started_utc", "") for m in o["missions"] if m.get("started_utc")), default="")
        late = [n for n, r in receipts.items() if r["receipt"]["stage"] == 1 and first and r["sealed_utc"] > first]
        if late:
            problems.append(f"{rel}: stage-1 receipts {late} were sealed after this packet's first mission started")
        if o["purpose"] == "diagnostic":
            kind = o.get("diagnostic")
            if kind == "recurrence_check":
                s = summarise_recurrence(o)
            elif kind == "paired_comparator_check":
                s = summarise_comparator(o)
            else:
                # Anything else (the reset check) is reported as recorded; the rule never reads it.
                s = {"purpose": "diagnostic", "name": kind or "unnamed", "status": o["status"],
                     "launches": len(o["missions"]), "entries": o["missions"]}
            s["packet"], s["packet_sha256"] = rel, sha256_obj(o)
            diagnostics[s["name"]] = s
        else:
            evaluations.append((rel, o))

    rb1 = next((r["receipt"] for r in receipts.values() if r["receipt"]["decision_maker"]["kind"] == "rule"
                and r["receipt"]["stage"] == 1), None)
    recomputed = None
    if rb1 and rb1["chosen_action"] == "recurrence_check" and "recurrence_check" in diagnostics:
        p = rb1["rule_parameters"]
        act, why = (apply_comparator(diagnostics["paired_comparator_check"], p) if "paired_comparator_check" in diagnostics
                    else apply_recurrence(diagnostics["recurrence_check"], p))
        recomputed = {"action": act, "why": why}
        sealed_next = [r["receipt"] for r in receipts.values() if r["receipt"]["decision_maker"]["kind"] == "rule"
                       and r["receipt"]["stage"] >= 2]
        if sealed_next and sealed_next[-1]["chosen_action"] != act:
            problems.append(f"sealed stage-{sealed_next[-1]['stage']} receipt says {sealed_next[-1]['chosen_action']}, "
                            f"the sealed plan gives {act}")

    evals = []
    for rel, o in evaluations:
        arms = [a["arm_id"] for a in o["arms"]]
        tab = group_table(o, arms)
        evals.append({"packet": rel, "arms": o["arms"], "table": tab,
                      "repair_verdicts": {a: repair_verdict(tab, arms[0], a, protocol["analysis"]) for a in arms[1:]}})
    return {"schema": SCHEMA_SCORE, "scorer_version": __version__, "case": case_dir.name,
            "protocol_sha256": pentry["sha256"], "integrity_problems": problems,
            "receipts": {n: {"sha256": r["sha256"], "sealed_utc": r["sealed_utc"],
                             "decision_maker": r["receipt"]["decision_maker"], "stage": r["receipt"]["stage"],
                             "chosen_action": r["receipt"]["chosen_action"], "costs_committed": r["receipt"]["costs_committed"],
                             "needs_operator": r["receipt"].get("needs_operator", False)}
                         for n, r in sorted(receipts.items())},
            "diagnostics": diagnostics, "next_step_from_sealed_plan": recomputed, "evaluations": evals,
            "incomplete_packets": incomplete}


def score_digest(score: dict) -> str:
    """A hash of the score for checking that two scorers agree."""
    return sha256_obj(score)
