"""The single result sheet and readable receipts, built only from sealed records and the score."""
from __future__ import annotations

from pathlib import Path

from repairbench.contracts import DIAGNOSTIC_ACTIONS, REPAIR_ACTIONS
from repairbench.io import read_json
from repairbench.seal import load_sealed


def code_integrity(proto: dict) -> list[str]:
    """Is the rule, scorer and adapter code that runs now the code whose hashes were sealed?"""
    import importlib
    import inspect
    from repairbench.io import sha256_obj
    out = []
    for key, mod in (("selector_code_sha256", "repairbench.selector"), ("scorer_code_sha256", "repairbench.scorer"),
                     ("adapter_code_sha256", "repairbench.adapters.hijacksim_sim")):
        want = proto.get("hashes", {}).get(key)
        if not want:
            continue
        try:
            have = sha256_obj(inspect.getsource(importlib.import_module(mod)))
        except Exception as e:  # noqa: BLE001 - an adapter another team doesn't have
            out.append(f"{mod}: couldn't check ({e!r})")
            continue
        out.append(f"{mod}: {'same as sealed' if have == want else 'CHANGED since sealing'}")
    return out


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _costs(c: dict) -> str:
    return ", ".join(f"{k.replace('_', ' ')} {v:g}" for k, v in sorted(c.items())) or "none"


def case_verdict(score: dict) -> dict:
    """Which of the four verdicts applies, the rule that fired and the evidence behind it."""
    rules = sorted((r for r in score["receipts"].values() if r["decision_maker"]["kind"] == "rule"), key=lambda r: r["stage"])
    if not rules:
        return {"verdict": "insufficient evidence", "why": "no sealed RepairBench decision"}
    final = rules[-1]
    act = final["chosen_action"]
    nxt = score.get("next_step_from_sealed_plan")
    if act == "fix_evaluator":
        return {"verdict": "fix evaluator", "why": "stage-0 check: the harness or the failure flag failed independent evidence"}
    if act == "keep_current":
        return {"verdict": "keep current policy", "why": (nxt or {}).get("why", "")}
    if act == "abstain":
        return {"verdict": "insufficient evidence", "why": (nxt or {}).get("why", "the sealed plan abstained")}
    if act in DIAGNOSTIC_ACTIONS:
        if act in score["diagnostics"] and nxt:
            return {"verdict": "insufficient evidence",
                    "why": f"{act} ran; the sealed plan now gives '{nxt['action']}' ({nxt['why']}). Seal it with `decide`."}
        return {"verdict": "insufficient evidence", "why": f"next step is the sealed check '{act}', not yet complete"}
    if act in REPAIR_ACTIONS:
        for ev in score["evaluations"]:
            for arm, v in ev["repair_verdicts"].items():
                if any(a["arm_id"] == arm and a["action"] == act for a in ev["arms"]):
                    return {"verdict": v["verdict"], "why": v["why"]}
        return {"verdict": "insufficient evidence", "why": f"'{act}' chosen but not yet evaluated on fresh missions"}
    return {"verdict": "insufficient evidence", "why": f"unhandled action {act}"}


def result_sheet(case_dir: Path, score: dict) -> str:
    case_dir = Path(case_dir)
    inc = read_json(case_dir / "incident.json")
    proto, _ = load_sealed(case_dir, "protocol_v1")
    rec = score["receipts"]
    rules = sorted((r for r in rec.values() if r["decision_maker"]["kind"] == "rule"), key=lambda r: r["stage"])
    ords = [r for r in rec.values() if r["decision_maker"]["kind"] == "heuristic"]
    exts = [(n, r) for n, r in rec.items() if r["decision_maker"]["kind"] in ("external", "human")]
    diag = score["diagnostics"].get("recurrence_check")
    fixture = inc["provenance"] == "fixture"
    tag = "FIXTURE (synthetic, for format checks only)" if fixture else inc["provenance"]
    v = case_verdict(score)
    L = [f"# RepairBench result sheet: {score['case']}", "",
         f"- **Incident:** {inc['incident_id']} ({tag}). {inc['summary']}",
         f"- **Protocol:** `protocol_v1` sha256 `{score['protocol_sha256'][:16]}…`; seals intact: "
         f"{'yes' if not score['integrity_problems'] else 'NO: ' + '; '.join(score['integrity_problems'])}",
         f"- **Code vs sealed hashes:** {'; '.join(code_integrity(proto)) or 'no code hashes in the protocol'}",
         f"- **Labels:** incident evidence = {inc.get('evidence_source', inc['provenance'])}; fresh launches = "
         f"{'fixture' if fixture else 'prospective trial'}.", ""]

    # the arms table
    L += ["## Arms", "",
          "| Incident | Decision maker / action | Operator / GPU cost | Target missions | Transfer missions | Routine missions |",
          "|---|---|---|---|---|---|"]
    if diag:
        reached = f"{diag['reached_segment']} of {diag['valid_launches']} valid launches reached the segment"
        among = (f"among them: left the road there {diag['left_road_in_segment']}, cleared {diag['cleared_segment']}, "
                 f"inconclusive {diag['inconclusive_after_reaching']}")
        cost = f"0 / 0 (sim: {score['diagnostics']['recurrence_check'].get('launches_run', 0)} launches)"
        L.append(f"| {inc['incident_id']} | unchanged policy (diagnostic: first attempt per fresh launch, not the "
                 f"evaluation design) | {cost} | {reached}; {among} | not run | not run |")
    for ev in score["evaluations"]:
        for a in ev["arms"]:
            cells = [ev["table"]["groups"].get(g, {}).get("arms", {}).get(a["arm_id"]) for g in ("target", "transfer", "routine")]
            fmt = lambda c: "not run" if not c else f"{c['success']}/{c['missions']} completed"   # noqa: E731
            L.append(f"| {inc['incident_id']} | arm {a['arm_id']}: {a['action']} | {_costs(a.get('costs', {}))} | "
                     f"{' | '.join(fmt(c) for c in cells)} |")
    evaluated = {a["action"] for ev in score["evaluations"] for a in ev["arms"]}
    for r in rules[-1:] + ords + [r for _, r in exts]:
        act = r["chosen_action"]
        name = f"{r['decision_maker']['name']} ({r['decision_maker']['kind']}) → {act}"
        if act in evaluated:
            continue
        if act in DIAGNOSTIC_ACTIONS or act in ("keep_current", "abstain"):
            status = "no repair made" if act in ("keep_current", "abstain") else "check, not a repair"
            L.append(f"| {inc['incident_id']} | {name} | 0 / 0 | {status} | {status} | {status} |")
        else:
            L.append(f"| {inc['incident_id']} | {name} | planned: {_costs(r['costs_committed'])}; not spent | "
                     f"unobserved | unobserved | unobserved |")
    L.append("")

    # the two verdicts
    L += ["## Verdicts", ""]
    q1 = "not tested: no repair has been run on fresh missions"
    for ev in score["evaluations"]:
        for arm, rv in ev["repair_verdicts"].items():
            t = rv.get("target") or {}
            q1 = (f"arm {arm}: **{rv['verdict']}**. {rv['why']}. Target diff {t.get('diff')} "
                  f"(95% {t.get('lo')} to {t.get('hi')}); not measured: {rv.get('not_measured') or 'none'}.")
    L.append(f"1. **Repair vs unchanged, including transfer:** {q1}")
    rb_act = rules[-1]["chosen_action"] if rules else None
    od_act = ords[0]["chosen_action"] if ords else None
    if rb_act and od_act and rb_act == od_act:
        q2 = f"agreement: both chose {rb_act}; no advantage is claimed."
    elif od_act and od_act not in evaluated:
        spent = (diag or {}).get("launches_run", 0)
        q2 = (f"**unanswered.** The heuristic chose {od_act} (planned: {_costs(ords[0]['costs_committed'])}); it was not "
              f"run, so its outcome is unobserved and nothing is ranked. RepairBench's path so far: "
              f"{' → '.join(r['chosen_action'] for r in rules)}, spending 0 operator and 0 GPU minutes plus {spent} "
              f"simulator launches on its check. Cheaper is a fact here; better is not shown.")
    else:
        q2 = "see the arms table: both chosen actions were evaluated on the same design."
    L += [f"2. **RepairBench vs ordinary response under the equal budget:** {q2}", "",
          f"**Case verdict: {v['verdict']}.** {v['why']}", ""]

    # the diagnostic itself
    if diag:
        lo, hi = diag["left_road_share_wilson95"]
        L += ["## Recurrence check (sealed before the first launch)", "",
              f"- Launches run: {diag['launches_run']}; valid: {diag['valid_launches']}; excluded: "
              f"{diag['excluded'] or 'none'}.",
              f"- Reached the segment: **{diag['reached_segment']} of {diag['valid_launches']}**. Did not reach it: "
              f"{diag['did_not_reach_segment']}. Inconclusive telemetry: {diag['inconclusive_telemetry']} "
              f"({diag['inconclusive_after_reaching']} after reaching it).",
              f"- Among those that reached it: **left the road there {diag['left_road_in_segment']}**, "
              f"**cleared it {diag['cleared_segment']}**, inconclusive {diag['inconclusive_after_reaching']}.",
              f"- Left the road there, share of decisive launches: {_pct(diag['left_road_share_of_decisive'])} "
              f"(Wilson 95% {_pct(lo)} to {_pct(hi)}, n = {diag['decisive_reached']}).", "",
              "| Launch | Outcome | Entered segment | How the first attempt ended | Note |", "|---|---|---|---|---|"]
        # What happened elsewhere comes straight from the packet: an attempt can clear the segment and
        # still fail later in the same horizon, and that belongs in the sheet even though it isn't this incident.
        packet = read_json(case_dir / diag["packet"]) if diag.get("packet") else {"missions": []}
        ends = {m["launch_id"]: m.get("failure") for m in packet["missions"]}
        later = []
        for r in diag["per_launch"]:
            f = ends.get(r["launch_id"])
            how = "no intervention within the horizon"
            if f:
                how = f"{f.get('cause')} at node {f.get('node')} (cte {f.get('cte', 0):+.2f})"
                if r.get("segment_outcome") == "cleared_segment":
                    later.append(f"{r['launch_id']}: cleared the segment, then {how}, outside the segment")
            L.append(f"| {r['launch_id']} | {r.get('segment_outcome') or 'excluded: ' + str(r.get('excluded'))} | "
                     f"{r.get('entered_segment', '')} | {how} | {r.get('reason') or ''} |")
        L += ["", "**What happened elsewhere (first attempts, inside the horizon):** " +
              ("; ".join(later) + ". Not this incident and not pooled with it; a candidate for its own case."
               if later else "no other intervention."), ""]
    other = {k: s for k, s in score["diagnostics"].items() if k not in ("recurrence_check", "paired_comparator_check")}
    for k, s in other.items():
        L += [f"## {k} (separate; never pooled with the recurrence check)", "",
              f"- Status: {s['status']}; launches: {s['launches']}. Details are in `{s['packet']}`.", ""]
    if score["incomplete_packets"]:
        L += ["## Incomplete packets (not scored)", ""] + [f"- {p['packet']}: {p['status']}" for p in score["incomplete_packets"]] + [""]

    ran = [f"{k} ({s['status']})" for k, s in score["diagnostics"].items()] + [ev["packet"] for ev in score["evaluations"]]
    not_run = [k for k in proto.get("diagnostics", {}) if k not in score["diagnostics"]]
    if not score["evaluations"]:
        not_run.append("evaluation of any repair arm (target / transfer / routine groups)")
    unobserved = [f"{r['decision_maker']['name']}: {r['chosen_action']}" for r in ords + [r for _, r in exts]
                  if r["chosen_action"] not in evaluated and r["chosen_action"] not in DIAGNOSTIC_ACTIONS]
    L += ["## What ran, what failed, what was not run", "",
          f"- **Ran:** {', '.join(ran) or 'nothing yet'}.",
          f"- **Failed:** {', '.join(p['packet'] + ' ' + p['status'] for p in score['incomplete_packets']) or 'none'}.",
          f"- **Not run:** {', '.join(not_run) or 'nothing'}.",
          f"- **Unobserved (chosen but never run, so not ranked):** {', '.join(unobserved) or 'none'}.", ""]
    L += ["## Sealed decisions", ""]
    for n, r in rec.items():
        L.append(f"- `{n}` ({r['decision_maker']['kind']} {r['decision_maker']['name']} v{r['decision_maker']['version']}, "
                 f"stage {r['stage']}): **{r['chosen_action']}**; committed {_costs(r['costs_committed'])}; sealed "
                 f"{r['sealed_utc']}; sha256 `{r['sha256'][:16]}…`")
    L += ["", "## Limits", "",
          "- One incident. A repeatable advantage for the selector needs many prospectively selected, independent incidents.",
          "- The ordinary response is a named heuristic, not a blind engineer.",
          "- Simulation only; one simulator build; one checkpoint.",
          f"- Analysis margins sealed in the protocol: target gain {proto['analysis']['target_margin']}, regression "
          f"tolerance {proto['analysis']['max_regression']}.", ""]
    return "\n".join(L)


def protocol_markdown(proto: dict, sha256: str) -> str:
    """The sealed protocol in words. The JSON in sealed/ stays the authority; this is a reading copy."""
    L = [f"# Protocol {proto['protocol_id']} (v{proto['version']})", "",
         f"Sealed copy: `sealed/protocol_v1.json`, sha256 `{sha256}`. Created {proto.get('created_utc')}.", "",
         "## Hashes sealed", ""] + [f"- {k}: `{v}`" for k, v in sorted(proto["hashes"].items())]
    L += ["", "## Decision makers", ""] + [f"- **{k}:** {v}" for k, v in proto["decision_makers"].items()]
    L += ["", "## Budgets", "", f"- Per decision maker (equal ceilings): {proto['budgets'].get('per_decision_maker_ceiling')}",
          f"- Experiment: {proto['budgets'].get('experiment_budget', 'n/a')}"]
    for name, d in proto["diagnostics"].items():
        L += ["", f"## Diagnostic: {name}", ""]
        for k, v in d.items():
            if isinstance(v, dict):
                L.append(f"- **{k}:**")
                L += [f"  - {kk}: {vv}" for kk, vv in v.items()]
            else:
                L.append(f"- **{k}:** {v}")
    L += ["", "## Evaluation (later)", ""] + [f"- **{k}:** {v}" for k, v in proto["evaluation"].items()]
    L += ["", "## Analysis", ""] + [f"- **{k}:** {v}" for k, v in proto["analysis"].items()]
    L += ["", "## Disclosures", ""] + [f"- {x}" for x in proto.get("disclosures", [])]
    return "\n".join(L) + "\n"


def readable_receipt(rec: dict) -> str:
    """A receipt in words: what was chosen, what would change it, what it commits to spend."""
    obs = rec.get("discriminating_observation") or {}
    lines = [f"# {rec['receipt_id']}", "",
             f"- **Decision maker:** {rec['decision_maker']['name']} ({rec['decision_maker']['kind']}, v{rec['decision_maker']['version']})",
             f"- **Stage {rec['stage']}: chose `{rec['chosen_action']}`** from {', '.join(rec['candidate_actions'])}",
             f"- **Why:** {rec['rationale']}",
             f"- **Expected benefit:** {rec['expected_benefit']}",
             f"- **Commits to spend:** {_costs(rec['costs_committed'])}" + (f" (over budget: {rec['over_budget']})" if rec.get("over_budget") else ""),
             f"- **Would abstain when:** {rec['abstention_condition']}"]
    if obs:
        lines.append(f"- **Discriminating observation:** {obs.get('name')}: {str(obs.get('what')).rstrip('.')}. "
                     f"What changes the decision: {obs.get('changes_decision')}")
    for step in rec.get("plan", []):
        lines.append(f"  - stage {step['stage']}: if {step['if']} → {step['then']}")
    lines.append(f"- **Sealed:** {rec.get('sealed_utc', 'not yet')}")
    return "\n".join(lines) + "\n"


# ---------- evaluator cases ----------

def _md_cell(x: object) -> str:
    """One Markdown table cell. A bare | starts a new column, so text like |cte| has to be escaped as \\|."""
    return str(x).replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def _md_row(cells: list) -> str:
    return "| " + " | ".join(_md_cell(c) for c in cells) + " |"


def _md_table(header: list, rows: list[list]) -> list[str]:
    return [_md_row(header), "|" + "---|" * len(header), *(_md_row(r) for r in rows)]


CLIP_KIND = {"logged_departure": "window ends on a logged flag", "largest_cte_no_flag": "largest |cte| with no flag",
             "ordinary_turn": "sharpest turn with no flag", "random_no_flag": "random stretch with no flag"}


def _sec(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f} s"


def _sentence(text: str) -> str:
    text = text.strip()
    return (text[:1].upper() + text[1:]).rstrip(".") + "." if text else ""


def _flags_by_clip(r: dict, clips: list[dict], labels: dict) -> dict[str, float | None]:
    """Labeled departure -> its time to flag (None = missed), checked against the saved counts.

    The scorer walks a split's clips in key order and appends one time per flagged departure, so the k-th
    flagged clip owns time_to_flag_s[k]. If score.json and the sealed key and labels disagree, I refuse.
    """
    by = {lab: [c["clip_id"] for c in clips if labels[c["clip_id"]]["label"] == lab] for lab in ("yes", "no", "unclear")}
    flagged = [cid for cid in by["yes"] if cid not in set(r["missed"])]
    problems = []
    if len(by["yes"]) != r["departures"]:
        problems.append(f"{len(by['yes'])} clips labeled yes but departures = {r['departures']}")
    if not set(r["missed"]) <= set(by["yes"]):
        problems.append(f"missed clips not labeled yes: {sorted(set(r['missed']) - set(by['yes']))}")
    if len(flagged) != len(r["time_to_flag_s"]):
        problems.append(f"{len(flagged)} flagged departures but {len(r['time_to_flag_s'])} times to flag")
    if len(by["no"]) != r["ordinary_clips"] or len(by["unclear"]) != r["unclear"]:
        problems.append("ordinary or unclear counts differ")
    if not set(r["false_alarms"]) <= set(by["no"]):
        problems.append("a false alarm is on a clip not labeled no")
    if problems:
        raise ValueError("score.json and the sealed key and labels disagree: " + "; ".join(problems))
    times = dict(zip(flagged, r["time_to_flag_s"]))
    return {cid: times.get(cid) for cid in by["yes"]}


def _count_rows(cols: list[dict], n_clips: int | None) -> list[list]:
    def one(r: dict) -> list:
        return [r["departures"], r["departures"] - len(r["missed"]),
                f"{len(r['missed'])}" + (f" ({', '.join(r['missed'])})" if r["missed"] else ""),
                r["ordinary_clips"],
                f"{len(r['false_alarms'])}" + (f" ({', '.join(r['false_alarms'])})" if r["false_alarms"] else ""),
                r["unclear"], ", ".join(_sec(t) for t in r["time_to_flag_s"]) or "none", _sec(r["median_time_to_flag_s"])]
    names = ["Labeled departures", "Flagged (0.5 s before to 5 s after the first off panel)", "Missed",
             "Ordinary clips (labeled no)", "False alarms in ordinary clips", "Unclear",
             "Time to flag, each flagged departure", "Median time to flag"]
    vals = [one(r) for r in cols]
    rows = [[n, *(v[i] for v in vals)] for i, n in enumerate(names)]
    return ([["Clips", *([n_clips] * len(cols))]] if n_clips is not None else []) + rows


def evaluator_markdown(case: str, res: dict, *, clips: list[dict] | None = None, labels: dict | None = None,
                       current: dict | None = None, score_sha256: str | None = None,
                       labels_source: str | None = None, ledger: list[dict] | None = None,
                       flag_window_s: float = 5.0) -> str:
    """The evaluator case's result page. Every table cell goes through _md_cell, so |cte| can't shift columns.

    With only (case, res) it shows the saved counts; given the sealed key, labels, protocol evaluator and
    ledger (evaluator_report passes them) it also lists each labeled departure and the sealed records.
    """
    alt = res.get("alternative") or {}
    ev_alt = res.get("evaluation_alternative")
    cur_name = (f"|cte| > {current['off_road_abs_cte']:g} for {current['offroad_frames']} frames in a row, "
                "plus stuck and wrong way" if current else "the runner's current rules")
    alt_name = f"same rules, |cte| > {alt['limit']:g}" if alt.get("limit") else None
    L = [f"# Evaluator case {case}: result", "",
         f"**Decision (sealed as `decision_s2`): {res['decision']}.** {_sentence(res['why'])}", ""]
    if score_sha256:
        L += [f"Rendered from `score.json` (sha256 `{score_sha256[:16]}…`), the score whose hash is sealed in "
              "`decision_s2`. Nothing was re-scored.", ""]
    sections = (("evaluation", "Held-out evaluation clips (untouched until scoring)", res["evaluation_current"], ev_alt),
                ("development", "Development clips (used to decide whether a change was warranted and to set the "
                                "alternative)", res["development_current"], None))
    for split, title, r_cur, r_alt in sections:
        sc = [c for c in clips if c["split"] == split] if clips is not None else None
        cols = [r_cur] + ([r_alt] if r_alt else [])
        header = ["", f"Current: {cur_name}"] + ([f"Alternative: {alt_name}"] if r_alt else [])
        L += [f"## {title}", "", *_md_table(header, _count_rows(cols, len(sc) if sc is not None else None)), ""]
        if split == "evaluation" and not r_alt:
            L += ["No alternative was compared on these clips: none was defined on the development clips.", ""]
        if sc is not None and labels is not None:
            per = [_flags_by_clip(r, sc, labels) for r in cols]
            rows = []
            for c in sc:
                cid = c["clip_id"]
                if cid not in per[0]:
                    continue                      # not a labeled departure
                verdicts = [f"flagged, {_sec(p[cid])}" if p[cid] is not None else "missed" for p in per]
                rows.append([cid, CLIP_KIND.get(c["kind"], c["kind"]), labels[cid]["first_off_panel"], *verdicts])
            L += ["Each labeled departure:", "",
                  *_md_table(["Clip", "How the clip was chosen", "First off panel", "Current evaluator",
                              *(["Alternative"] if r_alt else [])], rows), ""]
    if alt.get("limit"):
        alt_text = (f"|cte| > {alt['limit']:g}, the midpoint between the largest |cte| on the road "
                    f"({alt['on_surface_max_cte']:.2f}) and the smallest at a first off panel ({alt['first_off_min_cte']:.2f}).")
    elif alt.get("first_off_min_cte") is not None:
        alt_text = (f"not defined. A development frame labeled on the road reached |cte| {alt['on_surface_max_cte']:.2f}, "
                    f"while a labeled first-off frame was at |cte| {alt['first_off_min_cte']:.2f}, so no single |cte| "
                    "limit separates on from off.")
    else:
        alt_text = f"not defined: {alt.get('why', 'no reason recorded')}."
    L += [f"- **Change warranted on development clips:** {'yes' if res['change_warranted'] else 'no'}.",
          f"- **Alternative (one lower |cte| limit, set on development clips only):** {alt_text}", ""]
    if clips:
        steps = sorted(b["t"] - a["t"] for c in clips for a, b in zip(c["panels"], c["panels"][1:]))
        step = steps[len(steps) // 2]
        L += ["## How to read the times", "",
              "- A time to flag runs from the first panel the reviewer marked off the road to the evaluator's flag.",
              f"- Panels are {step:.2f} s apart, so the times move in {step:.2f} s steps. The car may have left up to one "
              f"panel earlier, so a measured time can be short by up to {step:.2f} s.",
              "- A window that ends on a logged flag also caps the time at the panels left after the first off panel."]
        # A logged-flag window counted as missed means its flag came after the window the protocol allows.
        missed = set(res["evaluation_current"]["missed"]) | set(res["development_current"]["missed"])
        for c in clips:
            if c["kind"] == "logged_departure" and c["clip_id"] in missed and labels:
                k = labels[c["clip_id"]]["first_off_panel"]
                gap = c["panels"][-1]["t"] - c["panels"][k - 1]["t"]
                flag = c.get("why", "window ends on a logged flag").replace("window ends on ", "")
                L.append(f"- {c['clip_id']} ({c['split']}) ends on {flag} {gap:.2f} s after its first off panel, outside "
                         f"the {flag_window_s:g} s the protocol allows, so it counts as missed.")
        L.append("")
    if ledger:
        L += ["## Sealed records", "", *_md_table(["Record", "Kind", "sha256", "Sealed (UTC)"],
                                                  [[e["name"], e["kind"], f"`{e['sha256'][:16]}…`", e["sealed_utc"]]
                                                   for e in ledger]), ""]
        if labels_source:
            L += [f"The labels were sealed from `{labels_source}`.", ""]
    return "\n".join(L)


def evaluator_report(case_dir: Path) -> str:
    """The evaluator result page rebuilt from the saved score and the sealed records only (no rescoring).

    I refuse to render a score.json that isn't the score whose hash was sealed in decision_s2.
    """
    from repairbench.io import sha256_obj
    from repairbench.seal import read_ledger
    case_dir = Path(case_dir)
    res = read_json(case_dir / "score.json")
    d2, _ = load_sealed(case_dir, "decision_s2")
    have = sha256_obj(res)
    if have != d2.get("score_sha256"):
        raise ValueError(f"score.json (sha256 {have[:12]}…) is not the score sealed in decision_s2 "
                         f"({str(d2.get('score_sha256'))[:12]}…); refusing to render it")
    key, _ = load_sealed(case_dir, "clip_key_v1")
    lab, _ = load_sealed(case_dir, "labels_v1")
    proto, _ = load_sealed(case_dir, "protocol_v1")
    params = proto["evaluation"].get("sample", {}).get("parameters", {})
    return evaluator_markdown(case_dir.name, res, clips=key["clips"], labels=lab["labels"],
                              current=proto["evaluation"]["current_evaluator"], score_sha256=have,
                              labels_source=lab.get("source_file"), ledger=read_ledger(case_dir),
                              flag_window_s=float(params.get("flag_window_after_onset_s", 5.0)))


def write_new_version(path: Path, text: str) -> tuple[Path, bool]:
    """Write text to path, or to path_v2, _v3, ... if path exists. I never overwrite a result page.

    If an existing version already holds exactly this text, nothing is written and that version is returned.
    """
    from repairbench.io import write_text_atomic
    path = Path(path)
    versions = [path] + sorted(path.parent.glob(f"{path.stem}_v*{path.suffix}"),
                               key=lambda p: int(p.stem.rsplit("_v", 1)[1]) if p.stem.rsplit("_v", 1)[1].isdigit() else 0)
    for p in versions:
        if p.exists() and p.read_text(encoding="utf-8") == text:
            return p, False
    out, k = path, 2
    while out.exists():
        out, k = path.with_name(f"{path.stem}_v{k}{path.suffix}"), k + 1
    write_text_atomic(out, text)
    return out, True
