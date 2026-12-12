"""python -m repairbench <command>

  doctor       check this machine (writes nothing)
  inventory    list cases, their seals and packets (writes nothing)
  demo         run the bundled FIXTURE end to end in a fresh folder (offline, no GPU, no simulator)
  challenge    export the blind-challenge packet for an incident (public view only)
  decide       seal the protocol and the decisions that are due (stage 1, or the next stage of a sealed plan)
  evaluate     score sealed decisions against complete outcome packets -> score.json
  report       write RESULT_SHEET.md from score.json
  hijacksim    the HijackSim adapter: ingest | checkpoint-check | protocol | recurrence | reset-check

--help, doctor, inventory and every --dry-run never create or change a file.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from repairbench import __version__
from repairbench.contracts import DIAGNOSTIC_ACTIONS, selector_view, validate_decision, validate_incident, validate_protocol
from repairbench.io import default_out_root, read_json, sha256_obj, utc_now, write_json_atomic, write_text_atomic
from repairbench.runlog import RunLog
from repairbench.seal import is_sealed, load_sealed, read_ledger, seal, verify_case

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _case(arg: str) -> Path:
    p = Path(arg)
    if not p.is_absolute() and not p.exists():
        p = default_out_root() / arg
    return p.resolve()


def _log(case_dir: Path | None, stage: str, dry: bool) -> RunLog:
    return RunLog(stage, None if (dry or case_dir is None) else case_dir / "logs")


# ---------- decide ----------

def _latest_rule(case_dir: Path) -> dict | None:
    names = [e["name"] for e in read_ledger(case_dir) if e["kind"] == "decision" and e["name"].startswith("receipt_rule_s")]
    if not names:
        return None
    return load_sealed(case_dir, max(names, key=lambda n: int(n.rsplit("_s", 1)[1])))[0]


def decide(case_dir: Path, submit: Path | None = None, dry_run: bool = False) -> list[tuple[str, str]]:
    """Seal whatever is due, in order: the protocol, the stage-1 decisions, then the rule's next stage."""
    from repairbench.scorer import summarise_comparator, summarise_recurrence
    from repairbench.selector import external_decision, ordinary_response, repairbench_rule
    log = _log(case_dir, "decide", dry_run)
    inc = validate_incident(read_json(case_dir / "incident.json"))
    view, isha = selector_view(inc), sha256_obj(inc)
    due: list[tuple[str, str, dict]] = []
    if not is_sealed(case_dir, "protocol_v1"):
        draft = case_dir / "protocol_draft.json"
        if not draft.exists():
            raise SystemExit(f"No protocol yet: {draft} is missing (build it with the adapter, or run the demo).")
        proto = validate_protocol(read_json(draft))
        if proto["hashes"]["incident_public_sha256"] != isha:
            raise SystemExit("The protocol draft was built for a different incident packet; rebuild it.")
        due.append(("protocol_v1", "protocol", proto))
    if not is_sealed(case_dir, "receipt_rule_s1"):
        due.append(("receipt_rule_s1", "decision", validate_decision(repairbench_rule(view, isha))))
    if not is_sealed(case_dir, "receipt_ordinary_s1"):
        due.append(("receipt_ordinary_s1", "decision", validate_decision(ordinary_response(view, isha))))
    if submit is not None:
        body = validate_decision(external_decision(view, isha, read_json(submit)))
        due.append((f"receipt_external_{body['decision_maker']['name']}_s1", "decision", body))
    latest = _latest_rule(case_dir)
    if latest and latest["chosen_action"] in DIAGNOSTIC_ACTIONS:
        # The next stage reads only the rule's own diagnostics, complete ones, through their summaries.
        summ, shas = {}, {}
        for p in sorted(case_dir.glob("diagnostics/*/outcome.json")):
            o = read_json(p)
            if o.get("status") != "complete" or o.get("diagnostic") not in DIAGNOSTIC_ACTIONS:
                continue
            summ[o["diagnostic"]] = (summarise_recurrence if o["diagnostic"] == "recurrence_check" else summarise_comparator)(o)
            shas[o["diagnostic"]] = sha256_obj(o)
        if latest["chosen_action"] in summ:
            s1 = load_sealed(case_dir, "receipt_rule_s1")[0]
            body = validate_decision(repairbench_rule(view, isha, diagnostics=summ, params=s1["rule_parameters"],
                                                      diagnostics_sha256=shas))
            name = f"receipt_rule_s{body['stage']}"
            if not is_sealed(case_dir, name):
                due.append((name, "decision", body))
    done = []
    for name, kind, body in due:
        if dry_run:
            log.event("would_seal", name=name, kind=kind, chosen=body.get("chosen_action"))
            continue
        entry = seal(case_dir, name, kind, body)
        log.event("sealed", name=name, kind=kind, sha256=entry["sha256"], chosen=body.get("chosen_action"))
        if kind == "decision":
            from repairbench.report import readable_receipt
            write_text_atomic(case_dir / "receipts" / f"{name}.md", readable_receipt(load_sealed(case_dir, name)[0]))
        done.append((name, body.get("chosen_action", kind)))
    if not due:
        log.event("nothing_due", note="everything that can be sealed now is sealed")
    return done


# ---------- evaluate / report / challenge ----------

def evaluate(case_dir: Path, dry_run: bool = False) -> dict:
    from repairbench.scorer import score_case, score_digest
    log = _log(case_dir, "evaluate", dry_run)
    with log.step("score", case=case_dir.name):
        score = score_case(case_dir)
    digest = score_digest(score)
    log.event("scored", score_sha256=digest, problems=len(score["integrity_problems"]),
              incomplete=len(score["incomplete_packets"]))
    if not dry_run:
        write_json_atomic(case_dir / "score.json", {**score, "score_sha256": digest})
    return score


def report(case_dir: Path, dry_run: bool = False) -> str:
    from repairbench.report import case_verdict, protocol_markdown, result_sheet
    from repairbench.scorer import score_case
    score = score_case(case_dir)
    text = result_sheet(case_dir, score)
    if not dry_run:
        write_text_atomic(case_dir / "RESULT_SHEET.md", text)
        proto, pentry = load_sealed(case_dir, "protocol_v1")
        write_text_atomic(case_dir / "PROTOCOL_v1.md", protocol_markdown(proto, pentry["sha256"]))
    v = case_verdict(score)
    print(f"case verdict: {v['verdict']} | {v['why']}")
    return text


def challenge(case_dir: Path, to: Path | None, dry_run: bool = False) -> dict:
    inc = validate_incident(read_json(case_dir / "incident.json"))
    view, isha = selector_view(inc), sha256_obj(inc)
    packet = {"challenge": "repairbench.challenge/1", "incident_sha256": isha, "incident": view,
              "how_to_submit": "Read the incident, pick one action from incident.action_menu within incident.budget, fill "
                               "in decision_template, and send it back. You won't see any outcome first; the organiser "
                               "seals it with `python -m repairbench decide --case <case> --submit <your file>`.",
              "decision_template": {"decision_maker": "your name or team", "incident_sha256": isha,
                                    "chosen_action": "one action from incident.action_menu", "rationale": "",
                                    "expected_benefit": "", "abstention_condition": "", "plan": [], "blind": True}}
    if not dry_run:
        write_json_atomic(to or case_dir / "challenge_packet.json", packet)
    return packet


# ---------- doctor / inventory ----------

def doctor() -> int:
    ok = True

    def line(status: str, what: str) -> None:
        nonlocal ok
        ok &= status != "FAIL"
        print(f"{status:<5} {what}")
    line("OK" if sys.version_info >= (3, 11) else "FAIL", f"Python {sys.version.split()[0]} (needs 3.11+)")
    line("OK", f"repairbench {__version__} imports (core needs no GPU, simulator, network or LLM)")
    root = default_out_root()
    parent = root if root.exists() else root.parent
    line("OK" if parent.exists() and os.access(parent, os.W_OK) else "WARN", f"output root {root} (writable: {os.access(parent, os.W_OK)})")
    line("OK" if (FIXTURES / "demo_incident.json").exists() else "FAIL", "bundled fixture present")
    try:
        from repairbench.adapters import hijacksim_sim as hs
        line("OK", f"HijackSim adapter imports; frozen tracks refused: {sorted(hs.frozen_tracks())}")
        exe = hs.PROJECT_ROOT / hs._toml("configs/drive.toml")["sim"]["exe"]
        line("OK" if exe.exists() else "WARN", f"simulator exe {'found' if exe.exists() else 'missing'}: {exe}")
        from hijacksim.drive.closed_loop import port_open
        cfg = hs._toml("configs/drive.toml")["sim"]
        busy = port_open(cfg["host"], cfg["port"])
        line("WARN" if busy else "OK", f"simulator port {cfg['port']} {'busy (close donkey_sim.exe before a launch)' if busy else 'free'}")
        import torch
        line("OK" if torch.cuda.is_available() else "WARN", f"torch {torch.__version__}, CUDA {torch.cuda.is_available()}")
    except Exception as e:  # noqa: BLE001 - the core works without the adapter
        line("WARN", f"HijackSim adapter unavailable ({e!r}); the core and the demo still work")
    print("doctor:", "OK" if ok else "problems above")
    return 0 if ok else 1


def inventory(root: Path) -> int:
    if not root.exists():
        print(f"no cases yet under {root}")
        return 0
    for case in sorted(p for p in root.iterdir() if (p / "incident.json").exists()):
        inc = read_json(case / "incident.json")
        ledger = read_ledger(case)
        problems = verify_case(case)
        packets = [(p.relative_to(case).as_posix(), read_json(p).get("status")) for p in sorted(case.glob("*/*/outcome.json"))]
        print(f"{case.name}: {inc['incident_id']} [{inc['provenance']}]")
        print(f"  sealed: {[e['name'] for e in ledger] or 'nothing'}; seals {'intact' if not problems else problems}")
        print(f"  packets: {packets or 'none'}; score: {'yes' if (case / 'score.json').exists() else 'no'}")
    return 0


# ---------- demo ----------

def demo(out: Path | None) -> Path:
    """The bundled FIXTURE, end to end, in a fresh folder. Synthetic: it proves the format, not a result."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    case = (out or default_out_root() / f"demo-{stamp}").resolve()
    if case.exists() and any(case.iterdir()):
        raise SystemExit(f"{case} isn't empty; the demo always runs in a fresh folder")
    case.mkdir(parents=True, exist_ok=True)
    inc = read_json(FIXTURES / "demo_incident.json")
    write_json_atomic(case / "incident.json", inc)
    proto = read_json(FIXTURES / "demo_protocol.json")
    proto["hashes"]["incident_public_sha256"] = sha256_obj(inc)
    proto["created_utc"] = utc_now()
    write_json_atomic(case / "protocol_draft.json", proto)
    # Seal protocol_v1, both stage-1 decisions and a blind-challenge submission, all before any outcome
    # exists: a decision sealed after its outcomes is flagged by the scorer, as it should be.
    decide(case, submit=FIXTURES / "demo_external_decision.json")
    hidden = read_json(FIXTURES / "demo_hidden_recurrence.json")
    hidden["protocol_sha256"] = load_sealed(case, "protocol_v1")[1]["sha256"]
    for m in hidden["missions"]:
        m["started_utc"] = utc_now()              # the fixture "runs" now, after the decisions were sealed
    write_json_atomic(case / "diagnostics" / "recurrence_v1" / "outcome.json", hidden)
    decide(case)                                  # stage 2, applied mechanically from the sealed plan
    evaluate(case)
    report(case)
    print(f"demo case (FIXTURE): {case}\nresult sheet: {case / 'RESULT_SHEET.md'}")
    return case


# ---------- the HijackSim adapter ----------

def hijacksim(args: argparse.Namespace) -> int:
    from repairbench.adapters import hijacksim_sim as hs
    if args.hcmd == "ingest":
        case = (Path(args.out) if args.out else default_out_root()).resolve() / args.case
        if (case / "incident.json").exists():
            raise SystemExit(f"{case} already has an incident; cases are never overwritten (use a new --case name)")
        log = _log(case, "hijacksim.ingest", args.dry_run)
        with log.step("ingest", run=args.run):
            public, withheld, checks = hs.build_incident(args.run, args.case)
        fe = public["observations"][0]["value"]
        log.event("incident", attempts=fe["attempts"], reached_segment=fe["attempts_reaching_segment"],
                  flagged_in_segment=fe["attempts_flagged_off_road_in_segment"], launches=fe["launches"])
        if not args.dry_run:
            write_json_atomic(case / "incident.json", public)
            write_json_atomic(case / "incident.withheld.json", withheld)
            write_json_atomic(case / "checks" / "ingest_checks.json", checks)
            print(f"case folder: {case}")
        return 0
    case = _case(args.case)
    log = _log(case, f"hijacksim.{args.hcmd}", getattr(args, "dry_run", False))
    if args.hcmd == "checkpoint-check":
        with log.step("checkpoint_check"):
            res = hs.checkpoint_check(case, read_json(case / "incident.json"), log)
        return 0 if res["matches_incident_weights"] and res["reproduces_logged_commands"] and res["source_files_unchanged"] else 1
    if args.hcmd == "protocol":
        if is_sealed(case, "protocol_v1"):
            raise SystemExit("protocol_v1 is already sealed; a change needs a new protocol version")
        proto = hs.build_protocol(case, read_json(case / "incident.json"), read_json(case / "incident.withheld.json"),
                                  read_json(case / "checks" / "checkpoint_check.json"))
        if not args.dry_run:
            write_json_atomic(case / "protocol_draft.json", proto)
        log.event("protocol_draft", segment=str(proto["diagnostics"]["recurrence_check"]["parameters"]["segment_nodes"]),
                  launches=proto["diagnostics"]["recurrence_check"]["parameters"]["launches"])
        return 0
    if args.hcmd == "recurrence":
        hs.run_recurrence(case, log, dry_run=args.dry_run)
        return 0
    if args.hcmd == "reset-check":
        hs.run_reset_check(case, log, dry_run=args.dry_run)
        return 0
    if args.hcmd.startswith("surface-"):
        return _surface(args, case, log)
    if args.hcmd == "evaluator-report":
        # Re-render the result page from the saved score.json and the sealed records. No rescoring, and the
        # page is written as a new version (EVALUATOR_RESULT_v2.md, ...) rather than over an existing one.
        from repairbench.report import evaluator_report, write_new_version
        text = evaluator_report(case)          # refuses a score.json that doesn't match decision_s2
        if args.dry_run:
            log.event("evaluator_report.dry_run", case=case.name, chars=len(text))
            print(text)
            return 0
        out, wrote = write_new_version(case / "EVALUATOR_RESULT.md", text)
        log.event("evaluator_report.rendered", case=case.name, path=out.name, written=wrote)
        print(f"{'wrote' if wrote else 'already current'}: {out}")
        return 0
    if args.hcmd in ("evaluator-case", "evaluator-score"):
        from repairbench.adapters import hijacksim_evaluator as he
        if args.dry_run:
            log.event("evaluator.dry_run", case=case.name, command=args.hcmd)
            return 0
        if args.hcmd == "evaluator-case":
            built = he.open_case(case, log)
            print(f"labeling packet: {case / 'labeling'} ({built['clips']} clips)")
        else:
            res = he.score_case(case, Path(args.labels), log)
            from repairbench.report import evaluator_report, write_new_version
            out, _ = write_new_version(case / "EVALUATOR_RESULT.md", evaluator_report(case))
            print(f"decision: {res['decision']} | {res['why']}")
            print(f"result page: {out}")
        return 0
    raise SystemExit(f"unknown hijacksim command {args.hcmd}")


def _surface(args, case: Path, log) -> int:
    """The road-edge trial (repairbench/adapters/hijacksim_surface.py). Order: capture test, case (seal), launches,
    packet, score. Each step refuses to run before the one it depends on, and every one takes --dry-run."""
    from repairbench.adapters import hijacksim_surface as hs
    from repairbench.seal import is_sealed, seal
    dry = args.dry_run
    if args.hcmd == "surface-shadow":
        # Read-only on eval-offroad-gt's development launches; the held-out launches are refused in the adapter.
        from repairbench.adapters.hijacksim_evaluator import current_evaluator
        print(hs.shadow_summary(hs.development_shadow(current_evaluator())))
        return 0
    if args.hcmd == "surface-case":
        proto = hs.protocol_draft(case.name)
        print(hs.protocol_summary(proto))
        if dry:
            return 0
        test = case / "checks" / "capture_test" / "capture_test.json"
        if not test.exists() or not read_json(test).get("passed"):
            raise SystemExit("the capture test hasn't passed; the protocol isn't sealed before it does")
        if is_sealed(case, "protocol_v1"):
            raise SystemExit("protocol_v1 is already sealed; a change needs a new protocol version")
        seal(case, "protocol_v1", "protocol", proto)
        print(f"sealed protocol_v1 in {case}")
        return 0
    if args.hcmd == "surface-manual-calibration":
        res = hs.manual_calibration(case, log, dry_run=dry, pass_no=args.pass_no, attempt=args.attempt)
        print(hs.manual_summary(res, dry))
        return 0
    if args.hcmd.startswith("surface-trial-"):
        # Road-edge trial v3 (repairbench/adapters/roadedge_trial.py). Order: dry-run, seal, launches, packet, lock,
        # score. Each later step refuses to run before the one it depends on.
        from repairbench.adapters import roadedge_trial as rt
        step = args.hcmd[len("surface-trial-"):]
        if step == "dry-run" or dry:
            res = rt.dry_run(case)
            print(json.dumps({k: v for k, v in res.items() if k != "protocol"}, indent=1, default=str))
            print("protocol (would be sealed as", rt.TRIAL["protocol_name"] + "):")
            print(json.dumps(res["protocol"], indent=1, default=str))
            return 0
        if step == "seal":
            if is_sealed(case, rt.TRIAL["protocol_name"]):
                raise SystemExit("the trial protocol is already sealed")
            seal(case, rt.TRIAL["protocol_name"], "protocol", rt.protocol(case))
            print(f"sealed {rt.TRIAL['protocol_name']} in {case}")
            return 0
        if step == "launches":
            print(json.dumps(rt.run_launches(case, log), indent=1))
            return 0
        if step == "packet":
            print(json.dumps(rt.build_packet(case), indent=1))
            return 0
        if step == "lock":
            if not args.labels:
                raise SystemExit("--labels is required")
            note = Path(args.note) if args.note else None
            print(json.dumps(rt.lock_labels(case, Path(args.labels), note), indent=1, default=str))
            return 0
        if step == "score":
            res = rt.score(case)
            print(json.dumps({"totals": res["totals"], "end_time_sensitivity": res["end_time_sensitivity"]}, indent=1))
            return 0
        raise SystemExit(f"unknown trial step {step}")
    if args.hcmd.startswith("surface-framecheck-"):
        # Supplementary frame check after the trial (repairbench/adapters/roadedge_framecheck.py). Order: packet,
        # lock, score. It reads the sealed labels and trial/result.json and never changes them.
        from repairbench.adapters import roadedge_framecheck as fcm
        step = args.hcmd[len("surface-framecheck-"):]
        if step == "packet":
            print(json.dumps(fcm.build_packet(case, dry_run=dry), indent=1))
            return 0
        if step == "lock":
            if not args.answers:
                raise SystemExit("--answers is required")
            print(json.dumps(fcm.lock_answers(case, Path(args.answers)), indent=1, default=str))
            return 0
        if step == "score":
            res = fcm.score(case)
            print(json.dumps({k: res[k] for k in ("calibration", "height_roll_self_recovering",
                                                  "height_roll_alerts_on_those_crossings")}, indent=1))
            return 0
        raise SystemExit(f"unknown frame-check step {step}")
    if args.hcmd == "surface-whiteline-combine":
        if dry:
            print(f"dry run: would combine {hs.WL_COMBINE} by the fixed rule into one blinded packet")
            return 0
        print(json.dumps(hs.wl_combine(case), indent=1))
        return 0
    if args.hcmd == "surface-whiteline-score":
        # Pass 3 only: labels in, then fit on fit zones, choose, freeze, and the one-time check. Runs once.
        if dry:
            print("dry run: would read the labels, set W1-W3 on the fit zones, choose by leave-one-zone-out, freeze "
                  "the detector, then run the one-time check on the check zones and controls")
            return 0
        if not args.labels:
            raise SystemExit("--labels is required")
        res = hs.wl_score_case(case, Path(args.labels), attempt=args.attempt, combined=args.combined)
        chk = res["check"]
        print(f"chosen: {res['selection']['chosen']} | right passes: {chk['right']['passes']} "
              f"({chk['right']['check_correct']}/4) | left passes: {chk['left']['passes']} ({chk['left']['check_correct']}/4)"
              f" | supports a white-line detector: {chk['supports_white_line_detector']}")
        return 0
    if args.hcmd == "surface-capture-retry":
        res = hs.capture_retry(case, log, dry_run=dry)
        print(hs.retry_summary(res, dry))
        return 0
    if args.hcmd == "surface-capture-test":
        res = hs.capture_test(case, log, dry_run=dry, visual_ok=args.visual_ok)
        print(hs.capture_summary(res, dry))
        return 0
    if args.hcmd == "surface-launches":
        res = hs.run_launches(case, log, dry_run=dry)
        print(json.dumps(hs.launch_plan(case) if dry else res, indent=1))
        return 0
    if args.hcmd == "surface-packet":
        key = hs.build_packet(case, log, dry_run=dry)
        if key is not None:
            seal(case, "sheet_key_v1", "key", key)
            print(f"labeling packet: {case / 'labeling'}; key sealed as sheet_key_v1")
        return 0
    if args.hcmd == "surface-score":
        if dry:
            print("dry run: would seal the labels, unblind with sheet_key_v1 and apply the sealed decision rule")
            return 0
        res = hs.score_case(case, Path(args.labels), log)
        print(f"decision: {res['decision']} | {res['why']}")
        return 0
    raise SystemExit(f"unknown command {args.hcmd}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m repairbench", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--version", action="version", version=f"repairbench {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check this machine (writes nothing)")
    iv = sub.add_parser("inventory", help="list cases (writes nothing)")
    iv.add_argument("--out", help="output root (default: REPAIRBENCH_OUT or ./runs/repairbench)")
    dm = sub.add_parser("demo", help="run the bundled FIXTURE end to end in a fresh folder")
    dm.add_argument("--out", help="fresh folder for the demo case")
    ch = sub.add_parser("challenge", help="export the blind-challenge packet")
    ch.add_argument("--case", required=True)
    ch.add_argument("--to", help="where to write it (default: <case>/challenge_packet.json)")
    ch.add_argument("--dry-run", action="store_true")
    de = sub.add_parser("decide", help="seal the protocol and the decisions that are due")
    de.add_argument("--case", required=True)
    de.add_argument("--submit", help="a blind-challenge decision JSON to seal")
    de.add_argument("--dry-run", action="store_true")
    ev = sub.add_parser("evaluate", help="score -> score.json")
    ev.add_argument("--case", required=True)
    ev.add_argument("--dry-run", action="store_true")
    rp = sub.add_parser("report", help="write RESULT_SHEET.md")
    rp.add_argument("--case", required=True)
    rp.add_argument("--dry-run", action="store_true")
    hj = sub.add_parser("hijacksim", help="HijackSim adapter commands")
    hsub = hj.add_subparsers(dest="hcmd", required=True)
    ing = hsub.add_parser("ingest", help="development drive -> incident packet (refuses test tracks and runs/test)")
    ing.add_argument("--run", required=True, help="runs/drive/<run folder>")
    ing.add_argument("--case", required=True, help="new case folder name")
    ing.add_argument("--out", help="output root")
    ing.add_argument("--dry-run", action="store_true")
    for name, helptext in (("checkpoint-check", "replay the incident frames through the checkpoint (read-only sources)"),
                           ("protocol", "build the protocol draft to seal"),
                           ("recurrence", "run the sealed recurrence check (simulator)"),
                           ("reset-check", "run the separate, sealed reset check (simulator)"),
                           ("evaluator-case", "open an evaluator case: sample, blinded packet, sealed protocol and key"),
                           ("evaluator-score", "seal the blinded labels, then score both evaluators and decide"),
                           ("evaluator-report", "re-render the result page from the saved score (no rescoring; "
                                                "writes a new version, never over the old page)")):
        x = hsub.add_parser(name, help=helptext)
        x.add_argument("--case", required=True)
        x.add_argument("--dry-run", action="store_true")
        if name == "evaluator-score":
            x.add_argument("--labels", required=True, help="the reviewer's labels.csv")
    for name, helptext in (
            ("surface-shadow", "the height-and-roll detector in shadow mode on eval-offroad-gt's development launches "
                               "(read-only)"),
            ("surface-capture-test", "the one capture test before any trial launch: D's input with recording off/on, "
                                     "a recorded drive, two example clips (simulator)"),
            ("surface-capture-retry", "capture retry 1: gfxcapture, HUD masked, liveness before any drive, an "
                                      "operator-controlled calibration drive (simulator; never scored; runs once)"),
            ("surface-manual-calibration", "one manual calibration pass: Mark drives with his recorder, gfxcapture "
                                           "films it; operator-controlled, unscored, runs once (simulator)"),
            ("surface-whiteline-score", "pass 3 only: labels in; set W1-W3 on fit zones, choose, freeze, then the "
                                        "one-time check (runs once)"),
            ("surface-whiteline-combine", "attempt 9 + the top-up: one blinded packet by the fixed combining rule "
                                          "(runs once)"),
            ("surface-trial-dry-run", "trial v3: protocol, capture gate, segment plan, workload and the matching demo "
                                      "(writes nothing)"),
            ("surface-trial-seal", "trial v3: seal the protocol (on Mark's word only)"),
            ("surface-trial-launches", "trial v3: the 12 launches, chase view recorded (simulator; needs the seal)"),
            ("surface-trial-packet", "trial v3: shuffled anonymized segments of every launch; key withheld"),
            ("surface-trial-lock", "trial v3: read and seal Mark's labels (before any alert is computed)"),
            ("surface-trial-score", "trial v3: alerts, matching and the report by launch and side (runs once)"),
            ("surface-framecheck-packet", "frame check: blinded half-second items for height-and-roll's 9 flagged "
                                          "first alerts plus controls (built once; --dry-run lists them)"),
            ("surface-framecheck-lock", "frame check: read and seal Mark's answers"),
            ("surface-framecheck-score", "frame check: supplementary outcomes beside the sealed result (runs once)"),
            ("surface-case", "print the road-edge protocol; without --dry-run, seal it (only after the capture test)"),
            ("surface-launches", "the fresh launches with the chase view recorded (simulator; needs the sealed protocol)"),
            ("surface-packet", "blinded chase-view sheets; seals the sheet key"),
            ("surface-score", "seal the labels, then score both detectors and decide")):
        x = hsub.add_parser(name, help=helptext)
        x.add_argument("--case", default="eval-roadedge-fresh", help="case folder (default: eval-roadedge-fresh)")
        x.add_argument("--dry-run", action="store_true")
        if name == "surface-capture-test":
            x.add_argument("--visual-ok", action="store_true", help="record that Mark checked the sheets and examples")
        if name == "surface-manual-calibration":
            x.add_argument("--pass", dest="pass_no", type=int, default=1,
                           help="pass number; each pass gets its own folder and runs once (default 1)")
        if name in ("surface-manual-calibration", "surface-whiteline-score"):
            x.add_argument("--attempt", type=int, default=1,
                           help="attempt number; a failed attempt keeps its folder and the next gets a new one "
                                "(default 1)")
        if name in ("surface-score", "surface-whiteline-score", "surface-trial-lock"):
            x.add_argument("--labels", help="the reviewer's labels.csv")
        if name == "surface-trial-lock":
            x.add_argument("--note", help="a labeling note sealed word for word with the labels (how times were taken)")
        if name == "surface-framecheck-lock":
            x.add_argument("--answers", help="Mark's frame-check answers.csv")
        if name == "surface-whiteline-score":
            x.add_argument("--combined", action="store_true", help="score the combined attempt-9 + top-up packet")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "doctor":
        return doctor()
    if args.cmd == "inventory":
        return inventory(Path(args.out).resolve() if args.out else default_out_root())
    if args.cmd == "demo":
        demo(Path(args.out) if args.out else None)
        return 0
    if args.cmd == "hijacksim":
        return hijacksim(args)
    case = _case(args.case)
    if args.cmd == "challenge":
        challenge(case, Path(args.to) if args.to else None, args.dry_run)
    elif args.cmd == "decide":
        decide(case, Path(args.submit) if args.submit else None, args.dry_run)
    elif args.cmd == "evaluate":
        evaluate(case, args.dry_run)
    elif args.cmd == "report":
        report(case, args.dry_run)
    return 0
