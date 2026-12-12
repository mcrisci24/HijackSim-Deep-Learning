"""Supplementary frame check for the road-edge trial (trial/FRAME_CHECK_PLAN_v1.md; design: Mark, 2026-11-28).

Height-and-roll matched 9 self-recovering crossings only through the recorded return times. The sealed matching
counts an alert that comes no more than 0.5 s after its crossing ends, so each of those matches stands if a tyre was
still past the stripe's outer edge at some point in the half-second before the first alert. Mark answers that blind:
each item is the half-second before its moment, slowed down and held on the final frame, with no clip ID, clock or
alert mark, and the 9 targets are mixed with controls made the same way.

Supplementary and post-lock: this reads the sealed labels and trial/result.json and never changes them.
"""
from __future__ import annotations

import csv
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from repairbench.adapters.hijacksim_sim import sha256_path
from repairbench.io import read_json, utc_now, write_json_atomic, write_text_atomic

FC: dict[str, Any] = {
    "answers_name": "frame_check_answers_v1", "seed": 20261128, "half_s": 0.5, "slow": 4, "lead_hold_s": 1.0,
    "final_hold_s": 4.0, "out_fps": 20, "start_controls_min_yes": 7, "alert_step_s": 0.5,
}
ANSWERS = ("yes", "no", "unclear")
ANSWER_COLUMNS = ["item", "final_frame_past", "half_second_past", "notes"]
PAST = ("Past = any part of any tyre beyond the shoulder-side (outer) edge of a white edge stripe. Touching or riding "
        "on the paint is not past.")
RULES = (
    "Targets: each of height-and-roll's 9 first alerts on self-recovering crossings stands (meets the sealed rule) if "
    "either answer is yes, fails if both are no, and is unresolved otherwise; final yes with half-second no (a new "
    "crossing inside the half-second) is listed and counted unresolved. Later alerts on those crossings (every 0.5 s): "
    "all false if the first fails; if the final frame is yes the second also matches and the rest are unresolved; if "
    "the final frame is no but the half-second is yes, the later alerts are false. Gates: if fewer than 7 of the 9 "
    "start controls get final-frame yes, every target no counts as unclear; if any known-inside matched control gets "
    "a yes, every target yes counts as unclear. Reported beside the sealed result as supplementary; it never changes "
    "it.")


def _paths(case_dir: Path) -> tuple[Path, Path, Path, Path]:
    case_dir = Path(case_dir)
    fc = case_dir / "trial" / "frame_check"
    return case_dir, fc, fc / "packet", case_dir / "withheld" / "frame_check_key.json"


# ---------- which items: 9 targets, 9 start controls, 14 matched controls ----------

def flagged_first_alerts(result: dict) -> list[dict]:
    """Height-and-roll's flagged crossings in trial/result.json, each with its flagged alert times, first one first."""
    out = []
    for lid, row in sorted(result["by_launch"].items()):
        f = row["end_time_flags"]["height_roll"]
        for c in f["flagged_crossings"]:
            ts = sorted(a["t"] for a in f["flagged_alerts"]
                        if a["side"] == c["side"] and any(x["segment"] == c["segment"] for x in a["crossings"]))
            out.append({"launch": lid, "segment": c["segment"], "side": c["side"], "alerts": ts,
                        "timing_error_s": c["recorded_ends"]["timing_error_s"]})
    return out


def plan_items(events: list[dict], flagged: list[dict]) -> list[dict]:
    """The items before shuffling. `events` are the joined crossings from the sealed labels (join_events)."""
    ev = {(e["segment"], e["side"]): e for e in events}
    items, offsets = [], []
    for f in flagged:
        e = ev[(f["segment"], f["side"])]
        t1 = f["alerts"][0]
        # the first flagged alert has to be the one the sealed score matched, so it must reproduce that timing error
        if abs((t1 - sum(e["start_range"]) / 2) - f["timing_error_s"]) > 0.002:
            raise ValueError(f"{f['segment']}: the first flagged alert doesn't reproduce the recorded timing error")
        offsets.append(t1 - e["start_range"][1])
        items.append({"kind": "target", "segment": f["segment"], "launch": e["launch"], "side": f["side"], "t": t1,
                      "alerts": f["alerts"]})
        items.append({"kind": "start control", "segment": f["segment"], "launch": e["launch"], "side": f["side"],
                      "t": e["start_range"][1]})
    flagged_keys = {(f["segment"], f["side"]) for f in flagged}
    others = [e for e in events if e.get("end_source") == "timed" and (e["segment"], e["side"]) not in flagged_keys]
    rng, pool = random.Random(FC["seed"]), []
    for e in sorted(others, key=lambda x: (x["launch"], x["start"])):
        if not pool:                                   # use every target offset once before reusing any
            pool = offsets[:]
            rng.shuffle(pool)
        d = pool.pop()
        items.append({"kind": "matched control", "segment": e["segment"], "launch": e["launch"], "side": e["side"],
                      "t": e["start_range"][1] + d, "offset_s": round(d, 3), "recorded_end": e["end"]})
    return items


def expected_answers(item: dict, times: np.ndarray, events: list[dict], own: dict) -> list[str | None] | None:
    """Known answers from Mark's own labels, where they exist. `times` are the item's frame times on the sealed clock.
    Start control: the final frame is his labeled first frame past (yes); the half-second before it is no unless
    another labeled crossing overlaps it. Matched control: no/no only when the whole half-second comes after his
    recorded return (all four tyres fully back) and no other crossing overlaps it; otherwise it's descriptive."""
    lo, hi = float(times[0]), float(times[-1])
    others = [e for e in events if e["launch"] == item["launch"] and e is not own
              and e["start_range"][0] <= hi + 1e-6 and e["end"] >= lo - 1e-6]
    if item["kind"] == "start control":
        exact = -0.001 <= hi - item["t"] < 0.011       # the very frame whose clock read his start_s
        return ["yes" if exact else None, None if others else "no"]
    if item["kind"] == "matched control":
        return ["no", "no"] if lo >= own["end"] - 1e-6 and not others else None
    return None


# ---------- frames on the sealed clock ----------

def segment_delta(stamps: np.ndarray, clip0: float) -> float:
    """The packet clip's clock started at the first video frame at or after the clip start (trim keeps stamps >= start),
    while the sealed scoring put label times at clip start + clock seconds. Video stamp = sealed time + delta."""
    i = int(np.searchsorted(stamps, clip0 - 1e-6))
    return float(stamps[i] - clip0)


def frames_for(stamps: np.ndarray, t: float, delta: float) -> tuple[int, int]:
    """(first, final) frame indexes for an item ending at sealed time t. The final frame is the one nearest t; the
    half-second starts at the last frame at or before t - 0.5, so all of it is shown (exact to one frame)."""
    target = t + delta
    i_fin = int(np.argmin(np.abs(stamps - target)))
    i0 = int(np.searchsorted(stamps, target - FC["half_s"] + 1e-6, side="right")) - 1
    if i0 < 0 or i0 >= i_fin:
        raise ValueError(f"no half-second of video before {t:.3f}")
    return i0, i_fin


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg isn't on PATH")
    return exe


def _extract(video: Path, a: float, b: float, out_dir: Path) -> list[Path]:
    """The frames stamped in [a, b] as PNGs, picked by timestamp (-copyts keeps the wall-clock stamps)."""
    cmd = [_ffmpeg(), "-hide_banner", "-loglevel", "error", "-copyts", "-i", str(video),
           "-vf", f"select='between(t,{a:.4f},{b:.4f})'", "-fps_mode", "passthrough", str(out_dir / "f_%04d.png")]
    subprocess.run(cmd, capture_output=True, check=True)
    return sorted(out_dir.glob("f_*.png"))


def _label(img: np.ndarray, text: str) -> tuple[int, int, int, int]:
    """Draw the label at the top centre (away from the tyres) and return its box (x0, y0, x1, y1)."""
    import cv2
    font, scale, th = cv2.FONT_HERSHEY_DUPLEX, 1.8, 3
    (w, h), base = cv2.getTextSize(text, font, scale, th)
    x, y = (img.shape[1] - w) // 2, 24 + h
    cv2.putText(img, text, (x, y), font, scale, (0, 0, 0), th + 5, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, (0, 255, 255), th, cv2.LINE_AA)
    return x - 6, y - h - 6, x + w + 6, y + base + 6


def render_item(pngs: list[Path], stamps: np.ndarray, out_mp4: Path, work: Path) -> dict:
    """1 s still on the first frame, the half-second at quarter speed, then 4 s on the final frame (marked). Returns
    the intended length and the label box. Per-frame durations keep the real spacing between frames, slowed 4x."""
    import cv2
    final = cv2.imread(str(pngs[-1]))
    box = _label(final, "FINAL FRAME")
    cv2.imwrite(str(work / "final.png"), final)
    gaps = np.diff(stamps)
    lines, total = ["ffconcat version 1.0"], 0.0
    for k, p in enumerate(pngs[:-1]):
        d = float(gaps[k]) * FC["slow"] + (FC["lead_hold_s"] if k == 0 else 0.0)
        lines += [f"file '{p.name}'", f"duration {d:.4f}"]
        total += d
    # The concat demuxer either drops or doubles a last-image duration (tested with ffmpeg 8.1), so the final frame
    # goes in as one output frame and tpad clones it for exactly the hold.
    lines += ["file 'final.png'", f"duration {1 / FC['out_fps']:.4f}"]
    total += 1 / FC["out_fps"] + FC["final_hold_s"]
    (work / "list.ffconcat").write_text("\n".join(lines) + "\n", encoding="utf-8")
    vf = f"fps={FC['out_fps']},tpad=stop_mode=clone:stop_duration={FC['final_hold_s']},format=yuv420p"
    cmd = [_ffmpeg(), "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
           "-i", str(work / "list.ffconcat"), "-vf", vf, "-c:v", "libx264",
           "-crf", "18", "-map_metadata", "-1", "-movflags", "+faststart", "-an", "-y", str(out_mp4)]
    subprocess.run(cmd, capture_output=True, check=True)
    return {"seconds": total, "label_box": box}


def verify_item(mp4: Path, pngs: list[Path], final_png: Path, label_box: tuple[int, int, int, int]) -> dict:
    """Decodes end to end; every source frame of the half-second appears, in order, before the hold; and the
    FINAL FRAME label is on exactly the held frames (about 4 s). In slow motion neighbouring frames look alike, so
    the hold is counted from the label, not from the whole picture."""
    import cv2
    err = subprocess.run([_ffmpeg(), "-v", "error", "-i", str(mp4), "-f", "null", "-"], capture_output=True,
                         text=True).stderr.strip()
    x0, y0, x1, y1 = label_box
    small = (480, 252)                                   # compare quarter-size copies: ~150 full frames won't fit
    cap, smalls, labels, last, size = cv2.VideoCapture(str(mp4)), [], [], None, None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        size = [int(fr.shape[1]), int(fr.shape[0])]
        smalls.append(cv2.resize(fr, small, interpolation=cv2.INTER_AREA).astype(np.int16))
        labels.append(fr[y0:y1, x0:x1].astype(np.int16))
        last = fr
    cap.release()
    if last is None:
        return {"ok": False, "why": "no frames decoded", "decode_errors": err}
    fin = cv2.imread(str(final_png))
    fin_lab = fin[y0:y1, x0:x1].astype(np.int16)
    has_label = [float(np.mean(np.abs(lb - fin_lab))) < 12 for lb in labels]
    held = 0
    for v in reversed(has_label):
        if not v:
            break
        held += 1
    body = smalls[:len(smalls) - held]
    order, mads, j = [], [], 0
    for p in pngs[:-1]:                                  # each source frame: its best match after the previous one
        src = cv2.resize(cv2.imread(str(p)), small, interpolation=cv2.INTER_AREA).astype(np.int16)
        d = [float(np.mean(np.abs(f - src))) for f in body[j:]]
        if not d:
            break
        k = int(np.argmin(d))
        order.append(j + k)
        mads.append(round(d[k], 2))
        j += k + 1
    final_mad = float(np.mean(np.abs(last.astype(np.int16) - fin.astype(np.int16))))
    want = round(FC["final_hold_s"] * FC["out_fps"])
    res = {"frames": len(smalls), "held_final_frames": held, "wanted_held": want,
           "source_frames_found": len(order), "source_frames": len(pngs), "worst_source_mad": max(mads) if mads else None,
           "label_before_hold": any(has_label[:len(smalls) - held]), "final_mad": round(final_mad, 2),
           "decode_errors": err, "size": size}
    # hold of 4.0-4.4 s: the fps filter adds a few frames of the final picture before tpad's clones
    res["ok"] = (not err and want <= held <= want + 8 and len(order) == len(pngs) - 1 and bool(mads)
                 and max(mads) < 4 and not res["label_before_hold"] and final_mad < 4
                 and size == [int(fin.shape[1]), int(fin.shape[0])])
    return res


# ---------- build, answer sheet, lock, score ----------

def answering_text(n: int) -> str:
    return f"""# Frame check: how to answer

There are {n} short videos, `F01.mp4` to `F{n:02d}.mp4`, in random order. Each one:
1. holds still on its first frame for 1 s;
2. plays half a second of driving at quarter speed (about 2 s);
3. holds on its final frame for 4 s, marked **FINAL FRAME**.

The videos come from many crossings and many moments, and nothing in them tells you which ones matter. You can replay
them or step through them frame by frame.

**The rule.** {PAST}

**In `answers.csv`, for each item:**
- `final_frame_past`: on the held final frame, is any tyre past? `yes`, `no` or `unclear`.
- `half_second_past`: on any frame **before** the final frame (the half-second that plays first), was any tyre past?
  `yes`, `no` or `unclear`.
- `notes`: optional.

Judge from the video alone and keep your first judgment. Don't open `withheld/`. When you're done, say "lock".
"""


def build_packet(case_dir: Path, dry_run: bool = False) -> dict:
    """The shuffled, anonymized items into trial/frame_check/packet/, built once; the key goes to withheld/."""
    from repairbench.adapters.hijacksim_surface import frame_wall_times
    from repairbench.adapters.roadedge_trial import join_events
    from repairbench.seal import is_sealed, load_sealed
    case_dir, fc, packet, key_path = _paths(case_dir)
    if not is_sealed(case_dir, "trial_labels_v3") or not (case_dir / "trial" / "result.json").exists():
        raise RuntimeError("the frame check runs only after the labels are sealed and the trial is scored")
    kd = read_json(case_dir / "withheld" / "trial_segment_key.json")
    seg = {k["segment_id"]: k for k in kd["key"]}
    events = join_events(kd["key"], load_sealed(case_dir, "trial_labels_v3")[0]["labels"])["events"]
    items = plan_items(events, flagged_first_alerts(read_json(case_dir / "trial" / "result.json")))
    kinds = {k: sum(i["kind"] == k for i in items) for k in ("target", "start control", "matched control")}
    if dry_run:
        return {"dry_run": True, "items": len(items), "kinds": kinds, "would_write": [str(packet), str(key_path)]}
    if packet.exists() or key_path.exists():
        raise RuntimeError(f"{packet} or its key exists; the frame-check packet is built once")
    random.Random(FC["seed"]).shuffle(items)
    partial = fc / "packet.partial"                       # never becomes the packet unless every item checks out
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    ev = {(e["segment"], e["side"]): e for e in events}
    stamps: dict[str, np.ndarray] = {}
    key = []
    for n, it in enumerate(items, 1):
        iid = f"F{n:02d}"
        video = case_dir / "trial" / "video" / f"{it['launch']}.mkv"
        if it["launch"] not in stamps:
            stamps[it["launch"]] = frame_wall_times(video)
        st, k = stamps[it["launch"]], seg[it["segment"]]
        delta = segment_delta(st, k["clip"][0])
        i0, i1 = frames_for(st, it["t"], delta)
        times = st[i0:i1 + 1] - delta
        if times[0] < k["clip"][0] - 1e-6 or times[-1] > k["clip"][1] + 1e-6:
            raise RuntimeError(f"{iid}: frames leave the owner clip of {it['segment']}")
        expected = expected_answers(it, times, events, ev[(it["segment"], it["side"])])
        with tempfile.TemporaryDirectory(dir=fc) as td:
            work = Path(td)
            pngs = _extract(video, float(st[i0]) - 1e-4, float(st[i1]) + 1e-4, work)
            if len(pngs) != i1 - i0 + 1:
                raise RuntimeError(f"{iid}: extracted {len(pngs)} frames, expected {i1 - i0 + 1}")
            made = render_item(pngs, st[i0:i1 + 1], partial / f"{iid}.mp4", work)
            check = verify_item(partial / f"{iid}.mp4", pngs, work / "final.png", made["label_box"])
            check["intended_s"] = round(made["seconds"], 2)
        if not check["ok"]:
            raise RuntimeError(f"{iid}: item failed its check {check}")
        key.append({k2: v for k2, v in it.items()} | {
            "item": iid, "expected": expected, "frames": int(i1 - i0 + 1), "delta_s": round(delta, 4),
            "first_frame_t": round(float(times[0]), 4), "final_frame_t": round(float(times[-1]), 4),
            "final_offset_s": round(float(times[-1]) - it["t"], 4),
            "half_second_shown_s": round(float(times[-1] - times[0]), 4), "check": check})
    with open(partial / "answers.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(ANSWER_COLUMNS)
        for k in key:
            w.writerow([k["item"], "", "", ""])
    write_text_atomic(partial / "ANSWERING.md", answering_text(len(key)))
    write_json_atomic(key_path, {"items": key, "rules": RULES, "past": PAST, "settings": FC, "built_utc": utc_now()})
    partial.rename(packet)
    return {"items": len(key), "kinds": kinds, "packet": str(packet),
            "expected_known": {"start final yes": sum(k["expected"] is not None and k["expected"][0] == "yes"
                                                      for k in key if k["kind"] == "start control"),
                               "start half no": sum(k["expected"] is not None and k["expected"][1] == "no"
                                                    for k in key if k["kind"] == "start control"),
                               "matched known inside": sum(k["expected"] == ["no", "no"] for k in key)}}


def read_answers(path: Path, ids: list[str]) -> list[dict]:
    """Every item exactly once, and each answer yes, no or unclear."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    rows = list(csv.DictReader(text.splitlines()))
    got = [(r.get("item") or "").strip() for r in rows]
    dup = sorted({x for x in got if got.count(x) > 1})
    if set(got) != set(ids) or dup:
        raise ValueError(f"answers must cover every item once; missing {sorted(set(ids) - set(got))}, unknown "
                         f"{sorted(set(got) - set(ids))}, repeated {dup}")
    out = []
    for r in rows:
        a = {"item": r["item"].strip(), "notes": (r.get("notes") or "").strip()}
        for c in ("final_frame_past", "half_second_past"):
            v = (r.get(c) or "").strip().lower()
            if v not in ANSWERS:
                raise ValueError(f"{a['item']}: {c} must be yes, no or unclear (got {v!r})")
            a[c] = v
        out.append(a)
    return out


def lock_answers(case_dir: Path, answers_csv: Path) -> dict:
    """Seal Mark's answers with the key's sha256 and the rules. Only after this is anything compared."""
    from repairbench.seal import seal
    case_dir, fc, packet, key_path = _paths(case_dir)
    key = read_json(key_path)
    rows = read_answers(answers_csv, [k["item"] for k in key["items"]])
    plan = case_dir / "trial" / "FRAME_CHECK_PLAN_v1.md"
    body = {"answers": rows, "source_sha256": sha256_path(Path(answers_csv)), "key_sha256": sha256_path(key_path),
            "plan_sha256": sha256_path(plan) if plan.exists() else None, "rules": RULES, "past": PAST}
    return {"items": len(rows), "sealed": seal(case_dir, FC["answers_name"], "labels", body)}


def _trusted(ans: str, trust_yes: bool, trust_no: bool) -> str:
    """A gate that fails turns that kind of answer into 'unclear' (see RULES)."""
    if (ans == "yes" and not trust_yes) or (ans == "no" and not trust_no):
        return "unclear"
    return ans


def target_outcome(final: str, half: str) -> str:
    if final == "yes" and half == "no":
        return "unresolved (new crossing inside the half-second)"
    if "yes" in (final, half):
        return "stands"
    if final == half == "no":
        return "fails"
    return "unresolved"


def alert_outcomes(final: str, half: str, alerts: list[float]) -> list[str]:
    """Each of the crossing's alerts: matched, false or unresolved (RULES). Alert k meets the sealed rule if the
    crossing was still on 0.5 s before it; with alerts 0.5 s apart, that's the previous alert's time."""
    n = len(alerts)
    o = target_outcome(final, half)
    if o == "fails":
        return ["false"] * n
    if o != "stands":
        return ["unresolved"] * n
    steady = all(abs((b - a) - FC["alert_step_s"]) < 0.02 for a, b in zip(alerts, alerts[1:]))
    if not steady:
        return ["matched"] + ["unresolved"] * (n - 1)
    if final == "yes":                                  # still past at the first alert: the second is within 0.5 s
        return ["matched"] * min(2, n) + ["unresolved"] * max(0, n - 2)
    if final == "no":                                   # ended within the half-second: the rest come too late
        return ["matched"] + ["false"] * (n - 1)
    return ["matched"] + ["unresolved"] * (n - 1)


def score(case_dir: Path) -> dict:
    """Once, after the answers are sealed. Writes trial/frame_check/result.json."""
    from repairbench.seal import is_sealed, load_sealed
    case_dir, fc, packet, key_path = _paths(case_dir)
    out = fc / "result.json"
    if out.exists():
        raise RuntimeError("the frame check is already scored; this step runs once")
    if not is_sealed(case_dir, FC["answers_name"]):
        raise RuntimeError("lock the answers first (surface-framecheck-lock)")
    rec = load_sealed(case_dir, FC["answers_name"])[0]
    if sha256_path(key_path) != rec["key_sha256"]:
        raise RuntimeError("the frame-check key changed after the answers were locked")
    key = {k["item"]: k for k in read_json(key_path)["items"]}
    ans = {a["item"]: a for a in rec["answers"]}

    def pair(i: str) -> list[str]:
        return [ans[i]["final_frame_past"], ans[i]["half_second_past"]]

    starts = [i for i in sorted(key) if key[i]["kind"] == "start control"]
    start_known = [i for i in starts if key[i]["expected"][0] == "yes"]
    start_yes = sum(pair(i)[0] == "yes" for i in start_known)
    known_in = [i for i in sorted(key) if key[i]["kind"] == "matched control" and key[i]["expected"] == ["no", "no"]]
    over = [i for i in known_in if "yes" in pair(i)]
    trust_no, trust_yes = start_yes >= FC["start_controls_min_yes"], not over
    targets = []
    for i in sorted(key):
        k = key[i]
        if k["kind"] != "target":
            continue
        f, h = (_trusted(a, trust_yes, trust_no) for a in pair(i))
        targets.append({"item": i, "segment": k["segment"], "launch": k["launch"], "answers": pair(i), "used": [f, h],
                        "outcome": target_outcome(f, h), "alerts": alert_outcomes(f, h, k["alerts"]),
                        "notes": ans[i]["notes"]})
    n_stand = sum(t["outcome"] == "stands" for t in targets)
    n_fail = sum(t["outcome"] == "fails" for t in targets)
    n_unres = len(targets) - n_stand - n_fail
    al = [a for t in targets for a in t["alerts"]]
    descriptive = [pair(i) for i in sorted(key) if key[i]["kind"] == "matched control" and key[i]["expected"] is None]
    report = {
        "supplementary": True, "rules": rec["rules"],
        "calibration": {
            "start_controls_final_yes": f"{start_yes} of {len(start_known)}",
            "start_controls_half_second_no": f"{sum(pair(i)[1] == 'no' for i in starts if key[i]['expected'][1] == 'no')}"
                                             f" of {sum(key[i]['expected'][1] == 'no' for i in starts)}",
            "known_inside_answered_no_no": f"{sum(pair(i) == ['no', 'no'] for i in known_in)} of {len(known_in)}",
            "known_inside_with_a_yes": over, "trust_no": trust_no, "trust_yes": trust_yes},
        "targets": targets,
        "height_roll_self_recovering": {"official_recorded_ends": 9, "earliest_ends": 0, "confirmed": n_stand,
                                        "refuted": n_fail, "unresolved": n_unres,
                                        "range": [n_stand, n_stand + n_unres], "of": 23},
        "height_roll_alerts_on_those_crossings": {"total": len(al), "matched": al.count("matched"),
                                                  "false": al.count("false"), "unresolved": al.count("unresolved"),
                                                  "false_range": [al.count("false"),
                                                                  al.count("false") + al.count("unresolved")],
                                                  "official_false": 0, "earliest_ends_false": len(al)},
        "descriptive_matched_controls": {"n": len(descriptive),
                                         "final_yes": sum(p[0] == "yes" for p in descriptive),
                                         "half_second_yes": sum(p[1] == "yes" for p in descriptive),
                                         "any_unclear": sum("unclear" in p for p in descriptive)},
        "scored_utc": utc_now()}
    write_json_atomic(out, report)
    return report
