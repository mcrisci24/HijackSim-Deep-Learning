"""Spoken cues for white-line pass 3 (added 2026-11-27 after attempts 1-4).

Landing a sweep inside a narrow zone from landmarks alone didn't work, so this reads where the car is from the
recorder's own telemetry.jsonl (flushed every 20 rows, about once a second) and says out loud, through Windows'
built-in speech, "stop" just before each zone, then "sweep" once the car is moving inside it, then "back to your
lane". It only reads the file; it never touches the simulator, D, the recorder or the zones and rules.

Run by manual_calibration for pass 3. `python -m repairbench.adapters.wl_voice --say-test` checks the audio.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from repairbench.adapters.hijacksim_surface import WL_TOPUP, WL_TOTAL_NODES, WL_ZONES

LEAD_NODES = 2            # say "stop" 2 nodes before a zone starts
STILL_FOR_GO_S = 3.0      # say "go" only after the car has stood still this long, so the chase camera settles
STILL = 0.01              # speed below this counts as standing still (the alignment rule's own threshold)
POLL_S = 0.3


SWEEP_AFTER_S = 5.0      # "sweep" this long after "stop", no matter what (attempt 7: waiting for "still" never came)
OUT_HOLD_S = 1.5         # "back to your lane" once the car has been out past the line this long
# Attempt 9: a left sweep crosses the whole oncoming lane (peaks near cte -5.6 to -5.8, 6-9 s beyond -3), so the
# left side needs a later "out" point and more time than the right.
OUT_AT = {("right", "sweep"): 1.0, ("right", "control"): 1.0, ("left", "sweep"): -5.0, ("left", "control"): -4.5}
BACK_LATEST = {"right": 8.0, "left": 14.0}
IN_LANE = {"right": 0.8, "left": -1.5}   # the next "Stop" waits until the car is back in its own lane


class CuePlanner:
    """Simple fixed sequence per zone, in driving order (attempt 8 onward):
    "Stop." 2 nodes before the zone -> 5 s later "Sweep ..." -> "Back to your lane." after 1.5 s out past the line
    (or 6 s after "Sweep") -> only then the next zone. Position is unwrapped from node steps."""

    def __init__(self, plan: list[tuple[str, str, int]] | None = None) -> None:
        """plan: (zone id, side, lap index) in driving order; default = all zones, right on lap 0, left on lap 1."""
        zones = {z["id"]: z for z in WL_ZONES}
        if plan is None:
            order = sorted(WL_ZONES, key=lambda z: z["nodes"][0])
            plan = [(z["id"], side, lap) for lap, side in ((0, "right"), (1, "left")) for z in order]
        self.targets = [{"zone": zid, "kind": zones[zid]["kind"], "side": side,
                         "a": lap * WL_TOTAL_NODES + zones[zid]["nodes"][0],
                         "b": lap * WL_TOTAL_NODES + zones[zid]["nodes"][1]} for zid, side, lap in plan]
        self.i, self.phase, self.t_mark, self.out_since = 0, "approach", 0.0, None
        self.finished = False
        self.pos: int | None = None
        self.prev_node: int | None = None

    def _advance_pos(self, node: int) -> int:
        if self.pos is None:
            self.pos = node
        else:
            d = node - self.prev_node
            if d < -WL_TOTAL_NODES // 2:
                d += WL_TOTAL_NODES
            elif d > WL_TOTAL_NODES // 2:
                d -= WL_TOTAL_NODES
            self.pos += d
        self.prev_node = node
        return self.pos

    @staticmethod
    def _sweep_text(tg: dict) -> str:
        if tg["kind"] == "control":
            return f"Touch the {tg['side']} line now. Don't cross."
        if tg["side"] == "right":
            return "Sweep right now."
        return "Sweep left now, all the way to the far white line."

    def update(self, node: int, lap_total: int, speed: float, t: float, cte: float = 0.0) -> list[str]:
        if self.finished:
            return []
        pos = self._advance_pos(node)
        tg = self.targets[self.i]
        if self.phase == "approach" and pos >= tg["a"] - LEAD_NODES:
            side = self.targets[self.i - 1]["side"] if self.i else tg["side"]
            if (cte < IN_LANE[side]) if side == "right" else (cte > IN_LANE[side]):
                self.phase, self.t_mark = "stopped", t
                return ["Stop."]
            return []                              # still out from the last sweep: wait for the lane
        if self.phase == "stopped" and t - self.t_mark >= SWEEP_AFTER_S:
            self.phase, self.t_mark, self.out_since = "sweeping", t, None
            return [self._sweep_text(tg)]
        if self.phase == "sweeping":
            side = tg["side"]
            lim = OUT_AT[(side, "control" if tg["kind"] == "control" else "sweep")]
            out = cte > lim if side == "right" else cte < lim
            self.out_since = (self.out_since or t) if out else self.out_since
            if (self.out_since is not None and t - self.out_since >= OUT_HOLD_S) or t - self.t_mark >= BACK_LATEST[side]:
                self.i, self.phase = self.i + 1, "approach"
                if self.i >= len(self.targets):
                    self.finished = True
                    return ["Back to your lane. That was the last one. Cross the finish line, stop, press Back."]
                if self.targets[self.i]["a"] - pos > 40:
                    return ["Back to your lane. Next one is a long way ahead. Just drive."]
                return ["Back to your lane."]
        return []


def last_row(path: Path) -> dict | None:
    """The newest complete row of telemetry.jsonl, read from the end of the file."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 65536))
            lines = fh.read().splitlines()
    except OSError:
        return None
    for ln in reversed(lines):
        try:
            return json.loads(ln)
        except (ValueError, UnicodeDecodeError):
            continue
    return None


class Speaker:
    """One long-lived PowerShell process using System.Speech; each line sent is spoken, cutting off the last."""

    # Mark picked Zira (2026-11-27); if it's ever missing, Windows falls back to its default voice.
    SCRIPT = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              "try { $s.SelectVoice('Microsoft Zira Desktop') } catch {}; "
              "$s.Rate = 0; $s.Volume = 100;while (($l = [Console]::In.ReadLine()) -ne $null) "
              "{ $s.SpeakAsyncCancelAll(); [void]$s.SpeakAsync($l) }; Start-Sleep -Seconds 3")

    def __init__(self) -> None:
        self.p = subprocess.Popen(["powershell", "-NoProfile", "-Command", self.SCRIPT], stdin=subprocess.PIPE,
                                  text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def say(self, text: str) -> None:
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def close(self) -> None:
        try:
            self.p.stdin.close()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def run(folder: Path, max_s: float = 1800.0, topup: bool = False) -> None:
    """Wait for the session's telemetry, then cue until the run ends. Every cue is logged with its time and node."""
    log = open(Path(folder) / "voice_cues.log", "a", encoding="utf-8")
    spk, plan, t0 = Speaker(), CuePlanner(WL_TOPUP if topup else None), time.time()
    spk.say("Voice cues ready. Press A to record.")
    path = None
    try:
        while time.time() - t0 < max_s:
            time.sleep(POLL_S)
            if path is None:
                found = sorted((Path(folder) / "bronze").glob("*/*/telemetry.jsonl"))
                path = found[-1] if found else None
                continue
            r = last_row(path)
            if not r:
                continue
            tel = r.get("telemetry", {})
            node, lap, speed = int(tel.get("activeNode", 0)), int(r.get("lap_total", 0)), float(tel.get("speed") or 0)
            for text in plan.update(node, lap, speed, float(r.get("t_frame_recv", time.time())), float(tel.get("cte") or 0.0)):
                spk.say(text)
                log.write(f"{time.time():.2f}\tnode {node}\tlap {lap}\t{text}\n")
                log.flush()
    finally:
        spk.close()
        log.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--say-test", action="store_true", help="speak one test sentence and exit (writes nothing)")
    ap.add_argument("--topup", action="store_true", help="cue only the top-up maneuvers (WL_TOPUP)")
    a = ap.parse_args(argv)
    if a.say_test:
        s = Speaker()
        s.say("Voice cues are working. Stop. Next: sweep right.")
        s.close()
        return 0
    run(Path(a.folder), topup=a.topup)
    return 0


if __name__ == "__main__":
    sys.exit(main())
