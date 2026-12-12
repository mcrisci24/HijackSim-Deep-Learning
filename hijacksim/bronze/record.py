"""Bronze recorder: drive the Donkey simulator with a gamepad and save every frame raw.

What it saves per frame: the exact image bytes the simulator sent, the steering/throttle I sent
while that frame was the newest one on screen, the raw stick/trigger values, and the full raw
telemetry message (cte, speed, position, hit, gyro, ...). Lap counting comes from the start-line
messages. Nothing is cleaned here; that is Silver's job.

Before running: open donkey_sim.exe yourself and leave it on the main menu.

Run (PowerShell, project root):
    .venv\\Scripts\\python.exe -m hijacksim.bronze.record --track generated_track
Smoke test without a person (writes to data/bronze_smoke, not data/bronze):
    .venv\\Scripts\\python.exe -m hijacksim.bronze.record --track generated_track --input scripted --frames 200 --no-hud

Pad controls: left stick steer | RT throttle | LT brake/reverse | A start/pause recording |
              B reset car to start | Back or Start = stop and save.
HUD window keys (backup): R start/pause, Esc stop and save.
"""
import argparse
import base64
import importlib.metadata as md
import json
import platform
import subprocess
import sys
import threading
import time
import tomllib
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hijacksim import PROJECT_ROOT
from hijacksim.bronze.inputs import ControlSample, GamepadInput, ScriptedInput
from hijacksim.bronze.session import BronzeSessionWriter
from hijacksim.hashing import cached_sha256, sha256_file
from hijacksim.log import get_logger
from hijacksim.tracks import TRACKS

STAGE = "bronze.record"


class TelemetryTap:
    """Grabs each raw telemetry message before gym-donkeycar decodes it.

    gym-donkeycar decodes the image to a numpy array and drops fields it doesn't use. I want the
    exact bytes and every field, so I wrap its 'telemetry' handler. I store the message *before*
    calling the original handler, because the original is what wakes up env.step(); that way the
    tap is always at least as new as the frame step() just waited for.
    """

    def __init__(self, handler) -> None:
        self.lock = threading.Lock()
        self.seq = 0
        self.latest: tuple[int, float, bytes, dict] | None = None
        self._orig = handler.fns["telemetry"]
        handler.fns["telemetry"] = self._on_telemetry

    def _on_telemetry(self, msg: dict) -> None:
        raw = base64.b64decode(msg["image"])
        meta = {k: v for k, v in msg.items() if k not in ("image", "image_b")}
        with self.lock:
            self.seq += 1
            self.latest = (self.seq, time.time(), raw, meta)
        self._orig(msg)

    def get(self):
        with self.lock:
            return self.latest


def never_over(self) -> None:
    """Replacement episode-over rule: never end the episode.

    The default ends it when the car leaves the lane or hits something. For recording I keep
    driving through those moments (the human recovers or presses B), and Silver drops them by rule.
    """
    self.over = False


def git_info() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True,
                               timeout=10)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": None if status is None else bool(status)}


def package_versions() -> dict[str, str | None]:
    out = {}
    for pkg in ("gym-donkeycar", "gymnasium", "numpy", "pillow", "pygame"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


class Hud:
    """Small status window. It also gives Windows a window so pygame's event loop runs."""

    def __init__(self, track: str, max_cte: float) -> None:
        import pygame
        self.pg = pygame
        pygame.init()
        self.screen = pygame.display.set_mode((460, 216))
        pygame.display.set_caption(f"HijackSim recorder - {track}")
        self.font = pygame.font.SysFont("consolas", 20)
        self.big = pygame.font.SysFont("consolas", 34, bold=True)
        self.max_cte = max_cte
        # Last ~2 s of track-progress nodes, so I can tell the driver if they're going the wrong way.
        self.nodes: deque[int] = deque(maxlen=40)

    def direction(self, node: int | None, total: int | None) -> str:
        """'RIGHT WAY', 'WRONG WAY' or '-' from how activeNode moved over the last ~2 s.

        The sim numbers its track nodes in the intended driving direction, so the node count
        going up means the right way. I unwrap the jump at the finish line (last node -> 0).
        """
        if node is None or not total:
            return "-"
        self.nodes.append(int(node))
        steps = [((b - a + total // 2) % total) - total // 2 for a, b in zip(self.nodes, list(self.nodes)[1:])]
        net = sum(steps)
        return "RIGHT WAY" if net > 0 else "WRONG WAY" if net < 0 else "-"

    def draw(self, recording: bool, frames: int, c: ControlSample, meta: dict, lap: int,
             resets: int) -> None:
        pg, s = self.pg, self.screen
        s.fill((20, 20, 24))
        label, col = ("● REC", (230, 40, 40)) if recording else ("PAUSED  (press A)", (150, 150, 150))
        s.blit(self.big.render(label, True, col), (12, 8))
        cte = float(meta.get("cte", 0.0) or 0.0)
        hit = meta.get("hit", "none")
        node, total = meta.get("activeNode"), meta.get("totalNodes")
        way = self.direction(node, total)
        lines = [
            f"frames saved {frames:7d}   laps {lap}   resets {resets}",
            f"steer {c.steering:+.2f}   throttle {c.throttle:+.2f}   speed {float(meta.get('speed', 0) or 0):5.2f}",
            f"cte {cte:+6.2f}   hit {hit}",
            f"track node {node if node is not None else '-'}/{total or '-'}   {way}",
        ]
        for i, line in enumerate(lines):
            colour = (220, 220, 220)
            if i == 2 and (abs(cte) > self.max_cte or hit != "none"):
                colour = (240, 90, 90)
            if i == 3:
                colour = {"RIGHT WAY": (80, 200, 120), "WRONG WAY": (240, 90, 90)}.get(way, colour)
            s.blit(self.font.render(line, True, colour), (12, 60 + 26 * i))
        # steering bar
        pg.draw.rect(s, (60, 60, 70), (12, 176, 436, 18))
        x = 12 + int((c.steering + 1) / 2 * 436)
        pg.draw.rect(s, (80, 200, 120), (min(x, 230), 176, abs(x - 230), 18))
        pg.display.flip()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", required=True, choices=sorted(TRACKS))
    p.add_argument("--input", choices=["gamepad", "scripted"], default="gamepad")
    p.add_argument("--frames", type=int, default=200, help="scripted input only: frames to drive")
    p.add_argument("--no-hud", action="store_true", help="don't open the status window")
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "record.toml")
    p.add_argument("--max-throttle", type=float, help="override [controls].max_throttle")
    p.add_argument("--note", default="", help="free-text note saved in the manifest")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    paths = {k: PROJECT_ROOT / v for k, v in cfg["paths"].items()}
    ctl = dict(cfg["controls"])
    if args.max_throttle is not None:
        ctl["max_throttle"] = args.max_throttle

    session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = paths["smoke_dir"] if args.input == "scripted" else paths["bronze_dir"]
    session_dir = root / args.track / session_id
    log = get_logger(STAGE, session_id)

    # 1. Driver input first: if the pad is missing I want to fail before touching the sim.
    if args.input == "gamepad":
        driver = GamepadInput(ctl["steer_deadzone"], ctl["max_throttle"], ctl["max_reverse"],
                              ctl.get("invert_steering", False))
    else:
        driver = ScriptedInput(args.frames)
    log.info(f"input: {driver.name}")

    # 2. Provenance. The zip hash is cached by (path, size, mtime) so it's only computed once.
    sim_zip_sha = cached_sha256(paths["sim_zip"], paths["hash_cache"]) if paths["sim_zip"].exists() else None
    if sim_zip_sha and sim_zip_sha != cfg["sim"]["zip_sha256_expected"]:
        log.warning(f"simulator zip sha256 {sim_zip_sha} != expected {cfg['sim']['zip_sha256_expected']}")
    code_files = ["hijacksim/bronze/record.py", "hijacksim/bronze/inputs.py",
                  "hijacksim/bronze/session.py", "hijacksim/sim.py", "configs/record.toml",
                  "configs/track_roles.toml"]
    roles = tomllib.loads((PROJECT_ROOT / "configs" / "track_roles.toml").read_text(encoding="utf-8"))["roles"]
    track_role = roles.get(args.track, "unassigned")
    if track_role.startswith("test"):
        log.info(f"{args.track} is a TEST track ({track_role}): this session is sealed for final "
                 "evaluation and never used for training or tuning")
    elif track_role == "unassigned":
        log.warning(f"{args.track} has no role in configs/track_roles.toml; recording anyway")
    meta: dict[str, Any] = {
        "stage": "bronze",
        "session_id": session_id,
        "track": args.track,
        "env_id": TRACKS[args.track],
        "track_role": track_role,
        "input_source": "scripted" if args.input == "scripted" else "human_gamepad",
        "controller": driver.name,
        "note": args.note,
        "sim": {"version": cfg["sim"]["version"], "zip_sha256": sim_zip_sha,
                "exe_sha256": sha256_file(paths["sim_exe"]) if paths["sim_exe"].exists() else None,
                "img_enc_requested": cfg["sim"]["img_enc"],
                "settings_note": "sim menu settings (randomLight etc.) are not readable over the API; "
                                 "defaults assumed unless the note says otherwise"},
        "controls": ctl,
        "label_pairing": "each row = the newest frame at the moment the command was read, plus that "
                         "command; human reaction delay is NOT corrected here (Silver can shift labels "
                         "using t_frame_recv / t_control_sent)",
        "git": git_info(),
        "code_sha256": {f: sha256_file(PROJECT_ROOT / f) for f in code_files},
        "packages": package_versions(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }

    writer = BronzeSessionWriter(session_dir, meta, cfg["record"]["flush_every"])
    log = get_logger(STAGE, session_id, session_dir / "record.log")
    log.info(f"session folder: {session_dir}")

    import numpy as np

    from hijacksim.sim import close_env, make_env

    env = None
    status, error = "failed", None
    stop_reason = "error"
    stats = {"ticks": 0, "telemetry_msgs_at_end": 0, "stale_ticks": 0, "resets": 0,
             "recording_segments": 0, "max_lap_count_seen": 0}
    try:
        conf = {"exe_path": "remote", "host": cfg["sim"]["host"], "port": cfg["sim"]["port"],
                "start_delay": 1, "car_name": cfg["sim"]["car_name"], "max_cte": cfg["sim"]["max_cte"],
                "cam_config": {"img_enc": cfg["sim"]["img_enc"]}, "log_level": 30}
        log.info(f"connecting to the simulator on {conf['host']}:{conf['port']} (it must already be open)")
        env, scene = make_env(TRACKS[args.track], conf, log)
        writer.meta["sim"]["scene_loaded"] = scene   # proof of which track this data came from
        log.info(f"simulator loaded scene {scene!r}")
        handler = env.unwrapped.viewer.handler
        tap = TelemetryTap(handler)
        env.unwrapped.set_episode_over_fn(never_over)
        env.reset()
        log.info("connected; car is on the start line")

        hud = None if args.no_hud else Hud(args.track, cfg["sim"]["max_cte"])
        pg = getattr(driver, "_pg", None) or (hud.pg if hud else None)

        recording = False
        reset_index = 0
        segment_id = -1
        last_saved_seq = -1
        lap_offset = 0          # lap_count goes back to 0 on every reset, so I keep a running total
        t_start = time.perf_counter()
        quit_now = False
        c = ControlSample(0.0, 0.0, 0.0, 0.0, 0.0)

        while not quit_now:
            hud_toggle = hud_quit = False
            if pg is not None:
                for ev in pg.event.get():
                    if ev.type == pg.QUIT:
                        hud_quit = True
                    elif ev.type == pg.KEYDOWN and ev.key == pg.K_ESCAPE:
                        hud_quit = True
                    elif ev.type == pg.KEYDOWN and ev.key == pg.K_r:
                        hud_toggle = True

            snap = tap.get()                  # the newest frame, i.e. what's on screen now
            c = driver.read()                 # what the driver is doing in response to it
            if c.quit or hud_quit:
                stop_reason = "user_stop"
                break
            if c.toggle_record or hud_toggle:
                recording = not recording
                if recording:
                    segment_id += 1
                    stats["recording_segments"] += 1
                log.info(f"recording {'ON' if recording else 'PAUSED'} (segment {segment_id})")
            if c.reset_car:
                lap_offset += handler.lap_count
                env.reset()
                reset_index += 1
                stats["resets"] += 1
                log.info(f"car reset to start (reset #{reset_index})")
                continue

            t_ctrl = time.time()
            env.step(np.array([c.steering, c.throttle], dtype=np.float32))
            stats["ticks"] += 1

            if recording and snap is not None:
                seq, t_recv, img, tel = snap
                if seq == last_saved_seq:
                    stats["stale_ticks"] += 1   # no new frame since last save; don't save a duplicate
                else:
                    last_saved_seq = seq
                    lap_count = handler.lap_count
                    stats["max_lap_count_seen"] = max(stats["max_lap_count_seen"], lap_count)
                    writer.write_frame(img, {
                        "telemetry_seq": seq,
                        "t_frame_recv": t_recv,
                        "t_control_sent": t_ctrl,
                        "segment_id": segment_id,
                        "reset_index": reset_index,
                        "lap_count": lap_count,
                        "lap_total": lap_offset + lap_count,
                        "last_lap_time": handler.last_lap_time,
                        "cmd_steering": c.steering,
                        "cmd_throttle": c.throttle,
                        "raw_stick_x": c.raw_stick_x,
                        "raw_trigger_right": c.raw_trigger_right,
                        "raw_trigger_left": c.raw_trigger_left,
                        "telemetry": tel,
                    })
            if hud is not None:
                hud.draw(recording, writer.n_frames, c, snap[3] if snap else {},
                         lap_offset + handler.lap_count, reset_index)

        stats["telemetry_msgs_at_end"] = tap.seq
        elapsed = time.perf_counter() - t_start
        stats["loop_seconds"] = round(elapsed, 2)
        stats["ticks_per_sec"] = round(stats["ticks"] / elapsed, 2) if elapsed > 0 else None
        status = "complete"
    except KeyboardInterrupt:
        # Ctrl+C is a normal way to stop; everything written so far is consistent.
        stop_reason = "keyboard_interrupt"
        status = "complete"
    except Exception as e:  # noqa: BLE001 - I log it, mark the session failed, then re-raise
        error = f"{type(e).__name__}: {e}"
        log.exception("recorder failed")
        raise
    finally:
        if env is not None:
            try:
                close_env(env)   # back to the sim's main menu, so the next track really loads
            except Exception as e:  # noqa: BLE001
                log.warning(f"close_env() raised {e!r}")
        manifest = writer.close(status, {"stop_reason": stop_reason, "error": error, "stats": stats})
        log.info(f"status={status} frames={writer.n_frames} bytes={writer.n_bytes_frames:,} "
                 f"stats={json.dumps(stats)}")
        log.info(f"manifest: {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
