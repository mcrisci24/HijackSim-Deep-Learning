"""Driver inputs for the recorder: a real gamepad, or a scripted driver for smoke tests.

Both return a ControlSample each tick. Button presses come back as one-shot events
(true only on the tick the button goes down), so holding A doesn't flip recording 20x a second.
"""
import math
import os
from dataclasses import dataclass, field


@dataclass
class ControlSample:
    steering: float            # command sent to the sim, -1 (left) .. +1 (right)
    throttle: float            # command sent to the sim, negative = brake/reverse
    raw_stick_x: float         # stick value before deadzone/inversion, for the record
    raw_trigger_right: float   # 0..1
    raw_trigger_left: float    # 0..1
    toggle_record: bool = False
    reset_car: bool = False
    quit: bool = False
    extra: dict = field(default_factory=dict)


def apply_deadzone(x: float, deadzone: float) -> float:
    """Zero out stick drift below `deadzone`, then rescale so full stick is still +-1.

    I rescale instead of just clipping so there's no jump from 0 to 0.05 at the edge.
    """
    if not 0.0 <= deadzone < 1.0:
        raise ValueError(f"deadzone must be in [0, 1), got {deadzone}")
    ax = abs(x)
    if ax <= deadzone:
        return 0.0
    return math.copysign(min(1.0, (ax - deadzone) / (1.0 - deadzone)), x)


def combine_throttle(trigger_right: float, trigger_left: float,
                     max_throttle: float, max_reverse: float) -> float:
    """Right trigger drives forward, left trigger brakes/reverses; both pulled cancel out."""
    tr = min(max(trigger_right, 0.0), 1.0)
    tl = min(max(trigger_left, 0.0), 1.0)
    return tr * max_throttle - tl * max_reverse


class _EdgeDetector:
    """Turns a held button into a single 'pressed' event."""

    def __init__(self) -> None:
        self.prev: dict[str, bool] = {}

    def pressed(self, name: str, down: bool) -> bool:
        was = self.prev.get(name, False)
        self.prev[name] = down
        return down and not was


class GamepadInput:
    """Reads controller 0 through SDL2's standard mapping (Xbox / PlayStation / most pads).

    Controls: left stick X = steer, right trigger = throttle, left trigger = brake/reverse,
    A (Cross) = start/pause recording, B (Circle) = reset car to the start line,
    Back/Share or Start/Options = stop and save.
    """

    def __init__(self, steer_deadzone: float, max_throttle: float, max_reverse: float,
                 invert_steering: bool = False) -> None:
        # I allow background events so the pad keeps working while the sim window has focus.
        os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
        os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
        import pygame
        from pygame._sdl2 import controller

        self._pg = pygame
        pygame.init()
        controller.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No game controller found. Plug it in (or pair it), then run "
                               "Windows' game controller settings to confirm Windows sees it.")
        if not controller.is_controller(0):
            name = pygame.joystick.Joystick(0).get_name()
            raise RuntimeError(f"Controller {name!r} has no standard SDL mapping; it needs a raw-axis "
                               "mapping added in hijacksim/bronze/inputs.py.")
        self.pad = controller.Controller(0)
        self.name = self.pad.name
        self.deadzone = steer_deadzone
        self.max_throttle = max_throttle
        self.max_reverse = max_reverse
        self.invert = invert_steering
        self.edges = _EdgeDetector()

    def read(self) -> ControlSample:
        """Read the pad. The caller must pump pygame events once per tick before this."""
        pg = self._pg
        lx = self.pad.get_axis(pg.CONTROLLER_AXIS_LEFTX) / 32767.0
        rt = self.pad.get_axis(pg.CONTROLLER_AXIS_TRIGGERRIGHT) / 32767.0
        lt = self.pad.get_axis(pg.CONTROLLER_AXIS_TRIGGERLEFT) / 32767.0
        steer = apply_deadzone(max(-1.0, min(1.0, lx)), self.deadzone)
        if self.invert:
            steer = -steer
        b = self.pad.get_button
        return ControlSample(
            steering=steer,
            throttle=combine_throttle(rt, lt, self.max_throttle, self.max_reverse),
            raw_stick_x=lx, raw_trigger_right=rt, raw_trigger_left=lt,
            toggle_record=self.edges.pressed("a", b(pg.CONTROLLER_BUTTON_A)),
            reset_car=self.edges.pressed("b", b(pg.CONTROLLER_BUTTON_B)),
            quit=self.edges.pressed("back", b(pg.CONTROLLER_BUTTON_BACK))
            or self.edges.pressed("start", b(pg.CONTROLLER_BUTTON_START)),
        )


class ScriptedInput:
    """A fake driver for smoke tests: gentle weave at low throttle for `n_frames`, then quit.

    Sessions recorded with this are marked input_source="scripted" and go to the smoke folder,
    so they can never be mistaken for human driving.
    """

    name = "scripted"

    def __init__(self, n_frames: int, throttle: float = 0.25) -> None:
        self.n = n_frames
        self.throttle = throttle
        self.i = 0

    def read(self) -> ControlSample:
        i = self.i
        self.i += 1
        steer = 0.3 * math.sin(i / 15.0)
        return ControlSample(
            steering=steer, throttle=self.throttle,
            raw_stick_x=steer, raw_trigger_right=self.throttle, raw_trigger_left=0.0,
            toggle_record=(i == 0),       # start recording on the first tick
            quit=(i >= self.n),
        )
