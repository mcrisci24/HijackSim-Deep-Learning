"""Connect to / disconnect from the running Donkey simulator safely.

Why this exists (found 2026-11-11 by the track survey): gym-donkeycar only loads a scene when the
simulator is at its main menu, and env.close() does NOT send it back there. So after the first
connection, every later request for a different track was silently ignored: the survey asked for
11 tracks and got generated_track 11 times. A recorder with that bug would label data with the
wrong track.

Fix:
- `make_env` records whether a load_scene request was actually sent for the track I asked for.
  If not (the sim was already inside some scene), it sends exit_scene, reconnects once, and
  checks again. If it still can't confirm, it raises instead of recording mislabelled data.
- `close_env` sends exit_scene before disconnecting, so the sim is back at the menu for the next run.
"""
import time
from typing import Any

from gym_donkeycar.envs.donkey_sim import DonkeyUnitySimHandler

_orig_send_load_scene = DonkeyUnitySimHandler.send_load_scene


def _tracking_send_load_scene(self, scene_name: str) -> None:
    # I note the scene name on the handler so I can prove later which scene was requested.
    self.hijacksim_scene_load_sent = scene_name
    _orig_send_load_scene(self, scene_name)


# I patch the class method once at import: the handler's message table is built from the class,
# so this has to happen before gym.make() creates the handler.
DonkeyUnitySimHandler.send_load_scene = _tracking_send_load_scene


class SceneNotConfirmed(RuntimeError):
    pass


def _connect(env_id: str, conf: dict[str, Any]):
    import gymnasium as gym
    import gym_donkeycar  # noqa: F401  (registers the envs)
    env = gym.make(env_id, conf=conf)
    handler = env.unwrapped.viewer.handler
    # gym.make returns once the car is loaded; the scene load (if any) was sent before that.
    return env, handler, getattr(handler, "hijacksim_scene_load_sent", None)


def make_env(env_id: str, conf: dict[str, Any], log=None, settle_s: float = 3.0):
    """Connect and confirm the simulator loaded the scene for `env_id`.

    Returns (env, scene_name). Raises SceneNotConfirmed if I can't confirm the scene.
    """
    env, handler, sent = _connect(env_id, conf)
    wanted = handler.SceneToLoad
    if sent == wanted:
        return env, wanted
    if log:
        log.warning(f"simulator was already inside a track (no scene load for {wanted!r}); "
                    "sending it back to the menu and reconnecting once")
    close_env(env, settle_s)
    env, handler, sent = _connect(env_id, conf)
    if sent == wanted:
        return env, wanted
    close_env(env, settle_s)
    raise SceneNotConfirmed(f"Couldn't confirm the simulator loaded {wanted!r}. Close donkey_sim.exe, "
                            "open it again, leave it on the main menu, and rerun.")


def close_env(env, settle_s: float = 3.0) -> None:
    """Send the sim back to its main menu, then disconnect."""
    try:
        env.unwrapped.viewer.exit_scene()
        # The message goes out on the client's background thread; I give it time to send and for
        # the sim to unload before I cut the connection.
        time.sleep(settle_s)
    finally:
        env.close()
