"""Short track names I use in folders, mapped to the gym-donkeycar environment ids.

I left out donkey-thunderhill-track-v0: gym-donkeycar registers it, but sim v25.10.06 has no
"thunderhill" scene (scene list checked 2026-11-11 against the simulator's own scene names), and asking for it
makes gym-donkeycar wait forever.
"""

TRACKS: dict[str, str] = {
    "generated_track": "donkey-generated-track-v0",
    "generated_roads": "donkey-generated-roads-v0",
    "mountain_track": "donkey-mountain-track-v0",
    "warren": "donkey-warren-track-v0",
    "mini_monaco": "donkey-minimonaco-track-v0",
    "circuit_launch": "donkey-circuit-launch-track-v0",
    "roboracingleague": "donkey-roboracingleague-track-v0",
    "sparkfun_avc": "donkey-avc-sparkfun-v0",
    "waveshare": "donkey-waveshare-v0",
    "warehouse": "donkey-warehouse-v0",
}
