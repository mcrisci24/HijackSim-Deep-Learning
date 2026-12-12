"""PilotNet-style steering CNN.

I follow NVIDIA's end-to-end driving network (Bojarski et al., 2016, "End to End Learning
for Self-Driving Cars"): three 5x5 stride-2 convolutions, two 3x3 convolutions, then four
dense layers down to one steering value. It's small, well studied for exactly this task,
and fast enough to run closed-loop in the simulator. Changes from the paper:
- input is the 80x160 crop below the sky (paper: 66x200 YUV);
- ELU activations and dropout before the dense layers (the paper doesn't list regularisation);
- normalisation happens outside the network, with the training frames' channel mean/std.
"""
from __future__ import annotations

import torch
from torch import nn


class PilotNet(nn.Module):
    def __init__(self, in_hw: tuple[int, int] = (80, 160), dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2), nn.ELU(),
            nn.Conv2d(24, 36, 5, stride=2), nn.ELU(),
            nn.Conv2d(36, 48, 5, stride=2), nn.ELU(),
            nn.Conv2d(48, 64, 3), nn.ELU(),
            nn.Conv2d(64, 64, 3), nn.ELU(),
        )
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 3, *in_hw)).numel()
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(n_flat, 100), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(100, 50), nn.ELU(),
            nn.Linear(50, 10), nn.ELU(),
            nn.Linear(10, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) normalised floats. Returns steering, shape (B,)."""
        return self.head(self.features(x)).squeeze(1)


class PilotNetGRU(nn.Module):
    """PilotNet's convolutions on each frame of a short window, then a GRU over the window.

    Model G. Each frame goes through the same conv stack and first dense layer (100 units) as
    PilotNet; the GRU reads those 100-number summaries oldest to newest, and the head turns its
    last output into the steering for the newest frame. The window is a fixed length (no hidden
    state carried between windows), so driving the car is exactly what training saw.
    """

    def __init__(self, in_hw: tuple[int, int] = (80, 160), dropout: float = 0.3, hidden: int = 64) -> None:
        super().__init__()
        self.features = PilotNet(in_hw, dropout).features
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 3, *in_hw)).numel()
        self.embed = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(n_flat, 100), nn.ELU())
        self.gru = nn.GRU(100, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 50), nn.ELU(),
            nn.Linear(50, 10), nn.ELU(),
            nn.Linear(10, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, 3, H, W) normalised floats, oldest frame first. Returns steering, shape (B,)."""
        b, seq = x.shape[:2]
        f = self.embed(self.features(x.flatten(0, 1))).view(b, seq, -1)
        out, _ = self.gru(f)
        return self.head(out[:, -1]).squeeze(1)


def build_net(mcfg: dict, cfg: dict, in_hw: tuple[int, int], dropout: float | None = None) -> nn.Module:
    """The network for one model's config entry: PilotNet unless the model asks for the GRU."""
    p = cfg["net"]["dropout"] if dropout is None else dropout
    if mcfg.get("arch", "pilotnet") == "gru":
        return PilotNetGRU(in_hw, p, mcfg["gru_hidden"])
    return PilotNet(in_hw, p)


def seq_len_of(mcfg: dict) -> int:
    """Frames per input: 1 for PilotNet, the window length for the GRU."""
    return int(mcfg.get("seq_len", 1)) if mcfg.get("arch", "pilotnet") == "gru" else 1


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
