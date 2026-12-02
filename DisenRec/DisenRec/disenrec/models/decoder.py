import torch
import torch.nn as nn


class Decoder(nn.Module):
    """[z_mood ; z_genre] (48-d) -> 64 -> 128 -> 8 reconstructed features.
    No bounded output activation: inputs are z-score standardized, not in [0,1]."""

    def __init__(self, in_dim: int = 48, hidden1: int = 64, hidden2: int = 128, out_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1), nn.ReLU(),
            nn.Linear(hidden1, hidden2), nn.ReLU(),
            nn.Linear(hidden2, out_dim),
        )

    def forward(self, z_fused: torch.Tensor) -> torch.Tensor:
        return self.net(z_fused)


def _demo():
    dec = Decoder()
    z = torch.randn(5, 48)
    out = dec(z)
    assert out.shape == (5, 8)
    print("Decoder OK:", out.shape)


if __name__ == "__main__":
    _demo()
