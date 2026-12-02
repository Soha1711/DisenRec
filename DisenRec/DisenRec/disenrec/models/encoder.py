import torch
import torch.nn as nn


class Encoder(nn.Module):
    """8 acoustic features -> 64-d shared representation.
    Documented: 9->128->64. Implemented: 8->128->64 (loudness unavailable,
    see docs/methodology/research_assumption_register.md Issue D)."""

    def __init__(self, input_dim: int = 8, hidden1: int = 128, hidden2: int = 64):
        super().__init__()
        self.bn = nn.BatchNorm1d(input_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1), nn.ReLU(),
            nn.Linear(hidden1, hidden2), nn.ReLU(),
        )
        self.output_dim = hidden2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.bn(x))


def _demo():
    enc = Encoder(input_dim=8)
    x = torch.randn(5, 8)
    out = enc(x)
    assert out.shape == (5, 64), out.shape
    print("Encoder OK:", out.shape)


if __name__ == "__main__":
    _demo()
