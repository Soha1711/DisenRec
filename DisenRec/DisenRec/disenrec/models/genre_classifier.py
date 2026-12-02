import torch
import torch.nn as nn


class GenreClassifier(nn.Module):
    """32-d (GRL'd z_mood) -> 64 -> 16 -> num_genres logits."""

    def __init__(self, in_dim: int = 32, hidden: int = 64, bottleneck: int = 16, num_genres: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, bottleneck), nn.ReLU(),
            nn.Linear(bottleneck, num_genres),
        )

    def forward(self, z_mood_grl: torch.Tensor) -> torch.Tensor:
        return self.net(z_mood_grl)


def _demo():
    clf = GenreClassifier(num_genres=2)
    z = torch.randn(5, 32)
    logits = clf(z)
    assert logits.shape == (5, 2)
    print("GenreClassifier OK:", logits.shape)


if __name__ == "__main__":
    _demo()
