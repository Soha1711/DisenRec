import torch
import torch.nn as nn


class LatentSplit(nn.Module):
    """64-d shared representation -> z_mood (32) and z_genre (16)."""

    def __init__(self, in_dim: int = 64, mood_dim: int = 32, genre_dim: int = 16):
        super().__init__()
        self.to_mood = nn.Linear(in_dim, mood_dim)
        self.to_genre = nn.Linear(in_dim, genre_dim)
        self.mood_dim = mood_dim
        self.genre_dim = genre_dim

    def forward(self, h: torch.Tensor):
        return self.to_mood(h), self.to_genre(h)


def _demo():
    split = LatentSplit()
    h = torch.randn(5, 64)
    z_mood, z_genre = split(h)
    assert z_mood.shape == (5, 32) and z_genre.shape == (5, 16)
    print("LatentSplit OK:", z_mood.shape, z_genre.shape)


if __name__ == "__main__":
    _demo()
