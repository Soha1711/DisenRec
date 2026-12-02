import torch


def fuse(z_mood: torch.Tensor, z_genre: torch.Tensor) -> torch.Tensor:
    """Concatenate z_mood and z_genre for the decoder."""
    return torch.cat([z_mood, z_genre], dim=-1)


def _demo():
    a = torch.randn(5, 32)
    b = torch.randn(5, 16)
    out = fuse(a, b)
    assert out.shape == (5, 48)
    print("fuse OK:", out.shape)


if __name__ == "__main__":
    _demo()
