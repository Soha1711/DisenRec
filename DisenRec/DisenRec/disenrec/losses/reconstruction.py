import torch
import torch.nn.functional as F


def reconstruction_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(recon, target)


def _demo():
    a = torch.zeros(4, 8)
    b = torch.zeros(4, 8)
    assert reconstruction_loss(a, b).item() == 0.0
    b2 = torch.ones(4, 8)
    val = reconstruction_loss(a, b2).item()
    assert abs(val - 1.0) < 1e-6, val
    print("reconstruction_loss OK")


if __name__ == "__main__":
    _demo()
