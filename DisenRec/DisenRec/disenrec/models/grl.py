import torch
from torch.autograd import Function
import torch.nn as nn


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


class GradientReversalLayer(nn.Module):
    """Identity forward; multiplies incoming gradient by -lambda on backward."""

    def __init__(self, lambd: float = 1.0):
        super().__init__()
        self.lambd = lambd

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradReverse.apply(x, self.lambd)


def _demo():
    grl = GradientReversalLayer(lambd=2.0)
    x = torch.randn(4, 3, requires_grad=True)
    y = grl(x)
    assert torch.allclose(y, x), "forward must be identity"
    loss = y.sum()
    loss.backward()
    # d(sum)/dx would be +1 without GRL; with GRL(lambda=2) it must be -2.
    assert torch.allclose(x.grad, torch.full_like(x, -2.0)), x.grad
    print("GRL OK: forward=identity, backward gradient reversed and scaled.")


if __name__ == "__main__":
    _demo()
