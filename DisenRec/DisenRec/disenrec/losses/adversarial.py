import torch
import torch.nn.functional as F


def adversarial_loss(genre_logits: torch.Tensor, genre_labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of the genre classifier. Gradient reversal (in the model)
    is what makes minimizing this w.r.t. the classifier act adversarially
    w.r.t. the encoder -- this function itself is a plain CE loss."""
    return F.cross_entropy(genre_logits, genre_labels)


def _demo():
    logits = torch.tensor([[10.0, -10.0], [-10.0, 10.0]])
    labels = torch.tensor([0, 1])
    val = adversarial_loss(logits, labels).item()
    assert val < 0.01, val  # confident-correct predictions -> near-zero CE
    print("adversarial_loss OK:", val)


if __name__ == "__main__":
    _demo()
