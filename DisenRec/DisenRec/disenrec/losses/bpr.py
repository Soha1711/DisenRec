import torch
import torch.nn.functional as F


def bpr_loss(z_anchor: torch.Tensor, z_pos: torch.Tensor, z_neg: torch.Tensor) -> torch.Tensor:
    """Genre-based triplet BPR (see assumption register Issue B):
    -log(sigmoid(sim(a,p) - sim(a,n))), sim = cosine similarity."""
    sim_pos = F.cosine_similarity(z_anchor, z_pos, dim=-1)
    sim_neg = F.cosine_similarity(z_anchor, z_neg, dim=-1)
    return -F.logsigmoid(sim_pos - sim_neg).mean()


def _demo():
    a = torch.tensor([[1.0, 0.0]])
    pos = torch.tensor([[1.0, 0.0]])   # identical -> sim=1
    neg = torch.tensor([[-1.0, 0.0]])  # opposite -> sim=-1
    val = bpr_loss(a, pos, neg).item()
    assert val < 0.15, val  # -log_sigmoid(2) &#8776; 0.127: small relative to -log_sigmoid(0)=0.693
    print("bpr_loss OK:", val)


if __name__ == "__main__":
    _demo()
