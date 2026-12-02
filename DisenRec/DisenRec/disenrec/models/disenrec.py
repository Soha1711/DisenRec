import torch
import torch.nn as nn

from disenrec.models.encoder import Encoder
from disenrec.models.latent import LatentSplit
from disenrec.models.grl import GradientReversalLayer
from disenrec.models.genre_classifier import GenreClassifier
from disenrec.models.decoder import Decoder
from disenrec.models.fusion import fuse


class DisenRec(nn.Module):
    """Full model. use_grl=False reproduces the "no-GRL" ablation/baseline
    (Assumption Register Issue H / spec Section 30-31): identical
    architecture, but genre classifier sees raw z_mood, so its gradient is
    NOT reversed into the encoder."""

    def __init__(self, input_dim: int = 8, num_genres: int = 2,
                 mood_dim: int = 32, genre_dim: int = 16, grl_lambda: float = 1.0,
                 use_grl: bool = True):
        super().__init__()
        self.encoder = Encoder(input_dim=input_dim)
        self.latent = LatentSplit(in_dim=self.encoder.output_dim, mood_dim=mood_dim, genre_dim=genre_dim)
        self.grl = GradientReversalLayer(lambd=grl_lambda)
        self.use_grl = use_grl
        self.genre_classifier = GenreClassifier(in_dim=mood_dim, num_genres=num_genres)
        self.decoder = Decoder(in_dim=mood_dim + genre_dim, out_dim=input_dim)

    def forward(self, x: torch.Tensor):
        h = self.encoder(x)
        z_mood, z_genre = self.latent(h)
        z_for_clf = self.grl(z_mood) if self.use_grl else z_mood
        genre_logits = self.genre_classifier(z_for_clf)
        recon = self.decoder(fuse(z_mood, z_genre))
        return {
            "z_mood": z_mood,
            "z_genre": z_genre,
            "genre_logits": genre_logits,
            "recon": recon,
        }

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _demo():
    model = DisenRec(input_dim=8, num_genres=2)
    x = torch.randn(6, 8)
    out = model(x)
    assert out["z_mood"].shape == (6, 32)
    assert out["z_genre"].shape == (6, 16)
    assert out["genre_logits"].shape == (6, 2)
    assert out["recon"].shape == (6, 8)
    loss = out["recon"].sum() + out["genre_logits"].sum()
    loss.backward()  # verifies gradient flow end-to-end
    print("DisenRec OK. Param count:", model.param_count())


if __name__ == "__main__":
    _demo()
