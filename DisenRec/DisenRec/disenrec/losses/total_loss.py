from disenrec.losses.reconstruction import reconstruction_loss
from disenrec.losses.adversarial import adversarial_loss
from disenrec.losses.bpr import bpr_loss


def total_loss(recon, target, genre_logits, genre_labels,
                z_anchor, z_pos, z_neg, lambda_adv: float = 1.0, lambda_bpr: float = 1.0,
                lambda_recon: float = 1.0):
    """lambda_* default to 1.0 (documented full loss). Phase 16 ablations set
    one lambda to 0.0 to remove that term's gradient contribution while
    still computing/logging its raw value, rather than deleting the term
    from the code (keeps all ablations diffing a single number)."""
    l_recon = reconstruction_loss(recon, target)
    l_adv = adversarial_loss(genre_logits, genre_labels)
    l_bpr = bpr_loss(z_anchor, z_pos, z_neg)
    l_total = lambda_recon * l_recon + lambda_adv * l_adv + lambda_bpr * l_bpr
    return l_total, {"recon": l_recon.item(), "adv": l_adv.item(), "bpr": l_bpr.item(), "total": l_total.item()}
