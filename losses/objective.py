from torch import nn
from torch.nn import functional as F
from torchmetrics.functional.image import structural_similarity_index_measure

from .perceptual import Perceptual


class Objective(nn.Module):
    """Eqs. 20-22. Anchor, positive and negative are output, reference and input."""

    def __init__(self, mode="tpl"):
        super().__init__()
        if mode not in ("none", "pl", "tpl"):
            raise ValueError(f"Unknown perceptual loss {mode}")
        self.perceptual = None if mode == "none" else Perceptual(mode == "tpl")

    def forward(self, output, ref, raw):
        ssim = structural_similarity_index_measure(output, ref, data_range=1.0)
        loss = F.l1_loss(output, ref) + (1 - ssim)
        if self.perceptual is not None:
            loss = loss + 0.1 * self.perceptual(output, ref, raw)
        return loss
