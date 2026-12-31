import torch
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights


class Perceptual(torch.nn.Module):
    """Frozen VGG19 feature distances for Table V."""

    def __init__(self, triplet):
        super().__init__()
        self.triplet = triplet
        self.features = vgg19(weights=VGG19_Weights.DEFAULT).features[:30].eval()
        self.features.requires_grad_(False)

    def forward(self, output, ref, raw):
        loss = output.new_zeros(())
        weights = {1: 1/32, 6: 1/16, 11: 1/8, 20: 1/4, 29: 1}
        for i, layer in enumerate(self.features):
            output, ref = layer(output), layer(ref)
            if self.triplet:
                raw = layer(raw)
            if i in weights:
                distance = F.l1_loss(output, ref)
                if self.triplet:
                    distance = distance / (F.l1_loss(output, raw) + 1e-7)
                loss = loss + weights[i] * distance
        return loss
