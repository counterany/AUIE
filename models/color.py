from torch import nn

from .attention import Spatial_Attention


class CCB(nn.Module):
    """Feature-space color correction. Table IV and Eqs. 17-19."""

    def __init__(self, channels, mode="ugw"):
        super().__init__()
        if mode not in ("off", "attention", "gw", "ugw"):
            raise ValueError(f"Unknown color correction mode {mode}")
        self.mode = mode
        if mode == "ugw":
            self.reference = nn.Conv2d(channels, channels, 1)
        if mode != "off":
            self.spatial = Spatial_Attention()

    def forward(self, x):
        if self.mode == "off":
            return x
        attention = self.spatial(x)
        if self.mode == "attention":
            return x * attention
        means = x.mean((2, 3), keepdim=True)
        if self.mode == "gw":
            gray = means.mean(dim=1, keepdim=True)
            gain = gray / means.clamp_min(1e-6)
            return x + attention * (gain * x - x)
        gray = self.reference(means).mean(dim=1, keepdim=True)
        return x + attention * (gray - means)
