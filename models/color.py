from torch import nn

from .attention import Spatial_Attention


class ChannelReference(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 1, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(1, 1, 3, padding=1),
        )

    def forward(self, means):
        channels = self.conv(means.flatten(1).unsqueeze(1)).sigmoid()
        return channels.mean(dim=2, keepdim=True).unsqueeze(-1)


class CCB(nn.Module):
    def __init__(self, mode="ugw"):
        super().__init__()
        if mode not in ("off", "attention", "gw", "ugw"):
            raise ValueError("Invalid color correction mode")
        self.mode = mode
        if mode == "ugw":
            self.ECA = ChannelReference()
        if mode != "off":
            self.SP = Spatial_Attention()
        self.ave = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        if self.mode == "off":
            return x
        attention = self.SP(x)
        if self.mode == "attention":
            return x * attention
        means = self.ave(x)
        if self.mode == "gw":
            gain = means.mean(dim=1, keepdim=True) / means.clamp_min(1e-6)
            return x + attention * (gain * x - x)
        correction = (self.ECA(means) - means) * attention
        return x + correction * x
