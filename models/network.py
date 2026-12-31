from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import VSSB
from .color import CCB
from .sampling import Downsample, Downsample1, OverlapPatchEmbed, Upsample, Upsample1


class AUIE(nn.Module):
    """Multiscale encoder-decoder with four directional state caches."""

    def __init__(self, *, scan="snake", cache="full", ccb="ugw"):
        super().__init__()
        if scan not in ("snake", "zigzag") or cache not in ("off", "ga", "mu", "full"):
            raise ValueError("Invalid scan or cache mode")

        def stage(width, depth, first=False):
            return nn.ModuleList(
                VSSB(width, width // 12, scan, cache, first and i == 0)
                for i in range(depth)
            )

        self.patch_embed = OverlapPatchEmbed()
        self.encoder1 = stage(48, 2, first=True)
        self.encoder2 = stage(96, 3)
        self.encoder3 = stage(192, 3)
        self.latent = stage(384, 4)
        self.decoder3 = stage(192, 3)
        self.decoder2 = stage(96, 3)
        self.decoder1 = stage(96, 2)
        self.down1_2 = Downsample(48)
        self.down2_3 = Downsample(96)
        self.down3_4 = Downsample1(192)
        self.up_channel1 = nn.Linear(3, 96)
        self.up_channel2 = nn.Linear(3, 192)
        # The original checkpoint stores this projection but bypasses it at the bottleneck.
        self.up_channel3 = nn.Linear(3, 384).requires_grad_(False)
        self.WB = CCB(ccb)
        self.up4_3 = Upsample1(384)
        self.up3_2 = Upsample(192)
        self.up2_1 = Upsample(96)
        self.down_channel3 = nn.Conv2d(384, 192, 1, bias=False)
        self.down_channel2 = nn.Conv2d(192, 96, 1, bias=False)
        if cache in ("mu", "full"):
            self.inter_down1_2 = Downsample(4)
            self.inter_down2_3 = Downsample(8)
            self.inter_down3_4 = Downsample(16)
            self.inter_up4_3 = Upsample(32)
            self.inter_up3_2 = Upsample(16)
            self.inter_up2_1 = Upsample(8)
            self.resize = nn.Linear(4, 8)
        self.rec = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(96, 6, 1, bias=False)),
            ("relu", nn.LeakyReLU()),
            ("conv2", nn.Conv2d(6, 3, 3, padding=1)),
            ("sig", nn.Sigmoid()),
        ]))

    @staticmethod
    def _grid(x, h, w):
        return x.transpose(1, 2).reshape(x.size(0), -1, h, w).contiguous()

    def forward(self, image):
        height, width = image.shape[-2:]
        image = F.pad(image, (0, -width % 8, 0, -height % 8), mode="replicate")
        h, w = image.shape[-2:]
        x, cache = self.patch_embed(image), None
        skips = []
        for level, blocks in enumerate((self.encoder1, self.encoder2, self.encoder3), 1):
            for block in blocks:
                x, cache = block(x, (h, w), cache)
            skips.append(x)
            name = f"down{level}_{level + 1}"
            x = getattr(self, name)(x, h, w)
            if cache is not None:
                op = getattr(self, "inter_" + name)
                cache = op(cache.flatten(0, 1), h, w).unflatten(0, (-1, 4))
            h, w = h // 2, w // 2
            if level < 3:
                image = F.interpolate(image, scale_factor=0.5, mode="nearest")
                project = getattr(self, f"up_channel{level}")
                x = project(image.flatten(2).transpose(1, 2)) + x

        x = self.WB(x.transpose(1, 2).unflatten(2, (h, w))).flatten(2).transpose(1, 2)
        for block in self.latent:
            x, cache = block(x, (h, w), cache)

        for level in (3, 2, 1):
            name = f"up{level + 1}_{level}"
            x = torch.cat((getattr(self, name)(x, h, w), skips.pop()), dim=2)
            if cache is not None:
                op = getattr(self, "inter_" + name)
                cache = op(cache.flatten(0, 1), h, w).unflatten(0, (-1, 4))
                if level == 1:
                    cache = self.resize(cache)
            h, w = h * 2, w * 2
            if level > 1:
                reduce = getattr(self, f"down_channel{level}")
                x = reduce(self._grid(x, h, w)).flatten(2).transpose(1, 2)
            for block in getattr(self, f"decoder{level}"):
                x, cache = block(x, (h, w), cache)
        return self.rec(self._grid(x, h, w))[:, :, :height, :width]
