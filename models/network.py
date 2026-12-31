import torch
from torch import nn
from torch.nn import functional as F

from .blocks import VSSB
from .color import CCB
from .sampling import Downsample, Downsample1, OverlapPatchEmbed, Upsample, Upsample1


class AUIE(nn.Module):
    def __init__(self, *, scan="snake", cache="full", ccb="ugw"):
        if scan not in ("snake", "zigzag") or cache not in ("off", "ga", "mu", "full"):
            raise ValueError("Invalid scan or cache mode")
        super().__init__()
        self.ipb = OverlapPatchEmbed()
        widths = (48, 96, 192, 384, 192, 96, 96)
        depths = (2, 3, 3, 4, 3, 3, 2)
        self.stages = nn.ModuleList(
            nn.ModuleList(
                VSSB(c, c // 12, scan, cache, first=(i == j == 0))
                for j in range(depths[i])
            ) for i, c in enumerate(widths)
        )
        self.down = nn.ModuleList([Downsample(48), Downsample(96), Downsample1(192)])
        self.up = nn.ModuleList([Upsample1(384), Upsample(192), Upsample(96)])
        if cache in ("mu", "full"):
            self.cache_down = nn.ModuleList(Downsample(n) for n in (4, 8, 16))
            self.cache_up = nn.ModuleList(Upsample(n) for n in (32, 16, 8))
            self.cache_proj = nn.Linear(4, 8)
        self.reduce = nn.ModuleList([nn.Linear(384, 192, bias=False),
                                     nn.Linear(192, 96, bias=False), nn.Identity()])
        self.ccb = CCB(384, ccb)
        self.srb = nn.Sequential(nn.Conv2d(96, 6, 1, bias=False), nn.LeakyReLU(),
                                 nn.Conv2d(6, 3, 3, padding=1), nn.Sigmoid())

    @staticmethod
    def resize_cache(cache, op, h, w):
        resized = op(cache.flatten(0, 1), h, w)
        return resized.unflatten(0, (-1, 4))

    def forward(self, image):
        height, width = image.shape[-2:]
        image = F.pad(image, (0, -width % 8, 0, -height % 8), mode="replicate")
        b, _, h, w = image.shape
        x = self.ipb(image)
        cache = None
        skips = []
        for i, stage in enumerate(self.stages):
            for block in stage:
                x, cache = block(x, (h, w), cache)
            if i < 3:
                skips.append(x)
                x = self.down[i](x, h, w)
                if cache is not None:
                    cache = self.resize_cache(cache, self.cache_down[i], h, w)
                h, w = h // 2, w // 2
            elif i < 6:
                if i == 3:
                    deep = x.transpose(1, 2).reshape(b, -1, h, w)
                    x = self.ccb(deep).flatten(2).transpose(1, 2)
                j = i - 3
                x = self.reduce[j](torch.cat((self.up[j](x, h, w), skips.pop()), -1))
                if cache is not None:
                    cache = self.resize_cache(cache, self.cache_up[j], h, w)
                    if j == 2:
                        cache = self.cache_proj(cache)
                h, w = h * 2, w * 2
        return self.srb(x.transpose(1, 2).reshape(b, -1, h, w))[:, :, :height, :width]
