import math

import torch
from torch import nn
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

from .cache import Init_Fcache, InterFusion, update_cache
from .initialization import mamba_init
from .scan import merge_paths, scan_paths


class S2CSS2D(nn.Module):
    """Spatially continuous and state-cached selective scan."""

    def __init__(self, channels, state_size, scan, cache, first):
        super().__init__()
        inner = channels * 2
        rank = math.ceil(channels / 16)
        self.snake = scan == "snake"
        self.mode = cache
        self.in_proj = nn.Linear(channels, inner * 2, bias=False)
        self.act = nn.SiLU()
        self.DWconv2d = nn.Conv2d(inner, inner, 3, padding=1, groups=inner)
        self.A_logs, self.Ds, self.dt_projs_weight, self.dt_projs_bias = (
            mamba_init.A_D_dt_init(state_size, rank, inner, 1., "random", 0.001, 0.1, 1e-4)
        )
        projections = [nn.Linear(inner, rank + 2 * state_size, bias=False) for _ in range(4)]
        self.x_proj_weight = nn.Parameter(torch.stack([p.weight for p in projections]))
        self.LN = nn.LayerNorm(inner)
        self.out_proj = nn.Linear(inner, channels, bias=False)
        if cache in ("ga", "full"):
            self.inter_Cache = InterFusion(state_size)
        if first and cache in ("mu", "full"):
            self.init_Cache = Init_Fcache(inner, state_size)

    def readout(self, features, current, cache):
        # Layout B x 4 x L x N. Only MU propagates state between blocks.
        if self.mode == "off":
            return current, None
        if self.mode == "ga":
            cue = current.mean(1, keepdim=True).expand_as(current)
            return self.inter_Cache(cue, current), None
        if cache is None:
            seed = self.init_Cache(features.reshape(features.size(0), -1, features.size(1)), features.shape[-2:])
            cache = seed.unflatten(1, (4, -1)).transpose(-1, -2)
        cache = update_cache(cache, current)
        if self.mode == "mu":
            return current + cache, cache
        return self.inter_Cache(cache, current), cache

    def forward(self, x, cache):
        x, gate = self.in_proj(x).chunk(2, dim=-1)
        features = self.act(self.DWconv2d(x.permute(0, 3, 1, 2).contiguous()))
        batch, inner, height, width = features.shape
        paths = scan_paths(features, self.snake)
        projected = torch.einsum("bkdl,kcd->bkcl", paths, self.x_proj_weight)
        rank, n = self.dt_projs_weight.size(-1), self.A_logs.size(-1)
        delta, B, C = projected.split((rank, n, n), dim=2)
        # Preserve the sequence layout used when training the UIEB checkpoint.
        C, cache = self.readout(features, C.reshape(batch, 4, -1, n), cache)
        delta = torch.einsum("bkrl,kdr->bkdl", delta, self.dt_projs_weight)
        y = selective_scan_fn(
            paths.flatten(1, 2).float(), delta.contiguous().flatten(1, 2).float(),
            -self.A_logs.float().exp(), B.float(), C.reshape(batch, 4, n, -1).float(),
            self.Ds.float(), delta_bias=self.dt_projs_bias.float().flatten(), delta_softplus=True,
        )
        merged = merge_paths(y.unflatten(1, (4, inner)), height, width, self.snake)
        return self.out_proj(self.LN(merged) * self.act(gate)), cache
