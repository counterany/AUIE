from torch import nn

from .ss2d import S2CSS2D


class VSSB(nn.Module):
    def __init__(self, channels, state_size, scan, cache, first):
        super().__init__()
        self.ln1 = nn.LayerNorm(channels, eps=1e-6)
        self.ssm1 = S2CSS2D(channels, state_size, scan, cache, first)
        self.skip_scale = nn.Parameter(self.ln1.weight.detach().clone())

    def forward(self, tokens, size, cache):
        x = self.ln1(tokens.unflatten(1, size))
        y, cache = self.ssm1(x, cache)
        return (y + x * self.skip_scale).flatten(1, 2), cache
