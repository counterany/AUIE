from torch import nn

from .attention import ECAAttention1, My_Skff, Spatial_Attention


class Init_Fcache(nn.Module):
    def __init__(self, dim=48, d_state=16):
        super(Init_Fcache, self).__init__()

        self.route = nn.Sequential(
            nn.Linear(dim, dim // 3),
            nn.GELU(),
            nn.Linear(dim // 3, d_state),
            nn.GELU(),
        )
        self.SAM = Spatial_Attention()
        self.CAM = ECAAttention1()
        self.skff = My_Skff(d_state, d_state)

        self.conv = nn.Sequential(nn.Conv2d(d_state, 2 * d_state, 3, 1, 1),
                                  nn.ReLU(),
                                  nn.Conv2d(2 * d_state, 4 * d_state, 3, 1, 1),
                                  nn.ReLU())
        self.r = d_state

    def forward(self, x, x_size=(256, 256)):
        B, L, C = x.shape
        x_out = self.route(x)
        x_out = x_out.permute(0, 2, 1)
        x_input = x_out.view(B, self.r, *x_size)
        sam_out = self.SAM(x_input) * x_input
        cam_out = self.CAM(x_input) * x_input

        out_put = self.skff(sam_out, cam_out)
        P_out = self.conv(out_put).view(B, 4 * self.r, L)

        return P_out


class InterFusion(nn.Module):
    def __init__(self, d_state, in_channel=4):
        super(InterFusion, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_channel, in_channel, 1, 1, 0))
        self.Linear1 = nn.Sequential(
            nn.Linear(d_state, d_state)
        )
        self.Linear2 = nn.Sequential(
            nn.Linear(d_state, d_state)
        )
        self.Linear3 = nn.Sequential(
            nn.Linear(d_state, d_state),
            nn.ReLU()
        )

    def forward(self, cache, current):
        """Eqs. 7-10. Keep parameter names compatible with earlier weights."""
        aligned = self.conv1(cache) + current
        scale = self.Linear1(aligned)
        shift = self.Linear2(aligned)
        modulated = shift + scale * current
        return modulated * self.Linear3(modulated)


def update_cache(previous, current, alpha=0.8):
    """Eq. 6. The four directional projections share one update cue."""
    return alpha * previous + (1 - alpha) * current.mean(dim=1, keepdim=True)
