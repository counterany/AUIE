"""Check the CUDA model without downloading any weights."""
import torch

from models import AUIE


def main():
    model = AUIE().cuda()
    print("Parameters", sum(p.numel() for p in model.parameters()))
    x = torch.rand(2, 3, 63, 79, device="cuda")
    y = model(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    with torch.no_grad():
        x = torch.rand(1, 3, 256, 256, device="cuda")
        y = model(x)
        assert y.shape == x.shape and torch.isfinite(y).all()
        features = torch.randn(1, 384, 8, 8, device="cuda")
        means = features.mean((2, 3), keepdim=True)
        k = model.ccb.reference(means).mean(1, keepdim=True)
        torch.testing.assert_close(model.ccb(features), features + model.ccb.spatial(features) * (k - means))
    print("Shape, gradient and CCB checks passed")


if __name__ == "__main__":
    main()
