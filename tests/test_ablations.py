import unittest

import torch

from configs import PRESETS, resolve
from models import AUIE
from models.cache import update_cache
from models.scan import merge_paths, scan_paths


class Ablations(unittest.TestCase):
    def test_scan(self):
        x = torch.arange(6).reshape(1, 1, 2, 3)
        self.assertEqual(scan_paths(x, True)[0, 0, 0].tolist(), [0, 1, 2, 5, 4, 3])
        for snake in (True, False):
            restored = merge_paths(scan_paths(x, snake), 2, 3, snake)
            torch.testing.assert_close(restored.permute(0, 3, 1, 2), 4 * x)

    def test_momentum(self):
        current = torch.arange(4.).view(1, 4, 1, 1)
        previous = torch.ones_like(current)
        torch.testing.assert_close(update_cache(previous, current), previous * 2.0)

    def test_variants(self):
        for name in PRESETS:
            with self.subTest(name=name):
                options, _ = resolve(name)
                model = AUIE(**options).cuda()
                x = torch.rand(1, 3, 31, 47, device="cuda")
                y = model(x)
                self.assertEqual(y.shape, x.shape)
                y.mean().backward()
                for key, parameter in model.named_parameters():
                    if not parameter.requires_grad:
                        continue
                    self.assertIsNotNone(parameter.grad, key)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), key)
