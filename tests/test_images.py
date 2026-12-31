import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from data.images import normalize, read_bgr


class ImageProtocol(unittest.TestCase):
    def test_bgr_area_and_global_range(self):
        pixels = np.arange(48, dtype=np.uint8).reshape(4, 4, 3) + 30
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sample.png"
            self.assertTrue(cv2.imwrite(str(path), pixels))
            image = read_bgr(path, 2)
        expected = cv2.resize(pixels, (2, 2), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(expected).permute(2, 0, 1).float()
        torch.testing.assert_close(image, tensor)
        torch.testing.assert_close(normalize(image), (tensor - tensor.min()) / (tensor.max() - tensor.min()))

    def test_constant_input(self):
        x = torch.full((3, 8, 8), 90.0)
        torch.testing.assert_close(normalize(x), torch.zeros_like(x))
