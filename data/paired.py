import random

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


class Pairs(Dataset):
    def __init__(self, root):
        self.files = sorted(p for p in (root / "raw").iterdir()
                            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
        self.refs = root / "ref"
        if not self.files or any(not (self.refs / p.name).is_file() for p in self.files):
            raise ValueError("Expected nonempty raw/ and matching filenames in ref/")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        images = [Image.open(p).convert("RGB") for p in (path, self.refs / path.name)]
        if images[0].size != images[1].size:
            raise ValueError(f"Different image sizes for {path.name}")
        pair = torch.stack([to_tensor(im) for im in images])
        h, w = pair.shape[-2:]
        pair = F.pad(pair, (0, max(0, 256-w), 0, max(0, 256-h)), mode="replicate")
        y = random.randint(0, max(0, h-256))
        x = random.randint(0, max(0, w-256))
        pair = pair[:, :, y:y+256, x:x+256]
        if random.random() < 0.5:
            pair = pair.flip(-1)
        return pair.rot90(random.randrange(4), (-2, -1)).unbind()
