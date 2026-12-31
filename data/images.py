"""Image conventions used by the UIEB checkpoint."""
import cv2
import torch


def read_bgr(path, size=None):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    if size is not None:
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(image).permute(2, 0, 1).float()


def normalize(image):
    lo, hi = torch.aminmax(image)
    return (image - lo) / (hi - lo).clamp_min(1e-8)
