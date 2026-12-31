"""Enhance a directory of RGB images, optionally scoring paired references."""
import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor, to_pil_image

from models import AUIE


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ref", type=Path)
    parser.add_argument("--size", type=int, help="Resize both images to a square before evaluation")
    args = parser.parse_args()
    if args.output.resolve() in {p.resolve() for p in (args.images, args.ref) if p}:
        parser.error("Use a separate output directory")
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = AUIE(**checkpoint.get("config", {}).get("model", {}))
    model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
    model.cuda().eval()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.ref:
        from engine.evaluation import PairedMetrics
        metrics = PairedMetrics()
        scores = []

    def read(path):
        image = Image.open(path).convert("RGB")
        if args.size:
            image = image.resize((args.size, args.size), Image.Resampling.BICUBIC)
        return to_tensor(image).unsqueeze(0).cuda()

    count = 0
    for path in sorted(args.images.iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
            continue
        pred = model(read(path)).clamp(0, 1)
        pred = (pred * 255).round() / 255
        to_pil_image(pred[0].cpu()).save(args.output / (path.name + ".png"))
        count += 1
        if args.ref:
            ref = read(args.ref / path.name)
            if pred.shape != ref.shape:
                raise ValueError(f"Reference size mismatch for {path.name}")
            scores.append(metrics(pred, ref))
    if not count:
        parser.error("No images found")
    print(f"Saved {count} images")
    if args.ref:
        print("Mean PSNR, SSIM, LPIPS:", torch.stack(scores).mean(0).tolist())


if __name__ == "__main__":
    main()
