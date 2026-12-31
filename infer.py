"""Enhance a directory of RGB images, optionally scoring paired references."""
import argparse
from pathlib import Path

import torch
from torchvision.transforms.functional import to_pil_image

from data.images import normalize, read_bgr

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

    count = 0
    for path in sorted(args.images.iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
            continue
        raw = normalize(read_bgr(path, args.size)).unsqueeze(0).cuda()
        # Run the network in BGR, then score in RGB before PNG quantization.
        pred = model(raw).flip(1).clamp(0, 1)
        pixels = (pred[0] * 255).round().byte().cpu()
        to_pil_image(pixels).save(args.output / (path.name + ".png"))
        count += 1
        if args.ref:
            ref = read_bgr(args.ref / path.name, args.size).flip(0).unsqueeze(0).cuda() / 255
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
