"""Train one named experiment on paired RGB images."""
import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from configs import PRESETS, resolve
from data import Pairs
from engine.training import train_epoch
from losses import Objective
from models import AUIE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--experiment", choices=PRESETS, default="full")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    options, loss_mode = resolve(args.experiment)
    args.out = args.out / args.experiment
    args.out.mkdir(exist_ok=False, parents=True)
    loader = DataLoader(Pairs(args.data), batch_size=args.batch_size,
                        shuffle=True, num_workers=args.workers)
    model = AUIE(**options).cuda()
    metadata = dict(model=options, loss=loss_mode, seed=args.seed, epochs=args.epochs,
                    batch_size=args.batch_size, params=sum(p.numel() for p in model.parameters()))
    (args.out / "config.json").write_text(json.dumps(metadata, indent=2))
    network = torch.nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    objective = Objective(loss_mode).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-6)
    for epoch in range(args.epochs):
        loss = train_epoch(network, loader, objective, optimizer)
        print(f"Epoch {epoch+1}  loss {loss:.6f}", flush=True)
        with (args.out / "history.jsonl").open("a") as log:
            log.write(json.dumps(dict(epoch=epoch+1, loss=loss, lr=schedule.get_last_lr()[0])) + "\n")
        schedule.step()
        torch.save(dict(config=metadata, state_dict=model.state_dict()), args.out / "latest.pt")


if __name__ == "__main__":
    main()
