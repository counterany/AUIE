import torch


def train_epoch(network, loader, objective, optimizer):
    network.train()
    total = 0
    for raw, ref in loader:
        raw, ref = raw.cuda(), ref.cuda()
        optimizer.zero_grad(set_to_none=True)
        loss = objective(network(raw), ref, raw)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(raw)
    return total / len(loader.dataset)
