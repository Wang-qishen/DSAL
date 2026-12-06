"""Train the DSAL visuomotor policy on four jointly indexed LIBERO suites."""
import argparse
import copy
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoint import save_checkpoint
from .data import Demonstrations, ShuffleBatches
from .model import CAPACITIES, DSALPolicy


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--capacity", choices=CAPACITIES, default="24M")
    ap.add_argument("--demos", type=int, choices=(5, 10, 20, 30, 50), default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stream-images", action="store_true",
                    help="Read images from Zarr on demand to reduce RAM")
    args = ap.parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        ap.error("Epoch and batch counts must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    policy = DSALPolicy(args.capacity)
    data = Demonstrations(args.data, args.demos, cache_images=not args.stream_images)
    data.fit_normalization(policy)
    device = torch.device(args.device)
    policy.to(device)
    averaged = copy.deepcopy(policy).eval().requires_grad_(False)
    batches = ShuffleBatches(len(data), args.batch_size)
    loader = DataLoader(data, batch_sampler=batches, pin_memory=device.type == "cuda")
    if not len(loader):
        raise ValueError("Fewer training windows than one batch")
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4, betas=(.95, .999),
                                  eps=1e-8, weight_decay=1e-6)
    total_steps = args.epochs * len(loader)

    def multiplier(step):
        if step < 500:
            return step / 500.
        progress = (step - 500) / max(1, total_steps - 500)
        return max(0., .5 * (1. + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    queries = torch.Generator(device=device).manual_seed(args.seed + 1001)
    noise = torch.Generator(device=device).manual_seed(args.seed + 3001)
    step = 0
    save_at = {1, 2, 4, 6, 8, *range(10, args.epochs + 1, 10), args.epochs}
    for epoch in range(1, args.epochs + 1):
        total = torch.zeros((), device=device)
        for batch in loader:
            tensors = [x.to(device, non_blocking=True) for x in batch]
            loss = policy.loss(*tensors, queries, noise)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
            age = max(0, step - 1)
            decay = min(.9999, 1. - (1. + age) ** -.75)
            with torch.no_grad():
                for ema, trained in zip(averaged.parameters(), policy.parameters()):
                    ema.mul_(decay).add_(trained, alpha=1. - decay)
            total += loss.detach()
            step += 1
        print(f"Epoch {epoch}/{args.epochs}  mean loss {total.item()/len(loader):.6f}", flush=True)
        if epoch in save_at:
            save_checkpoint(args.output / f"epoch-{epoch:03d}.pt", averaged, args.capacity,
                            data, epoch, args.seed, args.demos)


if __name__ == "__main__":
    main()
