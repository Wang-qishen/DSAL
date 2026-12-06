"""Portable inference checkpoints, including normalization and task language."""
from pathlib import Path
import os
import tempfile

import torch

from .model import DSALPolicy


def save_checkpoint(path, model, capacity, dataset, epoch, seed, demos):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "dsal-visuomotor-1", "capacity": capacity, "epoch": epoch,
        "training_seed": seed, "demos_per_task": demos, "policy": model.state_dict(),
        "task_embeddings": torch.from_numpy(dataset.embeddings),
        "task_names": dataset.names, "task_instructions": dataset.instructions,
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = tmp.name
    try:
        torch.save(payload, name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "dsal-visuomotor-1":
        raise ValueError("Expected a DSAL visuomotor inference checkpoint")
    model = DSALPolicy(checkpoint["capacity"])
    model.load_state_dict(checkpoint.pop("policy"), strict=True)
    return model.to(device).eval(), checkpoint
