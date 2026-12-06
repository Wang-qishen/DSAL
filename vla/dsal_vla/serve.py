"""Serve one DSAL checkpoint with its saved LIBERO normalization."""

import argparse
from pathlib import Path

import jax.numpy as jnp
from openpi.models import model
from openpi.policies import policy
from openpi.serving.websocket_policy_server import WebsocketPolicyServer

from .config import REPO_ID, VARIANTS, configuration
from .data import Normalize, Unnormalize


def load_policy(checkpoint, head):
    checkpoint = Path(checkpoint).resolve()
    assets = checkpoint / "assets"
    for path in (checkpoint / "params", assets / REPO_ID / "norm_stats.json"):
        if not path.exists():
            raise FileNotFoundError(f"Incomplete checkpoint: {path}")
    cfg = configuration(head, assets)
    dataset = cfg.data.create(assets, cfg.model)
    weights = model.restore_params(checkpoint / "params", dtype=jnp.bfloat16)
    trained = cfg.model.load(weights)
    return policy.Policy(
        trained,
        transforms=[
            *dataset.data_transforms.inputs,
            Normalize(dataset.norm_stats),
            *dataset.model_transforms.inputs,
        ],
        output_transforms=[
            *dataset.model_transforms.outputs,
            Unnormalize(dataset.norm_stats),
            *dataset.data_transforms.outputs,
        ],
        metadata={"action_horizon": 8, "action_space": "virtual_target"},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", choices=VARIANTS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    trained = load_policy(args.checkpoint, args.head)
    WebsocketPolicyServer(
        trained, host=args.host, port=args.port, metadata=trained.metadata
    ).serve_forever()


if __name__ == "__main__":
    main()
