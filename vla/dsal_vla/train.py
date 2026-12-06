"""Fine-tune a DSAL π₀.₅ policy on the four LIBERO suites."""

import argparse
import dataclasses
import json
import os
from pathlib import Path
import runpy

from .config import BASE_PARAMS, REPO_ID, VARIANTS, configuration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", choices=VARIANTS, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-params", default=BASE_PARAMS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    repo = Path(os.environ["OPENPI_ROOT"]).resolve()
    dataset = Path(os.environ["HF_LEROBOT_HOME"]) / REPO_ID
    meta = json.loads((dataset / "meta/info.json").read_text())
    if (meta["total_episodes"], meta["total_frames"]) != (1693, 273465):
        raise ValueError(
            "Training requires the four-suite LIBERO dataset (1693 episodes, 273465 frames)."
        )
    for path in (
        args.assets / "targets.npz",
        args.assets / REPO_ID / "norm_stats.json",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Run dsal_vla.prepare first: {path}")
    cfg = configuration(
        args.head,
        args.assets,
        output=args.output.resolve(),
        base_params=args.base_params,
    )
    trainer = runpy.run_path(str(repo / "scripts/train.py"))
    trainer["main"](dataclasses.replace(cfg, resume=args.resume))


if __name__ == "__main__":
    main()
