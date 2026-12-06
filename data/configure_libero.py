"""Write LIBERO's path configuration before the simulator's first import."""

import argparse
from pathlib import Path

import yaml


def configure(checkout, datasets, config_dir):
    root = checkout.resolve() / "libero/libero"
    paths = {
        "benchmark_root": root,
        "bddl_files": root / "bddl_files",
        "init_states": root / "init_files",
        "assets": root / "assets",
        "datasets": datasets.resolve(),
    }
    for key, path in paths.items():
        if not path.is_dir():
            raise FileNotFoundError(f"Missing {key} directory: {path}")
    config = {key: str(path) for key, path in paths.items()}
    config_dir.mkdir(parents=True, exist_ok=True)
    target = config_dir / "config.yaml"
    if target.exists():
        if yaml.safe_load(target.read_text()) == config:
            return target
        raise FileExistsError(
            f"A different LIBERO configuration exists at {target}; choose a new --config-dir"
        )
    with target.open("x") as file:
        yaml.safe_dump(config, file)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    args = parser.parse_args()
    print(configure(args.checkout, args.datasets, args.config_dir))
