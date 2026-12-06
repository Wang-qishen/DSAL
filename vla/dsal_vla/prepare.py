"""Prepare the frame-aligned LIBERO virtual-target cache and normalization assets."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import tqdm

from openpi.shared import normalize
from .data import limits_stats, proprioception
from .pose import episode_targets, track_targets

REPO_ID = "physical-intelligence/libero"


def main():
    default_root = (
        Path(
            os.environ.get(
                "HF_LEROBOT_HOME", Path.home() / ".cache/huggingface/lerobot"
            )
        )
        / REPO_ID
    )
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset-root",
        type=Path,
        default=default_root,
        help="local copy of the LeRobot dataset (download it once, e.g. by running openpi's training)",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    cache_path = args.out_dir / "targets.npz"
    asset_dir = args.out_dir / REPO_ID
    if args.out_dir.exists() and (
        not args.out_dir.is_dir() or any(args.out_dir.iterdir())
    ):
        raise SystemExit("Choose an empty or new output directory for prepared assets.")
    info = json.loads((args.dataset_root / "meta/info.json").read_text())
    files = sorted(
        (args.dataset_root / "data").glob("chunk-*/episode_*.parquet"),
        key=lambda p: int(p.stem.split("_")[-1]),
    )
    if not files:
        raise SystemExit(f"no episodes under {args.dataset_root}/data")

    parts = {
        k: []
        for k in (
            "start",
            "actions",
            "proprio",
            "episode_index",
            "frame_index",
            "episode_end",
        )
    }
    rows, max_error = 0, 0.0
    for path in tqdm.tqdm(files, desc="episodes"):
        tab = pq.read_table(
            path, columns=["state", "actions", "episode_index", "frame_index"]
        )
        state = np.asarray(tab["state"].to_pylist(), np.float32)
        command = np.asarray(tab["actions"].to_pylist(), np.float32)
        ep, frame = (
            np.asarray(tab[k].to_pylist()) for k in ("episode_index", "frame_index")
        )
        if len(np.unique(ep)) != 1 or not np.array_equal(frame, np.arange(len(frame))):
            raise SystemExit(f"{path}: expected one episode with contiguous frames")
        start, target, grip = episode_targets(state, command)
        max_error = max(
            max_error,
            float(
                np.max(
                    np.abs(track_targets(target, state, grip) - np.clip(command, -1, 1))
                )
            ),
        )
        rows += len(state)
        values = (
            start,
            np.concatenate([target, grip[:, None]], -1),
            proprioception(state),
            ep,
            frame,
            np.full(len(state), rows),
        )
        for key, value in zip(parts, values, strict=True):
            parts[key].append(value)
    if (len(files), rows) != (info["total_episodes"], info["total_frames"]):
        raise ValueError("Episode or frame count disagrees with LeRobot metadata")
    if max_error > 1e-5:
        raise SystemExit(
            f"tracker does not reproduce the demonstrated commands (max error {max_error:.2e})"
        )
    arrays = {key: np.concatenate(value) for key, value in parts.items()}

    pose = np.concatenate([arrays["start"], arrays["actions"][:, :6]])
    pose_stat = limits_stats(pose)
    stats = {
        "initial_pose": pose_stat,
        "state": limits_stats(arrays["proprio"]),
        "actions": normalize.NormStats(
            mean=np.r_[pose_stat.mean, 0.0].astype(np.float32),
            std=np.r_[pose_stat.std, 1.0].astype(np.float32),
        ),
    }
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir.parent) as staging:
        bundle = Path(staging) / "assets"
        bundle.mkdir()
        np.savez(bundle / cache_path.name, **arrays)
        normalize.save(bundle / REPO_ID, stats)
        bundle.rename(args.out_dir)
    print(
        json.dumps(
            {
                "episodes": len(files),
                "frames": rows,
                "max_roundtrip_error": max_error,
                "cache": str(cache_path),
                "norm_stats": str(asset_dir / "norm_stats.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
