"""Prepare DSAL visuomotor training examples from the four official LIBERO suites."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import h5py
import numpy as np
import zarr
from numcodecs import Blosc
from scipy.spatial.transform import Rotation

from visuomotor.pose import (
    DELTA_POS_SCALE,
    DELTA_ROT_SCALE,
    POSE_REF,
    align_quat,
    gripper_qpos_to_state,
    image_to_nchw_uint8,
)

SUITES = ("libero_object", "libero_spatial", "libero_goal", "libero_10")
CLIP = "openai/clip-vit-base-patch32"
CLIP_REVISION = "aa8b329a670ccfc2a5170d7391ac3fca2e88595f"  # safetensors
IMAGE_SIZE = 128


def position_and_quaternion(obs):
    if "ee_pos" in obs and "ee_ori" in obs:
        pos, ori = obs["ee_pos"][:], obs["ee_ori"][:]
    elif "robot0_eef_pos" in obs and "robot0_eef_quat" in obs:
        pos, ori = obs["robot0_eef_pos"][:], obs["robot0_eef_quat"][:]
    else:
        pose = obs["ee_states"][:].astype(np.float32)
        pos, ori = pose[:, :3], pose[:, 3:]
    quat = Rotation.from_rotvec(ori).as_quat() if ori.shape[1] == 3 else ori
    quat = np.asarray(quat, dtype=np.float32).copy()
    prev = None
    for i, q in enumerate(quat):
        quat[i] = prev = align_quat(q, prev)
    return pos.astype(np.float32), quat


def camera(obs, keys):
    key = next((name for name in keys if name in obs), None)
    if key is None:
        raise KeyError(f"Missing RGB observation. Expected one of {keys}.")
    rgb = obs[key][:]
    if rgb.shape[1:3] != (IMAGE_SIZE, IMAGE_SIZE):
        rgb = [
            cv2.resize(f, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
            for f in rgb
        ]
    return np.stack([image_to_nchw_uint8(f) for f in rgb])


def virtual_targets(state, actions):
    """Pose row t contains the target of the OSC command at t-1, within one demo."""
    if actions.shape != (len(state), 7) or not len(state):
        raise ValueError(
            f"Expected one nonempty episode of seven-dimensional actions: {actions.shape}"
        )
    cmd = np.asarray(actions, dtype=np.float32).astype(np.float64)
    pos = state[:, :3].astype(np.float64)
    rotation = Rotation.from_quat(state[:, 3:7])
    increments = np.clip(cmd[:, :6], -1, 1)
    targets = np.empty((len(state), 7), dtype=np.float32)
    targets[0, :3] = pos[0]
    targets[0, 3:6] = (rotation[0] * POSE_REF.inv()).as_rotvec()
    targets[1:, :3] = (pos + increments[:, :3] * DELTA_POS_SCALE)[:-1]
    target_rot = Rotation.from_rotvec(DELTA_ROT_SCALE * increments[:, 3:]) * rotation
    targets[1:, 3:6] = (target_rot * POSE_REF.inv()).as_rotvec()[:-1]

    command = np.where(cmd[:, 6] < 0, -1.0, 1.0)
    targets[:, 6] = command
    for i in np.flatnonzero(np.diff(command)) + 1:
        length = min(5, len(command) - i)
        targets[i : i + length, 6] = (
            command[i - 1]
            + (command[i] - command[i - 1]) * np.arange(1, length + 1) / 5
        )
    targets[0, 6] = -1
    return targets


def encode_by_suite(instructions, counts, clip_path, device):
    import torch
    from transformers import AutoTokenizer, CLIPTextModelWithProjection

    source = clip_path or CLIP
    kwargs = {} if clip_path else {"revision": CLIP_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    model = (
        CLIPTextModelWithProjection.from_pretrained(
            source, use_safetensors=True, **kwargs
        )
        .to(device)
        .eval()
    )
    embeddings = []
    start = 0
    with torch.inference_mode():
        for count in counts:
            batch = tokenizer(
                instructions[start : start + count],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            ).to(device)
            emb = model(**batch).text_embeds.float().cpu().numpy()
            embeddings.append(
                emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-8)
            )
            start += count
    return np.concatenate(embeddings)


def prepare(raw_root, output, demos_per_task=50, clip_path=None, device="cpu"):
    if demos_per_task < 1:
        raise ValueError("--demos-per-task must be positive")
    suites = [sorted((raw_root / name).glob("*.hdf5")) for name in SUITES]
    for suite, files in zip(SUITES, suites):
        if len(files) != 10:
            raise ValueError(
                f"{suite}: expected 10 task HDF5 files, found {len(files)}"
            )
    if os.path.lexists(output):
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    names, instructions, ends = [], [], []
    with TemporaryDirectory(prefix=".dsal-data-", dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        root = zarr.open_group(str(stage), mode="w")
        data, meta = root.create_group("data"), root.create_group("meta")
        for cam in ("head_camera", "wrist_camera"):
            shape = (3, IMAGE_SIZE, IMAGE_SIZE)
            data.create_dataset(
                cam,
                shape=(0, *shape),
                chunks=(32, *shape),
                dtype="u1",
                compressor=Blosc(cname="lz4", clevel=3, shuffle=Blosc.BITSHUFFLE),
            )
        for key, width in (("state", 8), ("action", 7)):
            data.create_dataset(key, shape=(0, width), chunks=(4096, width), dtype="f4")
        data.create_dataset("task_id", shape=(0,), chunks=(4096,), dtype="i8")
        total = 0
        for files in suites:
            for path in files:
                task_id = len(names)
                names.append(path.stem.removesuffix("_demo"))
                with h5py.File(path, "r") as f:
                    dataset = f["data"]
                    info = json.loads(dataset.attrs["problem_info"])
                    instructions.append(str(info["language_instruction"]).strip())
                    demos = sorted(dataset, key=lambda key: int(key.split("_")[-1]))
                    if len(demos) < demos_per_task:
                        raise ValueError(
                            f"{path.name} contains only {len(demos)} demonstrations"
                        )
                    for key in demos[:demos_per_task]:
                        demo = dataset[key]
                        obs = demo["obs"]
                        pos, quat = position_and_quaternion(obs)
                        grip_key = (
                            "gripper_states"
                            if "gripper_states" in obs
                            else "robot0_gripper_qpos"
                        )
                        fingers = obs[grip_key][:].reshape(len(pos), -1)
                        state = np.column_stack(
                            (pos, quat, gripper_qpos_to_state(fingers))
                        ).astype(np.float32)
                        arrays = {
                            "state": state,
                            "action": virtual_targets(state, demo["actions"][:]),
                            "head_camera": camera(
                                obs, ("agentview_rgb", "agentview_image")
                            ),
                            "wrist_camera": camera(
                                obs, ("eye_in_hand_rgb", "robot0_eye_in_hand_image")
                            ),
                            "task_id": np.full(len(state), task_id, dtype=np.int64),
                        }
                        for name, rows in arrays.items():
                            if len(rows) != len(state):
                                raise ValueError(
                                    f"{path.name}/{key}: inconsistent length for {name}"
                                )
                            data[name].append(rows)
                        total += len(state)
                        ends.append(total)
                print(f"Prepared task {task_id + 1}/40: {names[-1]}", flush=True)
        emb = encode_by_suite(instructions, [len(f) for f in suites], clip_path, device)
        if emb.shape != (len(names), 512):
            raise ValueError(f"Expected CLIP embeddings of width 512, got {emb.shape}")
        meta.create_dataset("task_emb", data=emb.astype(np.float32))
        meta.create_dataset("episode_ends", data=np.asarray(ends, dtype=np.int64))
        root.attrs.update(
            {
                "suite": "libero_4suite",
                "source_suites": list(SUITES),
                "task_names": names,
                "task_instructions": instructions,
                "text_model": CLIP,
                "text_embed_dim": 512,
                "action_dim": 7,
                "state_dim": 8,
                "image_size": IMAGE_SIZE,
                "grip_ramp": 5,
                "has_wrist_camera": True,
            }
        )
        stage.rename(output)
    print(f"Saved {len(ends)} episodes ({total} timesteps) to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        required=True,
        type=Path,
        help="Parent of the four suite directories",
    )
    parser.add_argument("--output", required=True, type=Path, help="New Zarr directory")
    parser.add_argument("--demos-per-task", type=int, default=50)
    parser.add_argument(
        "--clip-path",
        type=Path,
        help="Use a local CLIP snapshot with safetensors weights",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    prepare(
        args.raw_root, args.output, args.demos_per_task, args.clip_path, args.device
    )
