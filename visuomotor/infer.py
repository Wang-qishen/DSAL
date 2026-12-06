"""Run a checkpoint on a single LIBERO or LIBERO-Plus simulation task."""
import argparse
from collections import deque
from pathlib import Path
import random
import re

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .checkpoint import load_checkpoint
from .model import HISTORY
from .pose import (POSE_REF, align_quat, gripper_qpos_to_state, image_to_nchw_uint8,
                   live_pose, track_action)


STEP_LIMITS = {"libero_spatial": 220, "libero_object": 280,
               "libero_goal": 300, "libero_10": 520}


def instruction_key(value):
    return re.sub(r"[^a-z0-9 ]", "", " ".join(value.lower().split()))


def embedding_for(task, metadata, bddl, plus):
    name = task.name
    language = getattr(task, "language", "")
    if plus:
        # View variants may share a physical BDDL file. Its language field
        # holds the instruction independently of the generated instance name.
        filename = bddl.name.split("_view_")[0] + ".bddl" if "_view_" in bddl.name else bddl.name
        content = re.sub(r";[^\n]*", "", bddl.with_name(filename).read_text())
        match = re.search(r"\(\s*:language\s+([^()]*)\)", content, re.I)
        language = match.group(1) if match else ""
        bases = [n for n in metadata["task_names"] if name == n or name.startswith(n + "_")]
        if bases:
            name = max(bases, key=len)
    for query, key in ((language, "task_instructions"), (name, "task_names")):
        normalized = [instruction_key(v) for v in metadata[key]]
        if query and instruction_key(query) in normalized:
            return metadata["task_embeddings"][normalized.index(instruction_key(query))]
    raise ValueError(f"No training instruction matches {task.name!r}")


def observe(raw, previous_quat):
    q = align_quat(raw["robot0_eef_quat"], previous_quat)
    grip = gripper_qpos_to_state(raw["robot0_gripper_qpos"])
    state = np.r_[raw["robot0_eef_pos"], q, grip].astype(np.float32)
    return image_to_nchw_uint8(raw["agentview_image"]), state, q


@torch.inference_mode()
def rollout(policy, env, initial_state, embedding, device, limit):
    env.reset()
    raw = env.set_init_state(initial_state)
    rest = np.array([0., 0., 0., 0., 0., 0., -1.], dtype=np.float32)
    for _ in range(10):
        raw, _, _, _ = env.step(rest)
    image, state, q = observe(raw, None)
    images = deque([image] * HISTORY, maxlen=HISTORY)
    states = deque([state] * HISTORY, maxlen=HISTORY)
    embeddings = embedding.to(device).view(1, 1, -1).expand(1, HISTORY, -1)
    previous = None
    steps = 0
    while steps < limit:
        rgb = torch.from_numpy(np.stack(images))[None].to(device)
        proprio = torch.from_numpy(np.stack(states))[None].to(device)
        targets = policy.predict(rgb, proprio, embeddings, previous)
        if not torch.isfinite(targets).all():
            raise FloatingPointError("Nonfinite DSAL targets")
        previous = targets[:, -1]
        for target in targets[0].cpu().numpy():
            pos, rot = live_pose(raw)
            grip = 1. if target[6] >= -.8 else -1.
            cmd = track_action(target[:3], Rotation.from_rotvec(target[3:6]) * POSE_REF,
                               pos, rot, grip)
            raw, _, done, _ = env.step(cmd)
            steps += 1
            if not np.isfinite(raw["robot0_eef_quat"]).all():
                return False, steps
            success = bool(env.check_success())
            if success or done or steps >= limit:
                return success, steps
            image, state, q = observe(raw, q)
            images.append(image)
            states.append(state)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--suite", choices=STEP_LIMITS, default="libero_spatial")
    ap.add_argument("--task", type=int, default=0, help="Zero-based task index in this suite")
    ap.add_argument("--initial-state", type=int, default=0, help="Zero-based fixed initial state")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--plus", action="store_true", help="Use the LIBERO-Plus task naming convention")
    ap.add_argument("--max-steps", type=int, help="Override the suite control-step limit")
    args = ap.parse_args()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.suite]()
    if (suite.n_tasks > 10) != args.plus:
        ap.error("Activate the simulator matching --plus (or standard LIBERO without --plus)")
    if not 0 <= args.task < suite.n_tasks:
        ap.error(f"Task index outside [0, {suite.n_tasks - 1}]")
    task = suite.get_task(args.task)
    initial = suite.get_task_init_states(args.task)
    if not 0 <= args.initial_state < len(initial):
        ap.error(f"Initial-state index outside [0, {len(initial)-1}]")
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    policy, metadata = load_checkpoint(args.checkpoint, args.device)
    emb = embedding_for(task, metadata, bddl, args.plus)
    seed = (10000 + list(STEP_LIMITS).index(args.suite) * 100000 if args.plus else 123) + args.task
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    limit = STEP_LIMITS[args.suite] if args.max_steps is None else args.max_steps
    if limit <= 0:
        ap.error("The control-step limit must be positive")
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=128, camera_widths=128)
    try:
        success, steps = rollout(policy, env, initial[args.initial_state], emb, args.device, limit)
        print(f"{task.name}  success={success}  control_steps={steps}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
