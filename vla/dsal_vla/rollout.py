"""Run a DSAL policy server in the LIBERO simulator."""

import argparse
import collections
import random
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .reference import ReferenceState

LIMITS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


def episode(env, initial_state, prompt, client, max_steps):
    from openpi_client import image_tools

    env.reset()
    obs = env.set_init_state(initial_state)
    for _ in range(10):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

    pending = collections.deque()
    reference = ReferenceState()
    for _ in range(max_steps):
        state = np.concatenate(
            (
                obs["robot0_eef_pos"],
                Rotation.from_quat(obs["robot0_eef_quat"]).as_rotvec(),
                obs["robot0_gripper_qpos"],
            )
        )
        ref_fields = reference.observe(state)
        if not pending:
            request = {"observation/state": state, "prompt": str(prompt), **ref_fields}
            for camera, key in (
                ("agentview_image", "observation/image"),
                ("robot0_eye_in_hand_image", "observation/wrist_image"),
            ):
                img = np.ascontiguousarray(obs[camera][::-1, ::-1])
                request[key] = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(img, 224, 224)
                )
            chunk = np.asarray(client.infer(request)["actions"])
            if chunk.shape != (8, 7) or not np.isfinite(chunk).all():
                raise ValueError(
                    "Expected eight finite virtual pose and gripper targets"
                )
            pending.extend(chunk)
        target = pending.popleft()
        obs, _, done, _ = env.step(reference.command(target, state).tolist())
        reference.commit_executed(target)
        if done:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=tuple(LIMITS), required=True)
    parser.add_argument(
        "--task", type=int, default=0, help="One task index in the selected simulator."
    )
    parser.add_argument("--initial-state", type=int, default=0)
    parser.add_argument(
        "--plus",
        action="store_true",
        help="Use the instruction encoded in the LIBERO-Plus BDDL.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    random.seed(args.seed)
    np.random.seed(args.seed)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    if not 0 <= args.task < suite.n_tasks:
        parser.error("Task index outside the selected suite")
    task = suite.get_task(args.task)
    states = suite.get_task_init_states(args.task)
    if not 0 <= args.initial_state < len(states):
        parser.error("Initial state index outside the available range")
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    instruction = task.language
    if args.plus:
        # The simulator interprets view suffixes but the instruction lives in the base BDDL.
        physical = (
            bddl.with_name(bddl.name.split("_view_")[0] + ".bddl")
            if "_view_" in bddl.name
            else bddl
        )
        specification = re.sub(r";[^\n]*", "", physical.read_text())
        instructions = re.findall(
            r"\(\s*:language\s+([^()]*)\)", specification, flags=re.I
        )
        if len(instructions) != 1:
            raise ValueError(
                f"Expected one LIBERO-Plus language instruction in {physical}"
            )
        instruction = " ".join(instructions[0].split())
    client = WebsocketClientPolicy(args.host, args.port)
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl), camera_heights=256, camera_widths=256
    )
    try:
        env.seed(args.seed)
        success = episode(
            env, states[args.initial_state], instruction, client, LIMITS[args.suite]
        )
        print(
            f"{args.suite} / {instruction} / initial state {args.initial_state}: success={success}"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
