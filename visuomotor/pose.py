"""LIBERO pose frames and camera conversion for the DSAL controller."""
from typing import Optional

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

CANONICAL_QUAT = [0.99959104, -0.00150985, -0.02851977, 0.00144439]
POSE_REF = R.from_quat(CANONICAL_QUAT)
GRIPPER_MAX_WIDTH = 0.04
DELTA_POS_SCALE = 0.05
DELTA_ROT_SCALE = 0.5
TRACK_GAIN = 1.0


def gripper_qpos_to_state(qpos: np.ndarray) -> np.ndarray:
    """Finger joint positions -> opening scalar in [-1, +1]; +1 closed, -1 open.

    Accepts ``(T, F)`` or ``(F,)``. Uses mean |qpos| over the fingers, which is
    the per-finger opening for both the mirrored ``[+x, -x]`` layout LIBERO uses
    and the both-positive layout some dumps use.

    The sign matches the demo's gripper *command* channel (+1 close / -1 open) so
    state and action move together.
    """
    q = np.abs(np.asarray(qpos, dtype=np.float32))
    single = q.ndim == 1
    if single:
        q = q[None]
    width = q[:, :2].mean(axis=1) if q.shape[1] >= 2 else q[:, 0]
    normed = np.clip(width / GRIPPER_MAX_WIDTH, 0.0, 1.0)  # 0=closed, 1=open
    state = (1.0 - 2.0 * normed).astype(np.float32)
    return state[0] if single else state


def canonical_quat_sign(q: np.ndarray) -> np.ndarray:
    """Fix a single xyzw quaternion's sign by its largest-magnitude component.

    Stable for LIBERO, where ``w ≈ 0`` makes the usual ``w >= 0`` rule arbitrary.
    """
    q = np.asarray(q, dtype=np.float32).reshape(4).copy()
    if q[int(np.argmax(np.abs(q)))] < 0:
        q = -q
    return q


def align_quat(q_now: np.ndarray, q_prev: Optional[np.ndarray]) -> np.ndarray:
    """Put ``q_now`` in the same hemisphere as ``q_prev``.

    With no ``q_prev`` (episode start) fall back to :func:`canonical_quat_sign`,
    which is exactly what the converter does for each demo's first frame.
    """
    q = np.asarray(q_now, dtype=np.float32).reshape(4).copy()
    if q_prev is None:
        return canonical_quat_sign(q)
    if float(np.dot(q, np.asarray(q_prev, dtype=np.float32).reshape(4))) < 0.0:
        q = -q
    return q


def image_to_nchw_uint8(rgb_hwc: np.ndarray) -> np.ndarray:
    """Undo LIBERO's OpenGL vertical flip; ``(H, W, 3)`` -> ``(3, H, W)`` uint8."""
    return np.ascontiguousarray(np.moveaxis(rgb_hwc[::-1, :, :], -1, 0).astype(np.uint8))


def live_pose(raw_obs):
    return (np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64),
            R.from_quat(np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float64)))


def track_action(p_ref, R_ref, p_now, R_now, grip, gain=TRACK_GAIN):
    """One closed-loop OSC command that aims the end effector at (p_ref, R_ref)."""
    ep = np.asarray(p_ref, dtype=np.float64) - np.asarray(p_now, dtype=np.float64)
    er = (R_ref * R_now.inv()).as_rotvec()
    dpos = ep / DELTA_POS_SCALE * gain
    drot = er / DELTA_ROT_SCALE * gain
    return np.clip(np.concatenate([dpos, drot, [grip]]), -1.0, 1.0).astype(np.float32)


def _quat_mul(q, r):
    """xyzw quaternion product q * r."""
    x1, y1, z1, w1 = q.unbind(-1)
    x2, y2, z2, w2 = r.unbind(-1)
    return torch.stack([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dim=-1)


def pose_signal_torch(agent_pos: torch.Tensor) -> torch.Tensor:
    """(..., 8) agent_pos -> (..., 6) pose signal, in the reference orientation frame."""
    pos, quat = agent_pos[..., :3], agent_pos[..., 3:7]
    quat = quat / quat.norm(dim=-1, keepdim=True)
    ref = torch.tensor(CANONICAL_QUAT, dtype=quat.dtype, device=quat.device)
    ref_inv = ref * torch.tensor([-1, -1, -1, 1], dtype=quat.dtype, device=quat.device)
    rel = _quat_mul(quat, ref_inv.expand_as(quat))
    rel = torch.where(rel[..., 3:4] < 0, -rel, rel)
    v, w = rel[..., :3], rel[..., 3:4]
    n = v.norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(n, w)
    # angle / n -> 2 / w as n -> 0
    k = torch.where(n > 1e-8, angle / n.clamp_min(1e-12), 2.0 / w)
    return torch.cat([pos, v * k], dim=-1)
