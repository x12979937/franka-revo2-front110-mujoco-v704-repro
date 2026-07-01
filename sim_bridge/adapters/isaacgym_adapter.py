"""IsaacGym-side bridge contract.

This file deliberately avoids importing IsaacGym so the package can be validated
on machines that only have MuJoCo installed.  The future IsaacGym runner should
fill tensors into the same keys returned here.
"""
from __future__ import annotations

import numpy as np

from sim_bridge.common.coordinates import quat_wxyz_to_xyzw


def isaac_quat_to_common_xyzw(quat, source_order: str = "xyzw") -> np.ndarray:
    q = np.asarray(quat, dtype=np.float32).reshape(4)
    if source_order == "xyzw":
        return q
    if source_order == "wxyz":
        return quat_wxyz_to_xyzw(q).astype(np.float32)
    raise ValueError(f"unsupported Isaac quaternion order: {source_order}")


def build_common_robot_state(q_arm7, q_hand_active6, v_arm7, v_hand_active6) -> dict:
    q_arm7 = np.asarray(q_arm7, dtype=np.float32).reshape(7)
    q_hand_active6 = np.asarray(q_hand_active6, dtype=np.float32).reshape(6)
    return {
        "q_arm7": q_arm7,
        "q_hand_active6": q_hand_active6,
        "q_common13": np.concatenate([q_arm7, q_hand_active6]).astype(np.float32),
        "v_arm7": np.asarray(v_arm7, dtype=np.float32).reshape(7),
        "v_hand_active6": np.asarray(v_hand_active6, dtype=np.float32).reshape(6),
    }


ISAACGYM_REQUIRED_EXPORT_KEYS = [
    "time",
    "obs_robot_q_common13",
    "obs_robot_qvel_common13",
    "obs_eef_pose_world_xyzw",
    "obs_object_pose_world_xyzw",
    "obs_object_vel_world",
    "action_joint_target_common13",
    "phase_id",
    "reward",
    "success",
]
