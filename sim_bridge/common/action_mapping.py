from __future__ import annotations

import numpy as np

from .conventions import (
    COMMON_ACTION_SIZE,
    FR3_JOINT_ORDER,
    MUJOCO_REVO2_JOINTS_11,
    REVO2_ACTIVE_JOINT_ORDER,
    REVO2_ACTIVE_TO_MUJOCO_11,
)


def mujoco_hand11_to_revo2_active(hand11) -> np.ndarray:
    h = np.asarray(hand11, dtype=np.float64).reshape(11)
    return np.array([
        0.5 * (h[1] + h[2] / 0.78),
        h[0],
        0.5 * (h[3] + h[4] / 0.92),
        0.5 * (h[5] + h[6] / 0.92),
        0.5 * (h[7] + h[8] / 0.92),
        0.5 * (h[9] + h[10] / 0.92),
    ], dtype=np.float64)


def revo2_active_to_mujoco_hand11(active6) -> np.ndarray:
    a = np.asarray(active6, dtype=np.float64).reshape(6)
    out = np.zeros(11, dtype=np.float64)
    active_by_name = dict(zip(REVO2_ACTIVE_JOINT_ORDER, a))
    for active_name, targets in REVO2_ACTIVE_TO_MUJOCO_11.items():
        value = active_by_name[active_name]
        for idx, scale in targets:
            out[idx] = value * scale
    return out


def mujoco_target18_to_common_action13(q_arm7, q_hand11) -> np.ndarray:
    arm = np.asarray(q_arm7, dtype=np.float64).reshape(7)
    hand = mujoco_hand11_to_revo2_active(q_hand11)
    out = np.concatenate([arm, hand]).astype(np.float32)
    if out.shape != (COMMON_ACTION_SIZE,):
        raise AssertionError(out.shape)
    return out


def common_action13_to_mujoco_target18(action13) -> np.ndarray:
    a = np.asarray(action13, dtype=np.float64).reshape(COMMON_ACTION_SIZE)
    return np.concatenate([a[:7], revo2_active_to_mujoco_hand11(a[7:13])]).astype(np.float32)


def action_metadata() -> dict:
    return {
        "type": "joint_position_target",
        "common_order": FR3_JOINT_ORDER + REVO2_ACTIVE_JOINT_ORDER,
        "backend_mujoco_order": [f"mujoco::{j}" for j in FR3_JOINT_ORDER] + MUJOCO_REVO2_JOINTS_11,
        "hand_mapping": "thumb_aux->metacarpal; thumb_flex/index/middle/ring/pinky are coupled into proximal+distal targets",
        "polarity": "larger_value_closes",
    }
