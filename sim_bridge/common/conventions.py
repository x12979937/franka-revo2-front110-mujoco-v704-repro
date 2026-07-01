"""Simulator-neutral conventions for the FR3 + Revo2 front110 task.

This module is intentionally dependency-light.  Both MuJoCo and IsaacGym code
should import these names instead of inventing local joint orders, quaternion
orders, or action polarity.
"""
from __future__ import annotations

SCHEMA_VERSION = "front110_bridge_v1"
WORLD_FRAME = "+Z_up_right_handed"
QUATERNION_ORDER = "xyzw"
DEPTH_UNIT = "meter"
ACTION_TYPE = "joint_position_target"

FR3_JOINT_ORDER = [
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
]

# Hardware-facing Revo2 action/state order requested by the user.
REVO2_ACTIVE_JOINT_ORDER = [
    "thumb_flex",
    "thumb_aux",
    "index",
    "middle",
    "ring",
    "pinky",
]

FR3_VEL_LIMIT_RAD_S = [2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26]
REVO2_ACTIVE_VEL_LIMIT_RAD_S = [2.53, 2.62, 2.27, 2.27, 2.27, 2.27]

# Converted MuJoCo model joint names.  Kept as backend detail, not the policy action.
MUJOCO_FR3_JOINTS = [
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
]
MUJOCO_REVO2_JOINTS_11 = [
    "revo2_right_thumb_metacarpal_joint",
    "revo2_right_thumb_proximal_joint",
    "revo2_right_thumb_distal_joint",
    "revo2_right_index_proximal_joint",
    "revo2_right_index_distal_joint",
    "revo2_right_middle_proximal_joint",
    "revo2_right_middle_distal_joint",
    "revo2_right_ring_proximal_joint",
    "revo2_right_ring_distal_joint",
    "revo2_right_pinky_proximal_joint",
    "revo2_right_pinky_distal_joint",
]

# Common active Revo2 command -> converted 11-joint MuJoCo hand target.
# Thumb aux maps to metacarpal; thumb flex maps to proximal/distal.
REVO2_ACTIVE_TO_MUJOCO_11 = {
    "thumb_aux": [(0, 1.0)],
    "thumb_flex": [(1, 1.0), (2, 0.78)],
    "index": [(3, 1.0), (4, 0.92)],
    "middle": [(5, 1.0), (6, 0.92)],
    "ring": [(7, 1.0), (8, 0.92)],
    "pinky": [(9, 1.0), (10, 0.92)],
}

# Positive command closes the hand.  Zero is open.  This polarity must be shared.
GRIPPER_POLARITY = "larger_value_closes"

COMMON_ACTION_SIZE = 13  # 7 FR3 + 6 Revo2 active joints.
BACKEND_MUJOCO_ACTION_SIZE = 18  # 7 FR3 + 11 converted hand joints.
