from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from sim_bridge.common.action_mapping import mujoco_target18_to_common_action13
from sim_bridge.common.conventions import MUJOCO_FR3_JOINTS, MUJOCO_REVO2_JOINTS_11
from sim_bridge.common.coordinates import pose_mujoco_to_common, xmat_to_quat_xyzw


@dataclass
class MuJoCoIds:
    fr3_joint_ids: list[int]
    hand_joint_ids: list[int]
    fr3_qpos_adr: list[int]
    hand_qpos_adr: list[int]
    fr3_dof_adr: list[int]
    hand_dof_adr: list[int]


class MuJoCoBridgeAdapter:
    """Read/write the simulator-neutral bridge representation from MuJoCo."""

    def __init__(self, model, tool_body_prefix: str = "tool"):
        self.model = model
        self.tool_body_prefix = tool_body_prefix
        self.ids = self._build_ids(model)

    @staticmethod
    def _build_ids(model) -> MuJoCoIds:
        fj = [model.joint(n).id for n in MUJOCO_FR3_JOINTS]
        hj = [model.joint(n).id for n in MUJOCO_REVO2_JOINTS_11]
        return MuJoCoIds(
            fr3_joint_ids=fj,
            hand_joint_ids=hj,
            fr3_qpos_adr=[int(model.jnt_qposadr[j]) for j in fj],
            hand_qpos_adr=[int(model.jnt_qposadr[j]) for j in hj],
            fr3_dof_adr=[int(model.jnt_dofadr[j]) for j in fj],
            hand_dof_adr=[int(model.jnt_dofadr[j]) for j in hj],
        )

    def robot_state(self, data) -> dict:
        q_arm = np.array([data.qpos[i] for i in self.ids.fr3_qpos_adr], dtype=np.float32)
        q_hand11 = np.array([data.qpos[i] for i in self.ids.hand_qpos_adr], dtype=np.float32)
        v_arm = np.array([data.qvel[i] for i in self.ids.fr3_dof_adr], dtype=np.float32)
        v_hand11 = np.array([data.qvel[i] for i in self.ids.hand_dof_adr], dtype=np.float32)
        return {
            "q_arm7": q_arm,
            "q_hand11_backend": q_hand11,
            "q_common13": mujoco_target18_to_common_action13(q_arm, q_hand11),
            "v_arm7": v_arm,
            "v_hand11_backend": v_hand11,
        }

    def eef_pose(self, data, body_name: str = "panda_link7") -> np.ndarray:
        bid = self.model.body(body_name).id
        return np.concatenate([
            data.xpos[bid].astype(np.float64),
            xmat_to_quat_xyzw(data.xmat[bid]),
        ]).astype(np.float32)

    def tool_state(self, data, tool_index: int | None = None) -> dict:
        if tool_index is None:
            body_name = self.tool_body_prefix
            joint_name = "tool_free"
        else:
            body_name = f"{self.tool_body_prefix}{tool_index}"
            joint_name = f"tool_free_{tool_index}"
        bid = self.model.body(body_name).id
        jid = self.model.joint(joint_name).id
        qadr = int(self.model.jnt_qposadr[jid])
        dadr = int(self.model.jnt_dofadr[jid])
        return {
            "body_name": body_name,
            "pose_world_xyzw": pose_mujoco_to_common(data.qpos[qadr:qadr + 7]).astype(np.float32),
            "linear_velocity_world": np.asarray(data.qvel[dadr:dadr + 3], dtype=np.float32),
            "angular_velocity_world": np.asarray(data.qvel[dadr + 3:dadr + 6], dtype=np.float32),
            "xpos_world": np.asarray(data.xpos[bid], dtype=np.float32),
        }

    def common_action_from_targets(self, q_arm_cmd, q_hand_cmd11) -> np.ndarray:
        return mujoco_target18_to_common_action13(q_arm_cmd, q_hand_cmd11)
