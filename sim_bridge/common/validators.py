from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .conventions import COMMON_ACTION_SIZE, SCHEMA_VERSION


def validate_manifest_json(path: str | Path) -> dict:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{p} schema_version mismatch: {data.get(schema_version)}")
    return data


def validate_episode_dir(path: str | Path) -> dict:
    p = Path(path)
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("episode schema_version mismatch")
    traj = np.load(p / "trajectory.npz", allow_pickle=True)
    required = [
        "time",
        "obs_robot_q_common13",
        "obs_eef_pose_world_xyzw",
        "obs_object_pose_world_xyzw",
        "action_joint_target_common13",
        "phase_id",
    ]
    missing = [k for k in required if k not in traj.files]
    if missing:
        raise ValueError(f"trajectory missing arrays: {missing}")
    n = len(traj["time"])
    for k in required:
        if len(traj[k]) != n:
            raise ValueError(f"array {k} length mismatch")
    if traj["action_joint_target_common13"].shape[-1] != COMMON_ACTION_SIZE:
        raise ValueError("action_joint_target_common13 wrong final dimension")
    return {"path": str(p), "steps": int(n), "schema_version": meta.get("schema_version")}
