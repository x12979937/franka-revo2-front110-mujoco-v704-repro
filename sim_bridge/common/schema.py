"""Small runtime schema helpers for bridge episodes.

The schema is stored as JSON/YAML manifests plus NPZ arrays.  These checks are
kept deliberately simple so the same code can run on the remote machines with a
minimal Python environment.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .conventions import COMMON_ACTION_SIZE, QUATERNION_ORDER, SCHEMA_VERSION


@dataclass(frozen=True)
class BridgeSchema:
    version: str = SCHEMA_VERSION
    quaternion_order: str = QUATERNION_ORDER
    action_size: int = COMMON_ACTION_SIZE
    image_resolution: tuple[int, int] = (256, 256)
    depth_unit: str = "meter"


def require_keys(obj: Mapping, keys: Sequence[str], context: str) -> None:
    missing = [k for k in keys if k not in obj]
    if missing:
        raise ValueError(f"{context} missing keys: {missing}")


def validate_action(action: Sequence[float]) -> np.ndarray:
    arr = np.asarray(action, dtype=np.float32)
    if arr.shape != (COMMON_ACTION_SIZE,):
        raise ValueError(f"common action must have shape ({COMMON_ACTION_SIZE},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("common action has non-finite values")
    return arr


def validate_pose_xyzw(pose: Sequence[float], context: str = "pose") -> np.ndarray:
    arr = np.asarray(pose, dtype=np.float32)
    if arr.shape != (7,):
        raise ValueError(f"{context} must be [x,y,z,qx,qy,qz,qw], got {arr.shape}")
    n = float(np.linalg.norm(arr[3:7]))
    if abs(n - 1.0) > 1e-2:
        raise ValueError(f"{context} quaternion is not normalized: norm={n:.4f}")
    return arr
