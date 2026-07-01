"""Coordinate and quaternion conversions shared by MuJoCo and IsaacGym adapters."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np


def as_np(x: Iterable[float], size: int | None = None) -> np.ndarray:
    arr = np.asarray(list(x), dtype=np.float64)
    if size is not None and arr.shape != (size,):
        raise ValueError(f"expected shape ({size},), got {arr.shape}")
    return arr


def quat_wxyz_to_xyzw(q: Sequence[float]) -> np.ndarray:
    q = as_np(q, 4)
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def quat_xyzw_to_wxyz(q: Sequence[float]) -> np.ndarray:
    q = as_np(q, 4)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def normalize_quat_xyzw(q: Sequence[float]) -> np.ndarray:
    q = as_np(q, 4)
    n = float(np.linalg.norm(q))
    if n <= 1e-12:
        raise ValueError("zero-length quaternion")
    return q / n


def yaw_to_quat_xyzw(yaw_rad: float) -> np.ndarray:
    return np.array([0.0, 0.0, math.sin(yaw_rad / 2.0), math.cos(yaw_rad / 2.0)], dtype=np.float64)


def pose_mujoco_to_common(qpos7_wxyz: Sequence[float]) -> np.ndarray:
    """MuJoCo freejoint qpos [x,y,z,w,x,y,z] -> common [x,y,z,qx,qy,qz,qw]."""
    q = as_np(qpos7_wxyz, 7)
    return np.concatenate([q[:3], quat_wxyz_to_xyzw(q[3:7])])


def pose_common_to_mujoco(pose7_xyzw: Sequence[float]) -> np.ndarray:
    """Common [x,y,z,qx,qy,qz,qw] -> MuJoCo freejoint [x,y,z,w,x,y,z]."""
    p = as_np(pose7_xyzw, 7)
    return np.concatenate([p[:3], quat_xyzw_to_wxyz(p[3:7])])


def xmat_to_quat_xyzw(xmat: Sequence[float]) -> np.ndarray:
    """3x3 row-major rotation matrix -> xyzw quaternion."""
    m = np.asarray(xmat, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(m))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(m)))
        if i == 0:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            qw = (m[2, 1] - m[1, 2]) / s
            qx = 0.25 * s
            qy = (m[0, 1] + m[1, 0]) / s
            qz = (m[0, 2] + m[2, 0]) / s
        elif i == 1:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            qw = (m[0, 2] - m[2, 0]) / s
            qx = (m[0, 1] + m[1, 0]) / s
            qy = 0.25 * s
            qz = (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            qw = (m[1, 0] - m[0, 1]) / s
            qx = (m[0, 2] + m[2, 0]) / s
            qy = (m[1, 2] + m[2, 1]) / s
            qz = 0.25 * s
    return normalize_quat_xyzw([qx, qy, qz, qw])


def camera_record(name: str, position_xyz, quat_xyzw=None, fovy_deg=None, intrinsics=None) -> dict:
    out = {"name": name, "frame": "world", "position_xyz": list(map(float, position_xyz))}
    if quat_xyzw is not None:
        out["quat_xyzw"] = normalize_quat_xyzw(quat_xyzw).round(8).tolist()
    if fovy_deg is not None:
        out["fovy_deg"] = float(fovy_deg)
    if intrinsics is not None:
        out["intrinsics"] = {k: float(v) for k, v in intrinsics.items()}
    return out
