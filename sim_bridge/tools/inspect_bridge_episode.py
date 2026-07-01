#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from sim_bridge.common.validators import validate_episode_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode_dir")
    args = ap.parse_args()
    info = validate_episode_dir(args.episode_dir)
    p = Path(args.episode_dir)
    traj = np.load(p / "trajectory.npz", allow_pickle=True)
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    out = {
        "ok": True,
        "episode": info,
        "summary": meta.get("summary", {}),
        "arrays": {k: list(traj[k].shape) for k in sorted(traj.files)},
        "time_range": [float(traj["time"][0]), float(traj["time"][-1])] if len(traj["time"]) else None,
        "action_dim": int(traj["action_joint_target_common13"].shape[-1]),
        "robot_state_dim": int(traj["obs_robot_q_common13"].shape[-1]),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
