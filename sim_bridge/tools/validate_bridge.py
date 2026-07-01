#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from sim_bridge.common.validators import validate_episode_dir, validate_manifest_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode-dir")
    args = ap.parse_args()
    manifests = [
        PROJECT / "sim_bridge/configs/assets_manifest.json",
        PROJECT / "sim_bridge/configs/front110_task_distribution.json",
        PROJECT / "sim_bridge/configs/camera_manifest.json",
    ]
    out = {"manifests": [validate_manifest_json(p) for p in manifests]}
    if args.episode_dir:
        out["episode"] = validate_episode_dir(args.episode_dir)
    print(json.dumps({"ok": True, "checked": [str(p) for p in manifests], **({"episode": out.get("episode")} if args.episode_dir else {})}, indent=2))


if __name__ == "__main__":
    main()
