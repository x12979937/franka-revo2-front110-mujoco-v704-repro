# Front110 MuJoCo/IsaacGym Alignment Layer

This project uses `sim_bridge/` as the simulator-neutral contract between MuJoCo,
IsaacGym, and downstream training code.

## Canonical conventions

- World frame: right-handed, `+Z` up.
- Quaternion order in all exported data: `xyzw`.
- Depth unit: metric meters.
- Policy action: `7 FR3 joint position targets + 6 Revo2 active joint targets`.
- Revo2 active order: `[thumb_flex, thumb_aux, index, middle, ring, pinky]`.
- Gripper polarity: larger value means more closed.

MuJoCo internally uses an 11-joint converted Revo2 hand.  The bridge records both
the common 6-active-joint hand state and the backend 11-joint state.  Training
code should use the common 13D action/state unless explicitly debugging backend
physics.

## Canonical manifests

Machine-readable JSON manifests live in `sim_bridge/configs/`:

- `assets_manifest.json`: robot, object, material, mass, inertia, geometry, world constants.
- `front110_task_distribution.json`: angle/radius/height/yaw/timing/success distribution.
- `camera_manifest.json`: camera names, poses, and target visual/depth conventions.

The `.yaml` files are human mirrors.  The JSON files are canonical to avoid a
PyYAML dependency on minimal remote environments.

## Dataset directory format

Each exported episode should contain:

- `meta.json`
- `events.jsonl`
- `trajectory.npz`
- copied manifests used for the run
- optional videos and scene XML

Required `trajectory.npz` arrays:

- `time`
- `obs_robot_q_common13`
- `obs_robot_qvel_common13`
- `obs_eef_pose_world_xyzw`
- `obs_object_pose_world_xyzw`
- `obs_object_vel_world`
- `action_joint_target_common13`
- `phase_id`
- `reward`
- `success`

## Validation

```bash
source /autodl-fs/data/mingyu/Mujoco/setup_mujoco_v699.sh
cd /autodl-fs/data/mingyu/Mujoco/projects/franka_revo2_v699_mujoco
$MUJOCO_V699_PYTHON sim_bridge/tools/validate_bridge.py
```

For an exported episode:

```bash
$MUJOCO_V699_PYTHON sim_bridge/tools/validate_bridge.py --episode-dir outputs/<episode_bridge_dir>
```

## IsaacGym adapter contract

`sim_bridge/adapters/isaacgym_adapter.py` intentionally does not import IsaacGym.
The IsaacGym runner should export the same arrays and event names.  The only
allowed simulator-specific conversion is inside the adapter: joint order,
quaternion order, camera extrinsics, and backend hand coupling.
