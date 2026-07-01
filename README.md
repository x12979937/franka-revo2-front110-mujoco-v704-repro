# Franka FR3 + Revo2 Front-110 Falling Tool Grasp, MuJoCo v704

This repository is a compact reproduction package for the MuJoCo side of the front-sector falling-tool grasp task.
It contains the best current MuJoCo controller/export path from the v699-v704 work line:

- Physical controller baseline: `frozen/stage4e_front110_v700_grid0p5_patch.py`
- Clean multi-tool visual runner: `scripts/render_front110_multi_clean_v704_smooth_settle_visual.py`
- Single-tool bridge exporter: `scripts/run_front110_v700_bridge_dataset.py`
- Multi-tool bridge exporter: `scripts/run_front110_v704_multi_bridge_dataset.py`
- MuJoCo/IsaacGym aligned data contract: `sim_bridge/`
- Required robot assets: `assets/full_robot_urdf_mirror/`

The task uses a Franka FR3 arm with a Revo2 right hand to catch 30 mm diameter falling tool-like rods in a front 110 degree sector `[35 deg, 145 deg]`.
The hand uses strict physical contact; there is no sticky latch and no post-latch object damping.

## Current verified result

The included final smoke run uses 6 rods in one episode with randomized release order.
It passed `6/6`:

```text
143.0 -> 74.0 -> 116.5 -> 38.5 -> 56.7 -> 88.0 deg
```

Included videos are under:

```text
outputs/front110_v704_multi_clean_visual_final_seed70117/
```

Included bridge dataset smoke is under:

```text
outputs/front110_v704_multi_bridge_alignment_final_smoke/
```

## Install

Use Python 3.10+ and install only the minimal runtime packages:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For headless servers, MuJoCo rendering usually needs EGL:

```bash
export MUJOCO_GL=egl
```

## Validate included bridge dataset

```bash
python sim_bridge/tools/validate_bridge.py \
  --episode-dir outputs/front110_v704_multi_bridge_alignment_final_smoke/episode_front110_v704_multi_bridge_seed70117

python sim_bridge/tools/inspect_bridge_episode.py \
  outputs/front110_v704_multi_bridge_alignment_final_smoke/episode_front110_v704_multi_bridge_seed70117
```

## Re-run bridge smoke

```bash
python scripts/run_front110_v704_multi_bridge_dataset.py \
  --seed 70117 --num-tools 6 \
  --prep-seconds 0.65 --settle-seconds 0.45 \
  --catch-seconds 1.12 --discard-seconds 0.56 \
  --out-dir outputs/repro_v704_multi_bridge_seed70117
```

## Re-render clean visual demo

```bash
export MUJOCO_GL=egl
python scripts/render_front110_multi_clean_v704_smooth_settle_visual.py \
  --seed 70117 --num-tools 6 --fps 30 --width 1280 --height 720 \
  --prep-seconds 0.65 --settle-seconds 0.45 \
  --catch-seconds 1.12 --discard-seconds 0.56 \
  --out-dir outputs/repro_v704_multi_clean_visual_seed70117
```

## Common action/observation contract

The bridge exports a simulator-neutral policy action as 13D joint position targets:

```text
7 FR3 joint position targets + 6 Revo2 active joint position targets
```

Revo2 active order:

```text
thumb_flex, thumb_aux, index, middle, ring, pinky
```

World frame is right-handed with `+Z` up. Exported quaternions are `xyzw`.
See `docs/SIM_BRIDGE_ALIGNMENT.md` and `sim_bridge/configs/*.json` for asset, camera, action, observation, and task-distribution conventions.

## Notes

This package is intentionally small. It is meant as a reproducible baseline and data-format bridge before larger data collection.
Large random sampling outputs, failed scans, and old iteration artifacts are not included.
