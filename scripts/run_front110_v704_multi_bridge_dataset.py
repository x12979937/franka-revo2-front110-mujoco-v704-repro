#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import mujoco
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
_spec = importlib.util.spec_from_file_location("multi700", PROJECT / "scripts/render_front110_multi_clean_v700.py")
multi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(multi)
v700 = multi.v700

from sim_bridge.adapters.mujoco_adapter import MuJoCoBridgeAdapter
from sim_bridge.common.action_mapping import mujoco_hand11_to_revo2_active
from sim_bridge.common.dataset_writer import EpisodeWriter
from sim_bridge.common.conventions import SCHEMA_VERSION


def common_qvel13(adapter, data):
    v_arm = np.array([data.qvel[i] for i in adapter.ids.fr3_dof_adr], dtype=np.float32)
    v_hand11 = np.array([data.qvel[i] for i in adapter.ids.hand_dof_adr], dtype=np.float32)
    return np.concatenate([v_arm, mujoco_hand11_to_revo2_active(v_hand11)]).astype(np.float32)


def grip_ref(args, tool_origin, angle, tau, latched=False, latch_age=0.0):
    keys = [
        "catch_z", "ready_tangent", "move_start", "move_dur", "insert_tangent",
        "latch_drop_rate", "latch_drop_duration", "latch_min_z",
        "latch_lift_rate", "latch_lift_start", "latch_lift_duration", "latch_max_z",
        "latch_radial_offset", "latch_tangent_offset", "latch_xy_follow",
        "latch_xy_follow_start", "latch_xy_follow_dur", "middle_latch_scale",
        "middle_latch_start", "middle_latch_dur", "index_latch_scale",
        "index_latch_start", "index_latch_dur", "index_latch_prox",
        "index_latch_dist", "thumb_lead", "thumb_dur", "finger_lead",
        "finger_dur", "thumb_close_scale", "index_close_scale", "middle_close_scale",
    ]
    return v700.stage4_grip_reference(tool_origin, angle, tau, latched, latch_age, **{k: getattr(args, k) for k in keys})


def sample_episode(seed, num_tools):
    rng = random.Random(seed)
    if num_tools == 3:
        angles = [45.0, 90.0, 135.0]
    else:
        angles = sorted(round(rng.uniform(35.0, 145.0), 2) for _ in range(num_tools))
    yaws = [round(rng.uniform(-10.0, 10.0), 2) for _ in angles]
    order = list(range(num_tools))
    rng.shuffle(order)
    intervals = [round(rng.uniform(0.20, 0.40), 3) for _ in order]
    return angles, yaws, order, intervals


def run(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    angles, yaws, order, intervals = sample_episode(args.seed, args.num_tools)
    scene_xml = out / f"front110_v704_multi_bridge_scene_seed{args.seed}.xml"
    initials = multi.build_multi_scene(scene_xml, angles, yaws)
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    adapter = MuJoCoBridgeAdapter(model, tool_body_prefix="tool")

    wrist_bid = model.body("panda_link7").id
    tool_bids = [model.body(f"tool{i}").id for i in range(len(angles))]
    tool_geoms = [[model.geom(f"handle_positive_{i}").id, model.geom(f"functional_negative_{i}").id] for i in range(len(angles))]
    qvadr = [model.jnt_dofadr[model.joint(f"tool_free_{i}").id] for i in range(len(angles))]
    qadr = [model.jnt_qposadr[model.joint(f"tool_free_{i}").id] for i in range(len(angles))]

    q_arm_cmd = v700.Q_READY.copy()
    q_hand_cmd = v700.HAND_OPEN.copy()
    data.qpos[:7] = q_arm_cmd
    data.qpos[7:18] = q_hand_cmd
    data.ctrl[:7] = q_arm_cmd
    data.ctrl[7:18] = q_hand_cmd
    hidden = set()
    for i, (pos, quat) in enumerate(initials):
        multi.set_tool_state(model, data, i, pos, quat)
        multi.set_tool_visual_collision(model, tool_geoms[i], "waiting")
    mujoco.mj_forward(model, data)
    wrist_ready_mat_fixed = data.xmat[wrist_bid].copy().reshape(3, 3)
    dt = float(model.opt.timestep)

    writer = EpisodeWriter(out / f"episode_front110_v704_multi_bridge_seed{args.seed}", {
        "schema_version": SCHEMA_VERSION,
        "simulator": "mujoco",
        "controller": "frozen/stage4e_front110_v700_grid0p5_patch.py via v704 multi-tool wrapper",
        "scene_xml": str(scene_xml),
        "angles_deg": angles,
        "yaws_deg": yaws,
        "release_order_tool_indices": order,
        "release_order_angles_deg": [angles[i] for i in order],
        "intervals_s": intervals,
        "common_action": "7 FR3 joint targets + 6 Revo2 active joint targets; larger hand values close",
    })
    for manifest in ["assets_manifest.json", "front110_task_distribution.json", "camera_manifest.json"]:
        writer.copy_manifest(PROJECT / "sim_bridge/configs" / manifest)
    writer.add_event("episode_start", 0.0, order=order, angles_deg=angles)

    frame_step = 0
    sim_t = 0.0
    records = []

    def make_xmat_fn(grip_args, angle):
        delta = angle - 90.0
        def fn(latch_age=0.0):
            brake_a = v700.smoothstep((latch_age - grip_args.latch_brake_start) / max(1e-6, grip_args.latch_brake_duration))
            return (
                v700.rotz(math.radians(grip_args.wrist_yaw + grip_args.wrist_yaw_factor * delta + grip_args.latch_brake_yaw * brake_a))
                @ v700.rotx(math.radians(grip_args.wrist_roll + grip_args.wrist_roll_factor * delta + grip_args.latch_brake_roll * brake_a))
                @ v700.roty(math.radians(grip_args.wrist_pitch + grip_args.wrist_pitch_factor * delta + grip_args.latch_brake_pitch * brake_a))
                @ wrist_ready_mat_fixed
            ).reshape(9)
        return fn

    def freeze_tools(cur=None, current_mode="waiting"):
        for i, (pos, quat) in enumerate(initials):
            if i in hidden:
                multi.set_tool_visual_collision(model, tool_geoms[i], "hidden")
                multi.set_tool_state(model, data, i, np.array([3.0 + i, 3.0, -1.0]), np.array([1, 0, 0, 0], dtype=float))
            elif cur is not None and i == cur:
                multi.set_tool_visual_collision(model, tool_geoms[i], current_mode)
                if current_mode != "active":
                    multi.set_tool_state(model, data, i, pos, quat)
            else:
                multi.set_tool_visual_collision(model, tool_geoms[i], "waiting" if cur is None else "hidden")
                multi.set_tool_state(model, data, i, pos if cur is None else np.array([3.0 + i, 3.0, -1.0]), quat if cur is None else np.array([1, 0, 0, 0], dtype=float))

    def record(cur, phase, strict_now=False, success_now=False, teacher_target=None):
        nonlocal frame_step, sim_t
        if frame_step % max(1, args.record_stride) != 0:
            frame_step += 1
            sim_t += dt
            return
        rs = adapter.robot_state(data)
        cur_tool = adapter.tool_state(data, cur if cur is not None else order[min(len(records), len(order)-1)])
        all_pose = []
        all_vel = []
        for i in range(len(angles)):
            st = adapter.tool_state(data, i)
            all_pose.append(st["pose_world_xyzw"])
            all_vel.append(np.concatenate([st["linear_velocity_world"], st["angular_velocity_world"]]))
        writer.append(
            time=np.array(sim_t, dtype=np.float32),
            obs_robot_q_common13=rs["q_common13"],
            obs_robot_qvel_common13=common_qvel13(adapter, data),
            obs_backend_hand_qpos11=rs["q_hand11_backend"],
            obs_eef_pose_world_xyzw=adapter.eef_pose(data),
            obs_object_pose_world_xyzw=cur_tool["pose_world_xyzw"],
            obs_object_vel_world=np.concatenate([cur_tool["linear_velocity_world"], cur_tool["angular_velocity_world"]]).astype(np.float32),
            obs_all_object_pose_world_xyzw=np.asarray(all_pose, dtype=np.float32),
            obs_all_object_vel_world=np.asarray(all_vel, dtype=np.float32),
            action_joint_target_common13=adapter.common_action_from_targets(q_arm_cmd, q_hand_cmd),
            teacher_eef_target_world_xyz=np.asarray(teacher_target if teacher_target is not None else data.xpos[wrist_bid], dtype=np.float32),
            current_tool_index=np.array(-1 if cur is None else cur, dtype=np.int16),
            phase_id=np.array(phase, dtype=np.int16),
            reward=np.array(1.0 if strict_now else 0.0, dtype=np.float32),
            success=np.array(bool(success_now), dtype=np.bool_),
        )
        frame_step += 1
        sim_t += dt

    def step_ready(seconds, cur=None):
        nonlocal q_arm_cmd, q_hand_cmd, frame_step, sim_t
        for _ in range(int(seconds / dt)):
            freeze_tools(cur, "current_wait" if cur is not None else "waiting")
            q_arm_cmd = v700.limit_step(q_arm_cmd, v700.Q_READY, v700.FR3_VEL_LIMIT, dt)
            q_hand_cmd = v700.limit_step(q_hand_cmd, v700.HAND_OPEN, v700.HAND_VEL_LIMIT, dt)
            data.ctrl[:7] = q_arm_cmd
            data.ctrl[7:18] = q_hand_cmd
            data.qpos[:7] = q_arm_cmd
            data.qvel[:7] = 0.0
            mujoco.mj_forward(model, data)
            mujoco.mj_step(model, data)
            record(cur, phase=0)

    def prep_to_initial(cur, grip_args, make_xmat, wrist_to_pinch):
        nonlocal q_arm_cmd, q_hand_cmd
        for _ in range(int(args.prep_seconds / dt)):
            freeze_tools(cur, "current_wait")
            mujoco.mj_forward(model, data)
            center, _, _, _ = grip_ref(grip_args, data.xpos[tool_bids[cur]].copy(), angles[cur], -grip_args.release_time)
            target = center + wrist_to_pinch
            q_arm_des = v700.solve_arm_ik(model, data, q_arm_cmd, wrist_bid, target, make_xmat(0.0))
            q_arm_cmd = v700.limit_step(q_arm_cmd, q_arm_des, v700.FR3_VEL_LIMIT, dt)
            q_hand_cmd = v700.limit_step(q_hand_cmd, v700.HAND_OPEN, v700.HAND_VEL_LIMIT, dt)
            data.ctrl[:7] = q_arm_cmd
            data.ctrl[7:18] = q_hand_cmd
            data.qpos[:7] = q_arm_cmd
            data.qvel[:7] = 0.0
            mujoco.mj_forward(model, data)
            mujoco.mj_step(model, data)
            record(cur, phase=1, teacher_target=target)

    def catch_one(cur):
        nonlocal q_arm_cmd, q_hand_cmd
        grip_args = multi.base_args(angles[cur], out)
        make_xmat = make_xmat_fn(grip_args, angles[cur])
        wrist_to_pinch = v700.wrist_offset_for_angle(angles[cur], grip_args.radial_offset, grip_args.tangent_offset, grip_args.z_offset)
        writer.add_event("tool_selected", sim_t, tool_id=cur, angle_deg=angles[cur])
        prep_to_initial(cur, grip_args, make_xmat, wrist_to_pinch)
        freeze_tools(cur, "current_wait")
        mujoco.mj_forward(model, data)
        center, _, _, _ = grip_ref(grip_args, data.xpos[tool_bids[cur]].copy(), angles[cur], -grip_args.release_time)
        target = center + wrist_to_pinch
        q_arm_target = v700.solve_arm_ik(model, data, v700.Q_READY.copy(), wrist_bid, target, make_xmat(0.0), max_iter=96)
        for _ in range(int(args.settle_seconds / dt)):
            freeze_tools(cur, "current_wait")
            q_arm_cmd = v700.limit_step(q_arm_cmd, q_arm_target, v700.FR3_VEL_LIMIT, dt)
            q_hand_cmd = v700.limit_step(q_hand_cmd, v700.HAND_OPEN, v700.HAND_VEL_LIMIT, dt)
            data.ctrl[:7] = q_arm_cmd
            data.ctrl[7:18] = q_hand_cmd
            data.qpos[:7] = q_arm_cmd
            data.qpos[7:18] = q_hand_cmd
            data.qvel[:18] = 0.0
            mujoco.mj_forward(model, data)
            mujoco.mj_step(model, data)
            record(cur, phase=1, teacher_target=target)
        q_arm_cmd = q_arm_target.copy()
        data.qpos[:7] = q_arm_cmd
        data.qpos[7:18] = q_hand_cmd
        data.ctrl[:7] = q_arm_cmd
        data.ctrl[7:18] = q_hand_cmd
        data.qvel[:18] = 0.0
        freeze_tools(cur, "current_wait")
        mujoco.mj_forward(model, data)
        tool_initial_qpos = data.qpos[qadr[cur]:qadr[cur] + 7].copy()
        latch_time = None
        strict_run = 0
        best_strict = 0
        any_bad = False
        min_z = 10.0
        final_vz = 0.0
        release_event_sent = False
        for step in range(int(args.catch_seconds / dt)):
            local_t = step * dt
            if local_t < grip_args.release_time:
                freeze_tools(cur, "current_wait")
                data.qpos[qadr[cur]:qadr[cur] + 7] = tool_initial_qpos
                data.qvel[qvadr[cur]:qvadr[cur] + 6] = 0.0
            else:
                freeze_tools(cur, "active")
                if not release_event_sent:
                    writer.add_event("tool_release", sim_t, tool_id=cur, angle_deg=angles[cur])
                    release_event_sent = True
            mujoco.mj_forward(model, data)
            tau = local_t - grip_args.release_time
            latch_age = 0.0 if latch_time is None else max(0.0, local_t - latch_time)
            center, hand_des, _, _ = grip_ref(grip_args, data.xpos[tool_bids[cur]].copy(), angles[cur], tau, latch_time is not None, latch_age)
            target = center + wrist_to_pinch
            q_arm_des = v700.solve_arm_ik(model, data, q_arm_cmd, wrist_bid, target, make_xmat(latch_age if latch_time is not None else 0.0))
            q_arm_cmd = v700.limit_step(q_arm_cmd, q_arm_des, v700.FR3_VEL_LIMIT, dt)
            q_hand_cmd = v700.limit_step(q_hand_cmd, hand_des, v700.HAND_VEL_LIMIT, dt)
            data.ctrl[:7] = q_arm_cmd
            data.ctrl[7:18] = q_hand_cmd
            mujoco.mj_step(model, data)
            strict_now = False
            if local_t >= grip_args.release_time:
                thumb_c, finger_c, bad = multi.contact_metrics_current(model, data, cur)
                any_bad = any_bad or bad
                if thumb_c and finger_c and not bad:
                    if latch_time is None:
                        latch_time = local_t
                        writer.add_event("strict_contact_start", sim_t, tool_id=cur)
                    strict_run += 1
                    strict_now = True
                    best_strict = max(best_strict, strict_run)
                else:
                    strict_run = 0
                min_z = min(min_z, float(data.xpos[tool_bids[cur]][2]))
                final_vz = float(data.qvel[qvadr[cur] + 2])
            record(cur, phase=2, strict_now=strict_now, teacher_target=target)
        success = best_strict >= 10 and not any_bad and min_z > 0.30 and abs(final_vz) < 1.2
        writer.add_event("catch_success" if success else "catch_failure", sim_t, tool_id=cur, best_strict=int(best_strict), final_vz=round(final_vz, 4), min_z=round(min_z, 4))
        return grip_args, {"tool_index": cur, "angle_deg": angles[cur], "success": bool(success), "best_strict": int(best_strict), "bad_functional_contact": bool(any_bad), "min_z": round(min_z, 4), "final_vz": round(final_vz, 4)}

    def discard(cur):
        nonlocal q_arm_cmd, q_hand_cmd
        writer.add_event("discard_start", sim_t, tool_id=cur)
        for step in range(int(args.discard_seconds / dt)):
            age = step * dt
            freeze_tools(cur, "active")
            q_hand_cmd = v700.limit_step(q_hand_cmd, v700.HAND_OPEN, v700.HAND_VEL_LIMIT, dt)
            base = data.xpos[wrist_bid].copy()
            shake = np.array([0.045 * math.sin(42 * age), -0.08 - 0.035 * math.sin(27 * age), 0.04 * math.sin(31 * age)])
            q_arm_des = v700.solve_arm_ik(model, data, q_arm_cmd, wrist_bid, base + shake, data.xmat[wrist_bid], max_iter=24)
            q_arm_cmd = v700.limit_step(q_arm_cmd, q_arm_des, v700.FR3_VEL_LIMIT, dt)
            data.ctrl[:7] = q_arm_cmd
            data.ctrl[7:18] = q_hand_cmd
            mujoco.mj_step(model, data)
            record(cur, phase=3)
        hidden.add(cur)
        writer.add_event("discard_complete", sim_t, tool_id=cur)
        freeze_tools(None)
        mujoco.mj_forward(model, data)

    step_ready(0.20)
    for drop_i, cur in enumerate(order):
        step_ready(intervals[drop_i], cur)
        _, rec = catch_one(cur)
        discard(cur)
        records.append(rec)
    step_ready(0.25)
    passed = sum(1 for r in records if r["success"])
    summary = {"passed": passed, "total": len(records), "drops": records, "release_order_angles_deg": [angles[i] for i in order]}
    paths = writer.close(summary=summary)
    result = {"ok": True, "episode_dir": str(writer.out_dir), "paths": paths, "summary": summary}
    print(json.dumps(result, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=70413)
    ap.add_argument("--num-tools", type=int, default=3)
    ap.add_argument("--prep-seconds", type=float, default=0.45)
    ap.add_argument("--settle-seconds", type=float, default=0.20)
    ap.add_argument("--catch-seconds", type=float, default=1.12)
    ap.add_argument("--discard-seconds", type=float, default=0.35)
    ap.add_argument("--record-stride", type=int, default=10)
    ap.add_argument("--out-dir", default=str(PROJECT / "outputs/front110_v704_multi_bridge_alignment_smoke"))
    run(ap.parse_args())


if __name__ == "__main__":
    main()
