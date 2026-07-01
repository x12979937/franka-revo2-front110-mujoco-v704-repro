#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
from pathlib import Path
import sys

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


def phase_id(t, release_time, latch_time):
    if t < release_time:
        return 0
    if latch_time is None:
        return 1
    return 2


def common_qvel13(adapter: MuJoCoBridgeAdapter, data) -> np.ndarray:
    v_arm = np.array([data.qvel[i] for i in adapter.ids.fr3_dof_adr], dtype=np.float32)
    v_hand11 = np.array([data.qvel[i] for i in adapter.ids.hand_dof_adr], dtype=np.float32)
    return np.concatenate([v_arm, mujoco_hand11_to_revo2_active(v_hand11)]).astype(np.float32)


def run(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    angle = float(args.angle if args.angle is not None else rng.uniform(35.0, 145.0))
    yaw = float(args.yaw if args.yaw is not None else rng.uniform(-10.0, 10.0))
    grip_args = multi.base_args(angle, out)
    grip_args.release_time = args.release_time
    grip_args.seconds = args.seconds

    scene_xml = out / f"front110_v700_bridge_scene_angle{angle:.3f}_seed{args.seed}.xml"
    v700.build_scene(scene_xml)
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    adapter = MuJoCoBridgeAdapter(model, tool_body_prefix="tool")

    v700.set_tool(model, data, angle, yaw, radius=args.release_radius, height=args.release_height)
    tool_jid = model.joint("tool_free").id
    qadr = int(model.jnt_qposadr[tool_jid])
    qvadr = int(model.jnt_dofadr[tool_jid])
    tool_initial_qpos = data.qpos[qadr:qadr + 7].copy()
    tool_bid = model.body("tool").id
    wrist_bid = model.body("panda_link7").id
    tool_geom_ids = [model.geom("handle_positive").id, model.geom("functional_negative").id]
    tool_contype = {gid: int(model.geom_contype[gid]) for gid in tool_geom_ids}
    tool_conaffinity = {gid: int(model.geom_conaffinity[gid]) for gid in tool_geom_ids}

    q_arm_cmd = v700.Q_READY.copy()
    q_hand_cmd = v700.HAND_OPEN.copy()
    data.qpos[:7] = q_arm_cmd
    data.qpos[7:18] = q_hand_cmd
    data.ctrl[:7] = q_arm_cmd
    data.ctrl[7:18] = q_hand_cmd
    mujoco.mj_forward(model, data)
    wrist_ready_mat = data.xmat[wrist_bid].copy().reshape(3, 3)
    delta = angle - 90.0

    def make_wrist_xmat(latch_age=0.0):
        brake_a = v700.smoothstep((latch_age - grip_args.latch_brake_start) / max(1e-6, grip_args.latch_brake_duration))
        return (
            v700.rotz(math.radians(grip_args.wrist_yaw + grip_args.wrist_yaw_factor * delta + grip_args.latch_brake_yaw * brake_a))
            @ v700.rotx(math.radians(grip_args.wrist_roll + grip_args.wrist_roll_factor * delta + grip_args.latch_brake_roll * brake_a))
            @ v700.roty(math.radians(grip_args.wrist_pitch + grip_args.wrist_pitch_factor * delta + grip_args.latch_brake_pitch * brake_a))
            @ wrist_ready_mat
        ).reshape(9)

    wrist_to_pinch = v700.wrist_offset_for_angle(angle, grip_args.radial_offset, grip_args.tangent_offset, grip_args.z_offset)
    init_center, _, _, _ = v700.stage4_grip_reference(
        data.xpos[tool_bid].copy(), angle, -grip_args.release_time,
        catch_z=grip_args.catch_z, ready_tangent=grip_args.ready_tangent,
        move_start=grip_args.move_start, move_dur=grip_args.move_dur, insert_tangent=grip_args.insert_tangent,
        latch_drop_rate=grip_args.latch_drop_rate, latch_drop_duration=grip_args.latch_drop_duration,
        latch_min_z=grip_args.latch_min_z, latch_lift_rate=grip_args.latch_lift_rate,
        latch_lift_start=grip_args.latch_lift_start, latch_lift_duration=grip_args.latch_lift_duration,
        latch_max_z=grip_args.latch_max_z, latch_radial_offset=grip_args.latch_radial_offset,
        latch_tangent_offset=grip_args.latch_tangent_offset, latch_xy_follow=grip_args.latch_xy_follow,
        latch_xy_follow_start=grip_args.latch_xy_follow_start, latch_xy_follow_dur=grip_args.latch_xy_follow_dur,
        middle_latch_scale=grip_args.middle_latch_scale, middle_latch_start=grip_args.middle_latch_start,
        middle_latch_dur=grip_args.middle_latch_dur, index_latch_scale=grip_args.index_latch_scale,
        index_latch_start=grip_args.index_latch_start, index_latch_dur=grip_args.index_latch_dur,
        index_latch_prox=grip_args.index_latch_prox, index_latch_dist=grip_args.index_latch_dist,
        thumb_lead=grip_args.thumb_lead, thumb_dur=grip_args.thumb_dur,
        finger_lead=grip_args.finger_lead, finger_dur=grip_args.finger_dur,
        thumb_close_scale=grip_args.thumb_close_scale, index_close_scale=grip_args.index_close_scale,
        middle_close_scale=grip_args.middle_close_scale,
    )
    q_arm_cmd = v700.solve_arm_ik(model, data, v700.Q_READY.copy(), wrist_bid, init_center + wrist_to_pinch, make_wrist_xmat(0.0), max_iter=96)
    data.qpos[:7] = q_arm_cmd
    data.ctrl[:7] = q_arm_cmd
    mujoco.mj_forward(model, data)

    writer = EpisodeWriter(out / f"episode_front110_v700_bridge_angle{angle:.3f}_seed{args.seed}", {
        "schema_version": SCHEMA_VERSION,
        "simulator": "mujoco",
        "controller": "frozen/stage4e_front110_v700_grid0p5_patch.py",
        "scene_xml": str(scene_xml),
        "angle_deg": round(angle, 6),
        "yaw_deg": round(yaw, 6),
        "release_radius_m": args.release_radius,
        "release_height_m": args.release_height,
        "common_action": "7 FR3 joint targets + 6 Revo2 active joint targets; larger hand values close",
    })
    for manifest in ["assets_manifest.json", "front110_task_distribution.json", "camera_manifest.json"]:
        writer.copy_manifest(PROJECT / "sim_bridge/configs" / manifest)
    writer.add_event("episode_start", 0.0, angle_deg=angle, yaw_deg=yaw)

    dt = float(model.opt.timestep)
    record_stride = max(1, int(args.record_stride))
    strict_run = 0
    best_strict = 0
    any_bad = False
    min_tool_z = 10.0
    final_vz = 0.0
    latch_time = None
    first_strict_t = None
    contact_open = False
    max_ik_err = 0.0
    sum_ik_err = 0.0
    samples = 0

    for step in range(int(args.seconds / dt)):
        t = step * dt
        strict_now = False
        if t < grip_args.release_time:
            for gid in tool_geom_ids:
                model.geom_contype[gid] = 0
                model.geom_conaffinity[gid] = 0
            data.qpos[qadr:qadr + 7] = tool_initial_qpos
            data.qvel[qvadr:qvadr + 6] = 0.0
        else:
            for gid in tool_geom_ids:
                model.geom_contype[gid] = tool_contype[gid]
                model.geom_conaffinity[gid] = tool_conaffinity[gid]
            if step == int(grip_args.release_time / dt):
                writer.add_event("tool_release", t, tool_id=0, angle_deg=angle)
        mujoco.mj_forward(model, data)
        tau = t - grip_args.release_time
        latch_age = 0.0 if latch_time is None else max(0.0, t - latch_time)
        grip_center, hand_des, _, _ = v700.stage4_grip_reference(
            data.xpos[tool_bid].copy(), angle, tau, latch_time is not None, latch_age,
            catch_z=grip_args.catch_z, ready_tangent=grip_args.ready_tangent,
            move_start=grip_args.move_start, move_dur=grip_args.move_dur, insert_tangent=grip_args.insert_tangent,
            latch_drop_rate=grip_args.latch_drop_rate, latch_drop_duration=grip_args.latch_drop_duration,
            latch_min_z=grip_args.latch_min_z, latch_lift_rate=grip_args.latch_lift_rate,
            latch_lift_start=grip_args.latch_lift_start, latch_lift_duration=grip_args.latch_lift_duration,
            latch_max_z=grip_args.latch_max_z, latch_radial_offset=grip_args.latch_radial_offset,
            latch_tangent_offset=grip_args.latch_tangent_offset, latch_xy_follow=grip_args.latch_xy_follow,
            latch_xy_follow_start=grip_args.latch_xy_follow_start, latch_xy_follow_dur=grip_args.latch_xy_follow_dur,
            middle_latch_scale=grip_args.middle_latch_scale, middle_latch_start=grip_args.middle_latch_start,
            middle_latch_dur=grip_args.middle_latch_dur, index_latch_scale=grip_args.index_latch_scale,
            index_latch_start=grip_args.index_latch_start, index_latch_dur=grip_args.index_latch_dur,
            index_latch_prox=grip_args.index_latch_prox, index_latch_dist=grip_args.index_latch_dist,
            thumb_lead=grip_args.thumb_lead, thumb_dur=grip_args.thumb_dur,
            finger_lead=grip_args.finger_lead, finger_dur=grip_args.finger_dur,
            thumb_close_scale=grip_args.thumb_close_scale, index_close_scale=grip_args.index_close_scale,
            middle_close_scale=grip_args.middle_close_scale,
        )
        wrist_target = grip_center + wrist_to_pinch
        q_arm_des = v700.solve_arm_ik(model, data, q_arm_cmd, wrist_bid, wrist_target, make_wrist_xmat(latch_age if latch_time is not None else 0.0))
        q_arm_cmd = v700.limit_step(q_arm_cmd, q_arm_des, v700.FR3_VEL_LIMIT, dt)
        q_hand_cmd = v700.limit_step(q_hand_cmd, hand_des, v700.HAND_VEL_LIMIT, dt)
        data.ctrl[:7] = q_arm_cmd
        data.ctrl[7:18] = q_hand_cmd
        mujoco.mj_step(model, data)

        ik_err = float(np.linalg.norm(data.xpos[wrist_bid] - wrist_target))
        max_ik_err = max(max_ik_err, ik_err)
        sum_ik_err += ik_err
        samples += 1
        if t >= grip_args.release_time:
            thumb_c, finger_c, bad, _ = v700.contact_metrics(model, data)
            any_bad = any_bad or bad
            if thumb_c and finger_c and not bad:
                if latch_time is None:
                    latch_time = t
                    first_strict_t = t
                    writer.add_event("strict_contact_start", t, tool_id=0)
                strict_run += 1
                strict_now = True
                best_strict = max(best_strict, strict_run)
                contact_open = True
            else:
                if contact_open:
                    writer.add_event("strict_contact_end", t, tool_id=0)
                contact_open = False
                strict_run = 0
            min_tool_z = min(min_tool_z, float(data.xpos[tool_bid][2]))
            final_vz = float(data.qvel[qvadr + 2])

        if step % record_stride == 0:
            rs = adapter.robot_state(data)
            tool = adapter.tool_state(data)
            writer.append(
                time=np.array(t, dtype=np.float32),
                obs_robot_q_common13=rs["q_common13"],
                obs_robot_qvel_common13=common_qvel13(adapter, data),
                obs_backend_hand_qpos11=rs["q_hand11_backend"],
                obs_eef_pose_world_xyzw=adapter.eef_pose(data),
                obs_object_pose_world_xyzw=tool["pose_world_xyzw"],
                obs_object_vel_world=np.concatenate([tool["linear_velocity_world"], tool["angular_velocity_world"]]).astype(np.float32),
                action_joint_target_common13=adapter.common_action_from_targets(q_arm_cmd, q_hand_cmd),
                teacher_eef_target_world_xyz=wrist_target.astype(np.float32),
                phase_id=np.array(phase_id(t, grip_args.release_time, latch_time), dtype=np.int16),
                reward=np.array(1.0 if strict_now else 0.0, dtype=np.float32),
                success=np.array(False, dtype=np.bool_),
            )

    if contact_open:
        writer.add_event("strict_contact_end", args.seconds, tool_id=0)
    strict_contact_success = best_strict >= 10 and not any_bad
    terminal_success = strict_contact_success and min_tool_z > 0.30 and abs(final_vz) < 1.2
    if terminal_success:
        writer.add_event("catch_success", args.seconds, tool_id=0)
    else:
        writer.add_event("catch_failure", args.seconds, tool_id=0)
    summary = {
        "success": bool(terminal_success),
        "strict_contact_success": bool(strict_contact_success),
        "terminal_success": bool(terminal_success),
        "best_strict_handle_contact_frames": int(best_strict),
        "first_strict_contact_t": None if first_strict_t is None else round(first_strict_t, 4),
        "bad_functional_contact": bool(any_bad),
        "min_tool_z": round(min_tool_z, 4),
        "final_vz": round(final_vz, 4),
        "avg_wrist_ik_error_m": round(sum_ik_err / max(1, samples), 5),
        "max_wrist_ik_error_m": round(max_ik_err, 5),
    }
    paths = writer.close(summary=summary)
    result = {"ok": True, "episode_dir": str(writer.out_dir), "paths": paths, "summary": summary}
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7700)
    ap.add_argument("--angle", type=float, default=90.0)
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=1.12)
    ap.add_argument("--release-time", type=float, default=0.35)
    ap.add_argument("--release-radius", type=float, default=0.50)
    ap.add_argument("--release-height", type=float, default=1.15)
    ap.add_argument("--record-stride", type=int, default=5)
    ap.add_argument("--out-dir", default=str(PROJECT / "outputs/front110_bridge_alignment_smoke"))
    run(ap.parse_args())


if __name__ == "__main__":
    main()
