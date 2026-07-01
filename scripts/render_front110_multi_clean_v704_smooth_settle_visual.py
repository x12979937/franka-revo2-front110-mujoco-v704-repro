#!/usr/bin/env python3
import argparse
import importlib.util
import json
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("multi700", Path(__file__).with_name("render_front110_multi_clean_v700.py"))
multi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(multi)
v700 = multi.v700
OUT = PROJECT / "outputs/front110_v701_multi_clean_demo"

GRIP_KEYS = [
    "catch_z", "ready_tangent", "move_start", "move_dur", "insert_tangent",
    "latch_drop_rate", "latch_drop_duration", "latch_min_z",
    "latch_lift_rate", "latch_lift_start", "latch_lift_duration", "latch_max_z",
    "latch_radial_offset", "latch_tangent_offset",
    "latch_xy_follow", "latch_xy_follow_start", "latch_xy_follow_dur",
    "middle_latch_scale", "middle_latch_start", "middle_latch_dur",
    "index_latch_scale", "index_latch_start", "index_latch_dur",
    "index_latch_prox", "index_latch_dist",
    "thumb_lead", "thumb_dur", "finger_lead", "finger_dur",
    "thumb_close_scale", "index_close_scale", "middle_close_scale",
]


def grip_ref(args, tool_origin, angle, tau, latched=False, latch_age=0.0):
    kw = {k: getattr(args, k) for k in GRIP_KEYS}
    return v700.stage4_grip_reference(tool_origin, angle, tau, latched, latch_age, **kw)


def sample_demo(seed, num_tools):
    rng = random.Random(seed)
    angles = sorted(round(rng.uniform(35.0, 145.0), 1) for _ in range(num_tools))
    if num_tools >= 6:
        angles = [38.5, 56.7, 74.0, 88.0, 116.5, 143.0][:num_tools]
    yaws = [round(rng.uniform(-10.0, 10.0), 1) for _ in angles]
    order = list(range(len(angles)))
    rng.shuffle(order)
    intervals = [round(rng.uniform(0.28, 0.58), 2) for _ in order]
    return angles, yaws, order, intervals


def lookat_xyaxes(pos, target, up=(0.0, 0.0, 1.0)):
    pos = np.asarray(pos, dtype=float)
    target = np.asarray(target, dtype=float)
    up = np.asarray(up, dtype=float)
    direction = target - pos
    direction /= max(1e-9, np.linalg.norm(direction))
    z_axis = -direction
    x_axis = np.cross(up, z_axis)
    if np.linalg.norm(x_axis) < 1e-9:
        x_axis = np.array([1.0, 0.0, 0.0])
    else:
        x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(1e-9, np.linalg.norm(y_axis))
    vals = list(x_axis) + list(y_axis)
    return " ".join(f"{v:.6f}" for v in vals)


def add_visual_ghosts_and_cameras(scene_xml, angles, yaws):
    root = ET.parse(scene_xml).getroot()
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    global_visual = visual.find("global")
    if global_visual is None:
        global_visual = ET.SubElement(visual, "global")
    global_visual.set("offwidth", "2048")
    global_visual.set("offheight", "1152")
    headlight = visual.find("headlight")
    if headlight is None:
        headlight = ET.SubElement(visual, "headlight")
    headlight.set("ambient", "0.45 0.45 0.45")
    headlight.set("diffuse", "0.85 0.85 0.85")
    headlight.set("specular", "0.15 0.15 0.15")
    rgba = visual.find("rgba")
    if rgba is None:
        rgba = ET.SubElement(visual, "rgba")
    rgba.set("haze", "0.04 0.04 0.04 1")
    world = root.find("worldbody")
    if world is None:
        raise RuntimeError("scene has no worldbody")
    cameras = {
        "overview_front_left": ((1.22, -2.20, 1.50), (0.0, 0.37, 0.82), "50"),
        "overview_front_far": ((0.0, -3.10, 1.55), (0.0, 0.34, 0.80), "46"),
        "overview_high_arc": ((0.0, -1.55, 2.34), (0.0, 0.34, 0.80), "62"),
        "overview_side_right": ((2.15, -0.45, 1.36), (0.0, 0.36, 0.80), "52"),
    }
    existing = {c.get("name") for c in world.findall("camera")}
    for name, (pos, target, fovy) in cameras.items():
        if name not in existing:
            ET.SubElement(world, "camera", {
                "name": name,
                "pos": " ".join(f"{v:.6f}" for v in pos),
                "xyaxes": lookat_xyaxes(pos, target),
                "fovy": fovy,
            })
    ET.SubElement(world, "light", {"name": "front_area_key", "pos": "0 -2.2 3.0", "dir": "0 0.65 -1", "diffuse": "0.65 0.65 0.65"})
    ET.SubElement(world, "light", {"name": "right_fill", "pos": "2.0 -0.8 2.2", "dir": "-0.8 0.2 -1", "diffuse": "0.40 0.40 0.40"})
    for i, (angle, yaw) in enumerate(zip(angles, yaws)):
        pos = multi.tool_pos(angle)
        quat = v700.yaw_quat(math.radians(yaw))
        body = ET.SubElement(world, "body", {
            "name": f"ghost_tool{i}",
            "pos": f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}",
            "quat": " ".join(f"{q:.6f}" for q in quat),
        })
        ET.SubElement(body, "geom", {
            "name": f"ghost_handle_positive_{i}",
            "type": "capsule",
            "fromto": "0 0 -0.11 0 0 0.00",
            "size": "0.015",
            "rgba": "0.05 0.85 0.30 0.42",
            "contype": "0",
            "conaffinity": "0",
        })
        ET.SubElement(body, "geom", {
            "name": f"ghost_functional_negative_{i}",
            "type": "capsule",
            "fromto": "0 0 0.00 0 0 0.22",
            "size": "0.015",
            "rgba": "0.85 0.05 0.04 0.38",
            "contype": "0",
            "conaffinity": "0",
        })
    ET.ElementTree(root).write(scene_xml, encoding="unicode")


def run_demo(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    angles, yaws, order, intervals = sample_demo(args.seed, args.num_tools)
    scene_xml = out / "front110_v704_smooth_settle_scene.xml"
    initials = multi.build_multi_scene(scene_xml, angles, yaws)
    add_visual_ghosts_and_cameras(scene_xml, angles, yaws)
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)

    wrist_bid = model.body("panda_link7").id
    tool_bids = [model.body(f"tool{i}").id for i in range(len(angles))]
    tool_geoms = [[model.geom(f"handle_positive_{i}").id, model.geom(f"functional_negative_{i}").id] for i in range(len(angles))]
    ghost_geoms = [[model.geom(f"ghost_handle_positive_{i}").id, model.geom(f"ghost_functional_negative_{i}").id] for i in range(len(angles))]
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

    def fixed_wrist_xmat_fn(grip_args, angle):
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

    dt = model.opt.timestep
    spf = max(1, int(round((1.0 / args.fps) / dt)))
    frame_tick = 0
    camera_names = ["overview_front_left", "overview_front_far", "overview_high_arc", "overview_side_right"]
    frames = {name: [] for name in camera_names}

    def freeze_tools(cur=None, current_mode="waiting"):
        for i, (pos, quat) in enumerate(initials):
            ghost_alpha = None
            if i in hidden:
                multi.set_tool_visual_collision(model, tool_geoms[i], "hidden")
                multi.set_tool_state(model, data, i, np.array([3.0 + i, 3.0, -1.0]), np.array([1, 0, 0, 0], dtype=float))
            elif cur is not None and i == cur:
                multi.set_tool_visual_collision(model, tool_geoms[i], current_mode)
                if current_mode != "active":
                    multi.set_tool_state(model, data, i, pos, quat)
            else:
                if cur is None:
                    multi.set_tool_visual_collision(model, tool_geoms[i], "waiting")
                    multi.set_tool_state(model, data, i, pos, quat)
                else:
                    multi.set_tool_visual_collision(model, tool_geoms[i], "hidden")
                    multi.set_tool_state(model, data, i, np.array([3.0 + i, 3.0, -1.0]), np.array([1, 0, 0, 0], dtype=float))
                    ghost_alpha = (0.42, 0.38)
            if ghost_alpha is None:
                ghost_alpha = (0.0, 0.0)
            for gi, gid in enumerate(ghost_geoms[i]):
                model.geom_rgba[gid][3] = ghost_alpha[gi]

    def render_if_due():
        nonlocal frame_tick
        if frame_tick % spf == 0:
            for name in camera_names:
                renderer.update_scene(data, camera=model.camera(name).id)
                frames[name].append(renderer.render())
        frame_tick += 1

    def step_ready(seconds, cur=None):
        nonlocal q_arm_cmd, q_hand_cmd
        steps = int(seconds / dt)
        for _ in range(steps):
            freeze_tools(cur, "current_wait" if cur is not None else "waiting")
            q_arm_cmd = v700.limit_step(q_arm_cmd, v700.Q_READY, v700.FR3_VEL_LIMIT, dt)
            q_hand_cmd = v700.limit_step(q_hand_cmd, v700.HAND_OPEN, v700.HAND_VEL_LIMIT, dt)
            data.ctrl[:7] = q_arm_cmd
            data.ctrl[7:18] = q_hand_cmd
            data.qpos[:7] = q_arm_cmd
            data.qvel[:7] = 0.0
            mujoco.mj_forward(model, data)
            mujoco.mj_step(model, data)
            render_if_due()

    def prep_to_initial(cur, grip_args, make_xmat, wrist_to_pinch):
        nonlocal q_arm_cmd, q_hand_cmd
        data.qpos[:7] = q_arm_cmd
        data.qpos[7:18] = v700.HAND_OPEN
        data.qvel[:18] = 0.0
        q_hand_cmd = v700.HAND_OPEN.copy()
        data.ctrl[:7] = q_arm_cmd
        data.ctrl[7:18] = q_hand_cmd
        mujoco.mj_forward(model, data)
        steps = int(args.prep_seconds / dt)
        for _ in range(steps):
            freeze_tools(cur, "current_wait")
            mujoco.mj_forward(model, data)
            center, _, _, _ = grip_ref(grip_args, data.xpos[tool_bids[cur]].copy(), angles[cur], -grip_args.release_time)
            q_arm_des = v700.solve_arm_ik(model, data, q_arm_cmd, wrist_bid, center + wrist_to_pinch, make_xmat(0.0))
            q_arm_cmd = v700.limit_step(q_arm_cmd, q_arm_des, v700.FR3_VEL_LIMIT, dt)
            q_hand_cmd = v700.limit_step(q_hand_cmd, v700.HAND_OPEN, v700.HAND_VEL_LIMIT, dt)
            data.ctrl[:7] = q_arm_cmd
            data.ctrl[7:18] = q_hand_cmd
            data.qpos[:7] = q_arm_cmd
            data.qvel[:7] = 0.0
            mujoco.mj_forward(model, data)
            mujoco.mj_step(model, data)
            render_if_due()

    def catch_one(cur):
        nonlocal q_arm_cmd, q_hand_cmd
        grip_args = multi.base_args(angles[cur], out)
        make_xmat = fixed_wrist_xmat_fn(grip_args, angles[cur])
        wrist_to_pinch = v700.wrist_offset_for_angle(
            angles[cur], grip_args.radial_offset, grip_args.tangent_offset, grip_args.z_offset
        )
        prep_to_initial(cur, grip_args, make_xmat, wrist_to_pinch)
        freeze_tools(cur, "current_wait")
        mujoco.mj_forward(model, data)
        center, _, _, _ = grip_ref(grip_args, data.xpos[tool_bids[cur]].copy(), angles[cur], -grip_args.release_time)
        q_arm_target = v700.solve_arm_ik(model, data, v700.Q_READY.copy(), wrist_bid, center + wrist_to_pinch, make_xmat(0.0), max_iter=96)
        q_hand_cmd = v700.HAND_OPEN.copy()
        settle_steps = int(args.settle_seconds / dt)
        for _ in range(settle_steps):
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
            render_if_due()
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
        local_steps = int(args.catch_seconds / dt)
        for step in range(local_steps):
            local_t = step * dt
            if local_t < grip_args.release_time:
                freeze_tools(cur, "current_wait")
                data.qpos[qadr[cur]:qadr[cur] + 7] = tool_initial_qpos
                data.qvel[qvadr[cur]:qvadr[cur] + 6] = 0.0
            else:
                freeze_tools(cur, "active")
            mujoco.mj_forward(model, data)
            tau = local_t - grip_args.release_time
            latched = latch_time is not None
            latch_age = 0.0 if latch_time is None else max(0.0, local_t - latch_time)
            center, hand_des, _, _ = grip_ref(
                grip_args, data.xpos[tool_bids[cur]].copy(), angles[cur], tau, latched, latch_age
            )
            q_arm_des = v700.solve_arm_ik(
                model, data, q_arm_cmd, wrist_bid, center + wrist_to_pinch, make_xmat(latch_age if latched else 0.0)
            )
            q_arm_cmd = v700.limit_step(q_arm_cmd, q_arm_des, v700.FR3_VEL_LIMIT, dt)
            q_hand_cmd = v700.limit_step(q_hand_cmd, hand_des, v700.HAND_VEL_LIMIT, dt)
            data.ctrl[:7] = q_arm_cmd
            data.ctrl[7:18] = q_hand_cmd
            mujoco.mj_step(model, data)
            if local_t >= grip_args.release_time:
                thumb_c, finger_c, bad = multi.contact_metrics_current(model, data, cur)
                any_bad = any_bad or bad
                if thumb_c and finger_c and not bad:
                    if latch_time is None:
                        latch_time = local_t
                    strict_run += 1
                    best_strict = max(best_strict, strict_run)
                else:
                    strict_run = 0
                min_z = min(min_z, float(data.xpos[tool_bids[cur]][2]))
                final_vz = float(data.qvel[qvadr[cur] + 2])
            render_if_due()
        success = best_strict >= 10 and not any_bad and min_z > 0.30 and abs(final_vz) < 1.2
        return grip_args, {
            "tool_index": cur,
            "angle_deg": angles[cur],
            "yaw_deg": yaws[cur],
            "success": bool(success),
            "best_strict": int(best_strict),
            "bad_functional_contact": bool(any_bad),
            "min_z": round(min_z, 3),
            "final_vz": round(final_vz, 3),
        }

    def discard(cur, grip_args):
        nonlocal q_arm_cmd, q_hand_cmd
        make_xmat = multi.make_wrist_xmat_fn(data, wrist_bid, grip_args, angles[cur])
        make_xmat = fixed_wrist_xmat_fn(grip_args, angles[cur])
        steps = int(args.discard_seconds / dt)
        for step in range(steps):
            age = step * dt
            freeze_tools(cur, "active")
            q_hand_cmd = v700.limit_step(q_hand_cmd, v700.HAND_OPEN, v700.HAND_VEL_LIMIT, dt)
            base = data.xpos[wrist_bid].copy()
            shake = np.array([0.05 * math.sin(42 * age), -0.10 - 0.04 * math.sin(27 * age), 0.05 * math.sin(31 * age)])
            q_arm_des = v700.solve_arm_ik(model, data, q_arm_cmd, wrist_bid, base + shake, make_xmat(0.0), max_iter=24)
            q_arm_cmd = v700.limit_step(q_arm_cmd, q_arm_des, v700.FR3_VEL_LIMIT, dt)
            data.ctrl[:7] = q_arm_cmd
            data.ctrl[7:18] = q_hand_cmd
            mujoco.mj_step(model, data)
            render_if_due()
        hidden.add(cur)
        freeze_tools(None)
        mujoco.mj_forward(model, data)

    records = []
    step_ready(0.35)
    for drop_i, cur in enumerate(order):
        step_ready(intervals[drop_i], cur)
        grip_args, rec = catch_one(cur)
        discard(cur, grip_args)
        rec["hidden"] = True
        records.append(rec)
    step_ready(0.6)

    renderer.close()
    videos = {}
    for name, cam_frames in frames.items():
        video = out / f"front110_v704_smooth_settle_seed{args.seed}_{name}.mp4"
        imageio.mimsave(video, cam_frames, fps=args.fps, macro_block_size=16)
        videos[name] = str(video)
    summary = {
        "seed": args.seed,
        "angles_deg": angles,
        "release_order_tool_indices": order,
        "release_order_angles_deg": [angles[i] for i in order],
        "intervals_s": intervals,
        "videos": videos,
        "drops": records,
        "passed": sum(1 for r in records if r["success"]),
        "total": len(records),
        "controller": "frozen/stage4e_front110_v700_grid0p5_patch.py",
        "scene_xml": str(scene_xml),
    }
    (out / f"front110_v704_smooth_settle_seed{args.seed}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=70117)
    ap.add_argument("--num-tools", type=int, default=6)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=912)
    ap.add_argument("--prep-seconds", type=float, default=0.65)
    ap.add_argument("--settle-seconds", type=float, default=0.18)
    ap.add_argument("--catch-seconds", type=float, default=1.12)
    ap.add_argument("--discard-seconds", type=float, default=0.44)
    ap.add_argument("--out-dir", default=str(OUT))
    run_demo(ap.parse_args())


if __name__ == "__main__":
    main()
