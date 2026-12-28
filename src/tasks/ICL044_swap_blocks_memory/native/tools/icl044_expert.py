"""cuRobo motion-planned 3-step temp-spot swap expert for ICL044_swap_blocks_memory.

Matches the single-handed 3-step swap topology of the 75 human ego videos:
  1. Move block_a -> temp_staging_xy (preserving yaw_a)
  2. Move block_b -> block_a initial_xy (preserving yaw_b)
  3. Move block_a -> block_b initial_xy (preserving yaw_a)
  4. Return active arm(s) to origin and verify physical stability + swap contract.

Uses CPU IK screening followed by full-route cuRobo preflight before touching the block,
ordering face-aligned wrist yaws closest to +90 deg (natural forward X5 wrist pose).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from common.twin_runtime import (
    CLOSED_GRIP,
    OPEN_GRIP,
    TABLETOP_Z,
    TCP,
    hold_arm,
    move_arm_joints,
    move_arm_pose,
    step_sim,
)


def _wrap_deg(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0


def _cube_yaw_deg(quat_wxyz) -> float:
    w, x, y, z = [float(v) for v in quat_wxyz]
    return float(Rotation.from_quat([x, y, z, w]).as_euler("xyz", degrees=True)[2])


def _select_arm_and_grasp_rot_with_curobo(
    ep,
    block_name: str,
    src_tcp: np.ndarray,
    dst_tcp: np.ndarray,
    lift_z: float,
    cube_yaw_deg: float,
):
    """Screen (arm, pitch, face-aligned yaw) with CPU IK AND verify full route with cuRobo."""
    arms = ep.arms
    ordered = sorted(
        arms,
        key=lambda a: max(
            float(np.linalg.norm(src_tcp[:2] - a.kine.base[:2, 3])),
            float(np.linalg.norm(dst_tcp[:2] - a.kine.base[:2, 3])),
        ),
    )
    # Face-aligned yaws ordered closest to +90 deg (natural wrist pose for +Y-facing X5!)
    face_yaws = sorted(
        [_wrap_deg(cube_yaw_deg + k) for k in (0.0, 90.0, -90.0, 180.0)],
        key=lambda y: abs(_wrap_deg(y - 90.0)),
    )
    pitches = (90.0, 75.0, 60.0, 45.0)
    src_up = np.array([src_tcp[0], src_tcp[1], lift_z], dtype=float)
    dst_up = np.array([dst_tcp[0], dst_tcp[1], lift_z], dtype=float)

    errors = []
    for pitch in pitches:
        for arm in ordered:
            q0 = arm.robot.get_joint_positions()[arm.arm].copy()
            for yaw in face_yaws:
                rot = (
                    Rotation.from_euler("z", yaw, degrees=True)
                    * Rotation.from_euler("y", pitch, degrees=True)
                ).as_matrix()
                # Fast CPU IK screening
                q = q0.copy()
                ik_ok = True
                for pt in (src_up, src_tcp, src_up, dst_up, dst_tcp, dst_up):
                    try:
                        q = arm.kine.solve(pt - rot @ TCP, rot, q)
                    except RuntimeError:
                        ik_ok = False
                        break
                if not ik_ok:
                    continue

                # Full cuRobo route preflight before moving robot
                q_plan = q0.copy()
                try:
                    for phase, pt, carried in (
                        ("approach", src_up, None),
                        ("grasp", src_tcp, block_name),
                        ("lift", src_up, block_name),
                        ("transfer", dst_up, block_name),
                        ("place", dst_tcp, block_name),
                        ("retreat", dst_up, block_name),
                    ):
                        path = ep.curobo_backend.plan_pose(
                            arm.index, q_plan, pt - rot @ TCP, rot, phase, carried
                        )
                        q_plan = path[-1].copy()
                except RuntimeError as exc:
                    errors.append(f"arm{arm.index}/p{pitch}/y{yaw:.1f}: {str(exc)[:80]}")
                    continue
                return arm, rot, {"arm": arm.index, "pitch_deg": pitch, "yaw_deg": round(yaw, 2)}

    raise RuntimeError(
        f"No cuRobo-feasible face-aligned grasp for {block_name} src={src_tcp.tolist()} -> dst={dst_tcp.tolist()}; last={errors[-3:]}"
    )


def _execute_single_pick_place(
    ep,
    recorder,
    objects: dict,
    block_name: str,
    block_extents: list[float],
    dst_xy: list[float],
    origin_joints: list[np.ndarray],
    active_arm_idx: list[int | None],
    mark_fn,
):
    from shared_runtime.native_x5 import numpy_value

    obj = objects[block_name]
    cur_p = numpy_value(obj.get_world_pose()[0]).reshape(3)
    cur_q = numpy_value(obj.get_world_pose()[1]).reshape(4)
    cube_yaw = _cube_yaw_deg(cur_q)
    half_h = float(block_extents[2]) * 0.5

    # +4 mm Z clearance avoids fingertips scraping table while securely gripping 35 mm cube
    src_tcp = np.array([cur_p[0], cur_p[1], cur_p[2] + 0.004], dtype=float)
    dst_tcp = np.array([float(dst_xy[0]), float(dst_xy[1]), TABLETOP_Z + half_h + 0.005], dtype=float)
    lift_z = max(src_tcp[2], dst_tcp[2]) + 0.068

    # First ensure previously active arm (if any) is back at origin before cuRobo screening
    prev = active_arm_idx[0]
    if prev is not None:
        mark_fn(f"return_prev_arm_{prev}")
        move_arm_joints(ep, recorder, ep.arms[prev], origin_joints[prev], phase="return_origin", seconds=0.75)
        active_arm_idx[0] = None

    arm, rot, chosen_meta = _select_arm_and_grasp_rot_with_curobo(
        ep, block_name, src_tcp, dst_tcp, lift_z, cube_yaw
    )
    active_arm_idx[0] = arm.index
    ep.active_block = block_name
    mark_fn(f"pick_place:{block_name}:arm{arm.index}:p{chosen_meta['pitch_deg']}:y{chosen_meta['yaw_deg']}")

    # 1. Approach above source -> descend -> close gripper
    move_arm_pose(ep, recorder, arm, np.array([src_tcp[0], src_tcp[1], lift_z]), rot, "approach", 0.70, OPEN_GRIP)
    move_arm_pose(ep, recorder, arm, src_tcp, rot, "grasp", 0.45, OPEN_GRIP, carried=block_name, settle_steps=10)
    hold_arm(ep, recorder, arm, CLOSED_GRIP, seconds=0.25)

    # 2. Physical trial lift (+25 mm) to verify real PhysX grasp
    trial_tcp = src_tcp + np.array([0.0, 0.0, 0.025])
    move_arm_pose(ep, recorder, arm, trial_tcp, rot, "trial_lift", 0.30, CLOSED_GRIP, carried=block_name, settle_steps=10)
    lifted_p = numpy_value(obj.get_world_pose()[0]).reshape(3)
    if float(lifted_p[2] - cur_p[2]) < 0.010:
        raise RuntimeError(
            f"{block_name}: PhysX grasp failed trial lift (delta_z={float(lifted_p[2]-cur_p[2]):.4f} m)"
        )

    # Measure actual block-to-link6 offset to cancel any tiny slip on placement
    actual_l6_p, _ = arm.pose()
    rel_world = lifted_p - actual_l6_p

    def _tcp_for_block_center(target_center: np.ndarray) -> np.ndarray:
        return np.asarray(target_center, dtype=float) - rel_world + rot @ TCP

    target_center = np.array([float(dst_xy[0]), float(dst_xy[1]), TABLETOP_Z + half_h + 0.002], dtype=float)

    # 3. Lift -> Transfer -> Place (same orientation `rot` preserves exact cube yaw!)
    move_arm_pose(
        ep, recorder, arm,
        _tcp_for_block_center(np.array([lifted_p[0], lifted_p[1], lift_z])),
        rot, "lift", 0.38, CLOSED_GRIP, carried=block_name, settle_steps=8,
    )
    move_arm_pose(
        ep, recorder, arm,
        _tcp_for_block_center(np.array([target_center[0], target_center[1], lift_z])),
        rot, "transfer", 0.70, CLOSED_GRIP, carried=block_name, settle_steps=10,
    )
    move_arm_pose(
        ep, recorder, arm,
        _tcp_for_block_center(target_center),
        rot, "place", 0.50, CLOSED_GRIP, carried=block_name, settle_steps=12,
    )

    # 4. Open gripper & retreat vertically
    hold_arm(ep, recorder, arm, OPEN_GRIP, seconds=0.22)
    move_arm_pose(
        ep, recorder, arm,
        _tcp_for_block_center(np.array([target_center[0], target_center[1], lift_z])),
        rot, "retreat", 0.42, OPEN_GRIP, carried=block_name, settle_steps=8,
    )
    ep.active_block = None
    return chosen_meta


def run_icl044_swap_expert(ep, recorder, objects: dict, layout: dict, origin_joints: list[np.ndarray], mark_fn) -> dict:
    """Execute the 3-step swap via temp_staging_xy and return all arms to origin."""
    blocks = {b["name"]: b for b in layout["blocks"]}
    temp_xy = list(layout.get("temp_staging_xy") or layout["temp_spot_xy"])
    active_arm_idx: list[int | None] = [None]
    steps_meta = []

    steps_meta.append({
        "step": 1, "block": "block_a", "dst_xy": temp_xy,
        "meta": _execute_single_pick_place(
            ep, recorder, objects, "block_a", blocks["block_a"]["extents_m"],
            temp_xy, origin_joints, active_arm_idx, mark_fn,
        ),
    })
    steps_meta.append({
        "step": 2, "block": "block_b", "dst_xy": blocks["block_b"]["target_xy"],
        "meta": _execute_single_pick_place(
            ep, recorder, objects, "block_b", blocks["block_b"]["extents_m"],
            blocks["block_b"]["target_xy"], origin_joints, active_arm_idx, mark_fn,
        ),
    })
    steps_meta.append({
        "step": 3, "block": "block_a", "dst_xy": blocks["block_a"]["target_xy"],
        "meta": _execute_single_pick_place(
            ep, recorder, objects, "block_a", blocks["block_a"]["extents_m"],
            blocks["block_a"]["target_xy"], origin_joints, active_arm_idx, mark_fn,
        ),
    })

    if active_arm_idx[0] is not None:
        idx = active_arm_idx[0]
        mark_fn(f"final_return_origin_arm_{idx}")
        move_arm_joints(ep, recorder, ep.arms[idx], origin_joints[idx], phase="return_origin", seconds=0.75)
        active_arm_idx[0] = None

    for arm, q0 in zip(ep.arms, origin_joints):
        arm.command(q0.copy(), OPEN_GRIP)
    for _ in range(max(1, int(round(1.0 / ep.physics_dt)))):
        step_sim(ep, recorder)

    return {"swap_steps": steps_meta}
