"""cuRobo motion-planned precision coin-insertion expert for ICL051_deposit_coin."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from common.twin_runtime import (
    CLOSED_GRIP,
    OPEN_GRIP,
    TCP,
    hold_arm,
    move_arm_joints,
    move_arm_pose,
    step_sim,
)


def _wrap_deg(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0


def _select_arm_and_rots_with_curobo(
    ep,
    stand_name: str,
    bank_name: str,
    src_tcp: np.ndarray,
    lift_z: float,
    pre_slot_tcp: np.ndarray,
    insert_tcp: np.ndarray,
    stand_yaw: float,
    bank_yaw: float,
):
    ordered = sorted(
        ep.arms,
        key=lambda a: max(
            float(np.linalg.norm(src_tcp[:2] - a.kine.base[:2, 3])),
            float(np.linalg.norm(insert_tcp[:2] - a.kine.base[:2, 3])),
        ),
    )
    src_up = np.array([src_tcp[0], src_tcp[1], lift_z], dtype=float)
    pick_yaws = sorted([_wrap_deg(stand_yaw), _wrap_deg(stand_yaw + 180.0)], key=lambda y: abs(_wrap_deg(y - 90.0)))
    place_candidates = [_wrap_deg(bank_yaw + 90.0), _wrap_deg(bank_yaw - 90.0)]

    errors = []
    pick_yaw_list = []
    for dy in (0.0,):
        for base_yp in pick_yaws:
            pick_yaw_list.append(_wrap_deg(base_yp + dy))

    for arm in ordered:
        q0 = arm.robot.get_joint_positions()[arm.arm].copy()
        for pitch_pick in (90.0, 88.0):
            for yp in pick_yaw_list:
                for ypl in sorted(place_candidates, key=lambda y: abs(_wrap_deg(y - yp))):
                    r_pick = (Rotation.from_euler("z", yp, degrees=True) * Rotation.from_euler("y", pitch_pick, degrees=True)).as_matrix()
                    r_place = (Rotation.from_euler("z", ypl, degrees=True) * Rotation.from_euler("y", 90.0, degrees=True)).as_matrix()
                    q = q0.copy()
                    ik_ok = True
                    for pt, rmat in (
                        (src_up, r_pick),
                        (src_tcp, r_pick),
                        (src_up, r_pick),
                        (pre_slot_tcp, r_place),
                        (insert_tcp, r_place),
                        (pre_slot_tcp, r_place),
                    ):
                        try:
                            q = arm.kine.solve(pt - rmat @ TCP, rmat, q)
                        except RuntimeError:
                            ik_ok = False
                            break
                    if not ik_ok:
                        continue

                    q_plan = q0.copy()
                    try:
                        for phase, pt, rmat, carried, exempt in (
                            ("approach", src_up, r_pick, None, {stand_name, "coin0", bank_name}),
                            ("grasp", src_tcp, r_pick, "coin0", {"coin0", stand_name, bank_name}),
                            ("lift", src_up, r_pick, "coin0", {"coin0", stand_name, bank_name}),
                            ("pre_slot", pre_slot_tcp, r_place, "coin0", {"coin0", bank_name, stand_name}),
                            ("insert_slot", insert_tcp, r_place, "coin0", {"coin0", bank_name, stand_name}),
                            ("retreat", pre_slot_tcp, r_place, "coin0", {"coin0", bank_name, stand_name}),
                        ):
                            ep.curobo_exempt_labels = exempt
                            path = ep.curobo_backend.plan_pose(arm.index, q_plan, pt - rmat @ TCP, rmat, phase, carried)
                            q_plan = path[-1].copy()
                    except RuntimeError as exc:
                        errors.append(f"arm{arm.index}/yp{yp:.1f}/ypl{ypl:.1f}: {str(exc)[:80]}")
                        continue
                    finally:
                        ep.curobo_exempt_labels = set()
                    return arm, r_pick, r_place, {"arm": arm.index, "yaw_pick": round(yp, 2), "yaw_place": round(ypl, 2)}
    raise RuntimeError(f"No cuRobo-feasible ICL051 coin route; last={errors[-3:]}")


def run_icl051_expert(ep, recorder, rigid_objs: dict, geom_objs: dict, layout: dict, origin_joints: list[np.ndarray], mark_fn) -> dict:
    from shared_runtime.native_x5 import numpy_value

    coin_obj = rigid_objs["coin0"]
    bank_obj = geom_objs["piggy_bank"]
    stand_name = "vertical_coin_stand"
    bank_name = "piggy_bank"

    coin_p = numpy_value(coin_obj.get_world_pose()[0]).reshape(3)
    bank_p = numpy_value(bank_obj.get_world_pose()[0]).reshape(3)
    bank_q = numpy_value(bank_obj.get_world_pose()[1]).reshape(4)
    r_bank = Rotation.from_quat(np.roll(bank_q, -1)).as_matrix()
    bank_yaw = float(Rotation.from_matrix(r_bank).as_euler("xyz", degrees=True)[2])
    stand_yaw = float(layout["coin"]["stand_yaw_deg"])

    slot_world = bank_p + r_bank @ np.asarray(layout["piggy_bank"]["slot_local_xyz"], dtype=float)
    src_tcp = coin_p + np.array([0.0, 0.0, 0.0045], dtype=float)
    pre_slot_tcp = slot_world + np.array([0.0, 0.0, 0.026], dtype=float)
    insert_tcp = slot_world + np.array([0.0, 0.0, 0.007], dtype=float)
    lift_z = src_tcp[2] + 0.055

    arm, r_pick, r_place, chosen = _select_arm_and_rots_with_curobo(
        ep, stand_name, bank_name, src_tcp, lift_z, pre_slot_tcp, insert_tcp, stand_yaw, bank_yaw
    )
    ep.active_block = "coin0"
    mark_fn(f"grasp_coin:arm{arm.index}")

    ep.curobo_exempt_labels = {"coin0", stand_name, bank_name}
    move_arm_pose(ep, recorder, arm, np.array([src_tcp[0], src_tcp[1], lift_z]), r_pick, "approach", 0.65, OPEN_GRIP)
    try:
        move_arm_pose(ep, recorder, arm, src_tcp, r_pick, "grasp", 0.50, OPEN_GRIP, carried="coin0", settle_steps=14, pos_tol_m=0.006, ang_tol_deg=3.0)
        hold_arm(ep, recorder, arm, CLOSED_GRIP, seconds=0.30)
        move_arm_pose(ep, recorder, arm, src_tcp + np.array([0.0, 0.0, 0.035]), r_pick, "trial_lift", 0.35, CLOSED_GRIP, carried="coin0", settle_steps=12)
    finally:
        ep.curobo_exempt_labels = set()

    lifted_p = numpy_value(coin_obj.get_world_pose()[0]).reshape(3)
    if float(lifted_p[2] - coin_p[2]) < 0.015:
        raise RuntimeError(f"coin0: PhysX pinch failed trial lift (dz={float(lifted_p[2]-coin_p[2]):.4f}m)")

    l6_p, l6_r = arm.pose()
    rel_local = l6_r.T @ (lifted_p - l6_p)

    def _tcp_for_coin_center(target_coin_center: np.ndarray, rot_mat: np.ndarray) -> np.ndarray:
        return np.asarray(target_coin_center, dtype=float) - rot_mat @ rel_local + rot_mat @ TCP

    mark_fn("align_and_insert_coin")
    move_arm_pose(
        ep, recorder, arm,
        _tcp_for_coin_center(np.array([lifted_p[0], lifted_p[1], lift_z]), r_pick),
        r_pick, "lift", 0.42, CLOSED_GRIP, carried="coin0", settle_steps=8,
    )
    ep.curobo_exempt_labels = {"coin0", bank_name, stand_name}
    try:
        move_arm_pose(
            ep, recorder, arm,
            _tcp_for_coin_center(slot_world + np.array([0.0, 0.0, 0.026]), r_place),
            r_place, "pre_slot", 0.75, CLOSED_GRIP, carried="coin0", settle_steps=16,
            pos_tol_m=0.004, ang_tol_deg=2.5,
        )
        move_arm_pose(
            ep, recorder, arm,
            _tcp_for_coin_center(slot_world + np.array([0.0, 0.0, 0.007]), r_place),
            r_place, "insert_slot", 0.65, CLOSED_GRIP, carried="coin0", settle_steps=16,
            pos_tol_m=0.004, ang_tol_deg=2.5,
        )
        hold_arm(ep, recorder, arm, OPEN_GRIP, seconds=0.35)
        move_arm_pose(
            ep, recorder, arm,
            _tcp_for_coin_center(slot_world + np.array([0.0, 0.0, 0.045]), r_place),
            r_place, "retreat", 0.42, OPEN_GRIP, carried="coin0", settle_steps=8,
        )
    finally:
        ep.curobo_exempt_labels = set()

    ep.active_block = None
    mark_fn(f"return_origin_arm_{arm.index}")
    move_arm_joints(ep, recorder, arm, origin_joints[arm.index], phase="return_origin", seconds=0.75)

    for a, q0 in zip(ep.arms, origin_joints):
        a.command(q0.copy(), OPEN_GRIP)
    for _ in range(max(1, int(round(1.0 / ep.physics_dt)))):
        step_sim(ep, recorder)

    return chosen
