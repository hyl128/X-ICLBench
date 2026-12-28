"""cuRobo motion-planned expert for ICL055_play_stacking_toy (5-column multi-peg insertion).

Uses CPU IK + full-route cuRobo preflight before moving, aligns wrist yaw closest to +90 deg
for natural X5 posture, compensates measured grasp offset in the rotated frame, and performs
guided vertical multi-peg insertion.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from common.twin_runtime import (
    CLOSED_GRIP,
    OPEN_GRIP,
    TCP,
    hold_arm,
    move_arm_joints,
    execute_joint_path,
    move_arm_pose,
    step_sim,
)


def _wrap_deg(angle_deg: float, period: float = 360.0) -> float:
    half = period * 0.5
    return ((angle_deg + half) % period) - half


def _piece_yaw_deg(quat_wxyz) -> float:
    w, x, y, z = [float(v) for v in quat_wxyz]
    return float(Rotation.from_quat([x, y, z, w]).as_euler("xyz", degrees=True)[2])


def _grasp_yaw_offsets_for_shape(shape: str) -> list[float]:
    if shape == "rect":
        return [90.0, -90.0]
    if shape == "square":
        return [90.0, 0.0, -90.0, 180.0]
    if shape == "triangle":
        return [0.0, 120.0, -120.0, 180.0, 60.0, -60.0]
    if shape == "pentagon":
        return [0.0, 72.0, -72.0, 144.0, -144.0]
    return [90.0, 0.0, 45.0, -45.0, -90.0, 135.0, -135.0, 180.0]



def _straight_vertical_move(ep, recorder, arm, start_tcp: np.ndarray, end_tcp: np.ndarray, rot_mat: np.ndarray, seconds: float, grip: float, n_pts: int = 8, settle_steps: int = 12) -> bool:
    """Execute a pure vertical Cartesian path via continuous IK seeding (0.0mm lateral peg-slam!)."""
    q_cur = arm.robot.get_joint_positions()[arm.arm].copy()
    waypoints = [q_cur.copy()]
    for k in range(1, n_pts + 1):
        alpha = k / float(n_pts)
        pt = start_tcp * (1.0 - alpha) + end_tcp * alpha
        try:
            q_next = arm.kine.solve(pt - rot_mat @ TCP, rot_mat, q_cur)
        except RuntimeError:
            return False
        if float(np.max(np.abs(q_next - q_cur))) > 0.45:
            return False
        waypoints.append(q_next.copy())
        q_cur = q_next
    execute_joint_path(ep, recorder, arm, np.asarray(waypoints, dtype=float), seconds, grip, settle_steps=settle_steps)
    return True

def _select_arm_and_rots_with_curobo(
    ep,
    piece_name: str,
    base_name: str,
    shape: str,
    src_tcp: np.ndarray,
    lift_z: float,
    pre_insert_tcp: np.ndarray,
    insert_tcp: np.ndarray,
    piece_yaw: float,
    delta_yaw: float,
):
    ordered = sorted(
        ep.arms,
        key=lambda a: max(
            float(np.linalg.norm(src_tcp[:2] - a.kine.base[:2, 3])),
            float(np.linalg.norm(insert_tcp[:2] - a.kine.base[:2, 3])),
        ),
    )
    src_up = np.array([src_tcp[0], src_tcp[1], lift_z], dtype=float)
    offs = sorted(
        _grasp_yaw_offsets_for_shape(shape),
        key=lambda off: abs(_wrap_deg(piece_yaw + off - 90.0, 360.0)),
    )
    errors = []
    for arm in ordered:
        q0 = arm.robot.get_joint_positions()[arm.arm].copy()
        for off in offs:
            yaw_pick = _wrap_deg(piece_yaw + off, 360.0)
            yaw_place = _wrap_deg(yaw_pick + delta_yaw, 360.0)
            r_pick = (Rotation.from_euler("z", yaw_pick, degrees=True) * Rotation.from_euler("y", 90.0, degrees=True)).as_matrix()
            r_place = (Rotation.from_euler("z", yaw_place, degrees=True) * Rotation.from_euler("y", 90.0, degrees=True)).as_matrix()
            q = q0.copy()
            ik_ok = True
            for pt, rmat in (
                (src_up, r_pick),
                (src_tcp, r_pick),
                (src_up, r_pick),
                (pre_insert_tcp, r_place),
                (insert_tcp, r_place),
                (pre_insert_tcp, r_place),
            ):
                try:
                    q = arm.kine.solve(pt - rmat @ TCP, rmat, q)
                except RuntimeError:
                    ik_ok = False
                    break
            if not ik_ok:
                continue

            # Full cuRobo route preflight
            q_plan = q0.copy()
            try:
                near_pick = {piece_name, base_name} | set(getattr(ep, 'all_piece_names', set())) | set(getattr(ep, 'near_pick_exempt', set()))
                for phase, pt, rmat, carried, exempt in (
                    ("approach", src_up, r_pick, None, near_pick),
                    ("grasp", src_tcp, r_pick, piece_name, near_pick),
                    ("lift", src_up, r_pick, piece_name, near_pick),
                    ("pre_insert", pre_insert_tcp, r_place, piece_name, {piece_name, base_name} | set(getattr(ep, 'all_piece_names', set())) | set(getattr(ep, 'placed_piece_names', set()))),
                    ("insert_plunge", insert_tcp, r_place, piece_name, {piece_name, base_name} | set(getattr(ep, 'all_piece_names', set())) | set(getattr(ep, 'placed_piece_names', set()))),
                    ("retreat", pre_insert_tcp, r_place, piece_name, {piece_name, base_name} | set(getattr(ep, 'all_piece_names', set())) | set(getattr(ep, 'placed_piece_names', set()))),
                ):
                    ep.curobo_exempt_labels = exempt
                    path = ep.curobo_backend.plan_pose(arm.index, q_plan, pt - rmat @ TCP, rmat, phase, carried)
                    q_plan = path[-1].copy()
            except RuntimeError as exc:
                errors.append(f"arm{arm.index}/y{yaw_pick:.1f}: {str(exc)[:80]}")
                continue
            finally:
                ep.curobo_exempt_labels = set()
            return arm, r_pick, r_place, {"arm": arm.index, "yaw_pick": round(yaw_pick, 2), "yaw_place": round(yaw_place, 2)}
    raise RuntimeError(f"No cuRobo-feasible vertical grasp/insert for {piece_name}; last={errors[-3:]}")



def _find_staging_xy(layout: dict, objects: dict, base_name: str, moving_name: str, placed_names: set[str], cur_p: np.ndarray, tx: float, ty: float) -> tuple[float, float] | None:
    from shared_runtime.native_x5 import numpy_value
    from tools.icl055_layout import _point_clear_of_base
    base_obj = objects.get(base_name)
    if base_obj is not None:
        bp = numpy_value(base_obj.get_world_pose()[0]).reshape(3)
        bq = numpy_value(base_obj.get_world_pose()[1]).reshape(4)
        byaw = float(Rotation.from_quat(np.roll(bq, -1)).as_euler("xyz", degrees=True)[2])
        bx, by = float(bp[0]), float(bp[1])
    else:
        bx, by = layout["base"]["initial_xy"]
        byaw = float(layout["base"]["initial_yaw_deg"])
    other_pts = []
    for pc in layout["pieces"]:
        nm = pc["name"]
        if nm == moving_name or nm in placed_names:
            continue
        op = numpy_value(objects[nm].get_world_pose()[0]).reshape(3)
        other_pts.append((float(op[0]), float(op[1])))
    cands = [
        (0.00, -0.23), (0.00, -0.19), (-0.04, -0.23), (0.04, -0.23),
        (0.00, -0.26), (-0.05, -0.19), (0.05, -0.19), (-0.06, -0.25), (0.06, -0.25),
        (0.00, -0.14), (-0.05, -0.14), (0.05, -0.14),
    ]
    for sx, sy in cands:
        if not _point_clear_of_base(sx, sy, bx, by, byaw, pad=0.048):
            continue
        if any(math.hypot(sx - ox, sy - oy) < 0.056 for ox, oy in other_pts):
            continue
        return sx, sy
    return None


def _handover_piece_to_staging(ep, recorder, obj, name: str, base_name: str, shape: str, cur_p: np.ndarray, piece_yaw: float, sx: float, sy: float, origin_joints: list[np.ndarray], mark_fn) -> None:
    from shared_runtime.native_x5 import numpy_value
    src_tcp = np.array([cur_p[0], cur_p[1], cur_p[2] + 0.0010], dtype=float)
    dst_tcp = np.array([sx, sy, cur_p[2] + 0.005], dtype=float)
    lift_z = cur_p[2] + 0.075
    dst_up = np.array([sx, sy, lift_z], dtype=float)
    arm, r_pick, r_place, chosen = _select_arm_and_rots_with_curobo(
        ep, name, base_name, shape, src_tcp, lift_z, dst_up, dst_tcp, piece_yaw, 0.0
    )
    ep.active_block = name
    mark_fn(f"handover_stage:{name}:arm{arm.index}->({sx:.2f},{sy:.2f})")
    ep.curobo_exempt_labels = {name, base_name} | set(getattr(ep, "all_piece_names", set())) | set(getattr(ep, "near_pick_exempt", set()))
    move_arm_pose(ep, recorder, arm, np.array([src_tcp[0], src_tcp[1], lift_z]), r_pick, "approach", 0.60, OPEN_GRIP)
    move_arm_pose(ep, recorder, arm, src_tcp, r_pick, "grasp", 0.42, OPEN_GRIP, carried=name, settle_steps=10)
    hold_arm(ep, recorder, arm, CLOSED_GRIP, seconds=0.22)
    move_arm_pose(ep, recorder, arm, src_tcp + np.array([0.0, 0.0, 0.025]), r_pick, "trial_lift", 0.28, CLOSED_GRIP, carried=name, settle_steps=10)
    lifted_p = numpy_value(obj.get_world_pose()[0]).reshape(3)
    if float(lifted_p[2] - cur_p[2]) < 0.010:
        raise RuntimeError(f"{name}: PhysX grasp failed during handover trial lift")
    move_arm_pose(ep, recorder, arm, np.array([lifted_p[0], lifted_p[1], lift_z]), r_pick, "lift", 0.35, CLOSED_GRIP, carried=name, settle_steps=8)
    move_arm_pose(ep, recorder, arm, dst_up, r_place, "stage_above", 0.60, CLOSED_GRIP, carried=name, settle_steps=10, pos_tol_m=0.025, ang_tol_deg=14.0)
    move_arm_pose(ep, recorder, arm, dst_tcp, r_place, "stage_place", 0.45, CLOSED_GRIP, carried=name, settle_steps=10)
    hold_arm(ep, recorder, arm, OPEN_GRIP, seconds=0.22)
    move_arm_pose(ep, recorder, arm, dst_up, r_place, "stage_retreat", 0.38, OPEN_GRIP, carried=name, settle_steps=8)
    ep.curobo_exempt_labels = set()
    move_arm_joints(ep, recorder, arm, origin_joints[arm.index], phase="return_origin", seconds=0.75)
    ep.active_block = None

def run_icl055_expert(ep, recorder, objects: dict, layout: dict, origin_joints: list[np.ndarray], mark_fn) -> dict:
    from shared_runtime.native_x5 import numpy_value

    peg_top_z = float(layout["base"]["peg_top_z_world"])
    base_name = layout["base"]["name"]
    active_arm_idx: list[int | None] = [None]
    piece_logs = []
    placed_names: set[str] = set()
    ep.all_piece_names = {pc['name'] for pc in layout['pieces']}

    for piece in layout["pieces"]:
        name = piece["name"]
        shape = piece["shape"]
        obj = objects[name]
        cur_p = numpy_value(obj.get_world_pose()[0]).reshape(3)
        cur_q = numpy_value(obj.get_world_pose()[1]).reshape(4)
        piece_yaw = _piece_yaw_deg(cur_q)
        # Read live base pose before each insertion in case previous piece shifted the base slightly
        from tools.build_montessori_assets import BASE_H, COLUMN_XS, PIECE_THICKNESS
        base_obj = objects.get(base_name)
        if base_obj is not None:
            bp = numpy_value(base_obj.get_world_pose()[0]).reshape(3)
            bq = numpy_value(base_obj.get_world_pose()[1]).reshape(4)
            r_base = Rotation.from_quat(np.roll(bq, -1)).as_matrix()
            target_yaw = float(Rotation.from_matrix(r_base).as_euler("xyz", degrees=True)[2])
            lvl = int(piece.get("stack_level", 0))
            col_w = bp + r_base @ np.array([COLUMN_XS[int(piece["col_idx"])], 0.0, BASE_H + (lvl + 0.5) * PIECE_THICKNESS])
            tx, ty, tz_seated = float(col_w[0]), float(col_w[1]), float(col_w[2])
        else:
            target_yaw = float(piece["target_yaw_deg"])
            tx, ty = piece["target_xy"]
            tz_seated = float(piece["target_z"])
        sym = float(piece["symmetry_deg"])
        delta_yaw = 0.0 if shape == "circle" else _wrap_deg(target_yaw - piece_yaw, sym)

        src_tcp = np.array([cur_p[0], cur_p[1], cur_p[2] + 0.0010], dtype=float)
        z_pre_insert = peg_top_z + float(piece["extents_m"][2]) * 0.5 + 0.012
        z_insert = tz_seated + 0.006
        pre_insert_tcp = np.array([tx, ty, z_pre_insert], dtype=float)
        insert_tcp = np.array([tx, ty, z_insert], dtype=float)
        lift_z = max(src_tcp[2] + 0.060, z_pre_insert)

        # Return previous arm to origin BEFORE cuRobo preflight so workspace is open
        prev = active_arm_idx[0]
        if prev is not None:
            mark_fn(f"return_prev_arm_{prev}")
            move_arm_joints(ep, recorder, ep.arms[prev], origin_joints[prev], phase="return_origin", seconds=0.75)
            active_arm_idx[0] = None

        near_lbls = {name, base_name}
        for _pc in layout["pieces"]:
            _nm = _pc["name"]
            if _nm == name or _nm in placed_names:
                continue
            _op = numpy_value(objects[_nm].get_world_pose()[0]).reshape(3)
            if math.hypot(float(_op[0] - cur_p[0]), float(_op[1] - cur_p[1])) < 0.12:
                near_lbls.add(_nm)
        ep.near_pick_exempt = near_lbls
        try:
            arm, r_pick, r_place, chosen = _select_arm_and_rots_with_curobo(
                ep, name, base_name, shape, src_tcp, lift_z, pre_insert_tcp, insert_tcp, piece_yaw, delta_yaw
            )
        except RuntimeError:
            stage_xy = _find_staging_xy(layout, objects, base_name, name, placed_names, cur_p, tx, ty)
            if stage_xy is None:
                raise
            _handover_piece_to_staging(ep, recorder, obj, name, base_name, shape, cur_p, piece_yaw, stage_xy[0], stage_xy[1], origin_joints, mark_fn)
            cur_p = numpy_value(obj.get_world_pose()[0]).reshape(3)
            cur_q = numpy_value(obj.get_world_pose()[1]).reshape(4)
            piece_yaw = _piece_yaw_deg(cur_q)
            delta_yaw = 0.0 if shape == "circle" else _wrap_deg(target_yaw - piece_yaw, sym)
            src_tcp = np.array([cur_p[0], cur_p[1], cur_p[2] + 0.0010], dtype=float)
            arm, r_pick, r_place, chosen = _select_arm_and_rots_with_curobo(
                ep, name, base_name, shape, src_tcp, lift_z, pre_insert_tcp, insert_tcp, piece_yaw, delta_yaw
            )
        active_arm_idx[0] = arm.index
        ep.active_block = name
        mark_fn(f"insert:{name}:arm{arm.index}:dyaw={delta_yaw:.1f}")

        ep.curobo_exempt_labels = {name, base_name} | set(getattr(ep, "all_piece_names", set())) | set(getattr(ep, "near_pick_exempt", set()))
        try:
            move_arm_pose(ep, recorder, arm, np.array([src_tcp[0], src_tcp[1], lift_z]), r_pick, "approach", 0.65, OPEN_GRIP)
            move_arm_pose(ep, recorder, arm, src_tcp, r_pick, "grasp", 0.45, OPEN_GRIP, carried=name, settle_steps=10)
            hold_arm(ep, recorder, arm, CLOSED_GRIP, seconds=0.38)
            move_arm_pose(ep, recorder, arm, src_tcp + np.array([0.0, 0.0, 0.025]), r_pick, "trial_lift", 0.30, CLOSED_GRIP, carried=name, settle_steps=10)
        finally:
            ep.curobo_exempt_labels = set()
        lifted_p = numpy_value(obj.get_world_pose()[0]).reshape(3)
        if float(lifted_p[2] - cur_p[2]) < 0.010:
            raise RuntimeError(f"{name}: PhysX grasp failed trial lift (dz={float(lifted_p[2]-cur_p[2]):.4f}m)")

        actual_l6_p, actual_l6_r = arm.pose()
        rel_local = actual_l6_r.T @ (lifted_p - actual_l6_p)
        # Re-read LIVE piece yaw after gripper pinch (triangles/rects can rotate 10-25deg during pinch!)
        # and adjust r_place so the piece holes stay 0.0deg aligned with the target pegs!
        if shape != "circle":
            lifted_q = numpy_value(obj.get_world_pose()[1]).reshape(4)
            live_piece_yaw = _piece_yaw_deg(lifted_q)
            yaw_slip_deg = _wrap_deg(live_piece_yaw - piece_yaw, sym)
            if abs(yaw_slip_deg) > 1.5:
                r_place = Rotation.from_euler("z", -yaw_slip_deg, degrees=True).as_matrix() @ r_place

        def _tcp_for_piece_center(target_center: np.ndarray, rot_mat: np.ndarray) -> np.ndarray:
            return np.asarray(target_center, dtype=float) - rot_mat @ rel_local + rot_mat @ TCP

        move_arm_pose(
            ep, recorder, arm,
            _tcp_for_piece_center(np.array([lifted_p[0], lifted_p[1], lift_z]), r_pick),
            r_pick, "lift", 0.35, CLOSED_GRIP, carried=name, settle_steps=8,
        )
        ep.curobo_exempt_labels = {name, base_name} | set(getattr(ep, 'all_piece_names', set())) | placed_names
        try:
            move_arm_pose(
                ep, recorder, arm,
                _tcp_for_piece_center(np.array([tx, ty, z_pre_insert]), r_place),
                r_place, "pre_insert", 0.70, CLOSED_GRIP, carried=name, settle_steps=14,
                pos_tol_m=0.015, ang_tol_deg=8.5,
            )
            tcp_pre = _tcp_for_piece_center(np.array([tx, ty, z_pre_insert]), r_place)
            tcp_ins = _tcp_for_piece_center(np.array([tx, ty, z_insert]), r_place)
            if not _straight_vertical_move(ep, recorder, arm, tcp_pre, tcp_ins, r_place, 0.70, CLOSED_GRIP, n_pts=10, settle_steps=14):
                move_arm_pose(
                    ep, recorder, arm, tcp_ins, r_place, "insert_plunge", 0.65, CLOSED_GRIP, carried=name, settle_steps=14,
                    pos_tol_m=0.012, ang_tol_deg=6.0,
                )
            hold_arm(ep, recorder, arm, OPEN_GRIP, seconds=0.28)
            if not _straight_vertical_move(ep, recorder, arm, tcp_ins, tcp_pre, r_place, 0.45, OPEN_GRIP, n_pts=8, settle_steps=8):
                move_arm_pose(
                    ep, recorder, arm, tcp_pre, r_place, "retreat", 0.42, OPEN_GRIP, carried=name, settle_steps=8,
                )
        finally:
            ep.curobo_exempt_labels = set()

        ep.active_block = None
        placed_names.add(name)
        ep.placed_piece_names = set(placed_names)
        piece_logs.append({"piece": name, "delta_yaw_deg": round(delta_yaw, 2), **chosen})

    if active_arm_idx[0] is not None:
        idx = active_arm_idx[0]
        mark_fn(f"final_return_origin_arm_{idx}")
        move_arm_joints(ep, recorder, ep.arms[idx], origin_joints[idx], phase="return_origin", seconds=0.75)

    for arm, q0 in zip(ep.arms, origin_joints):
        arm.command(q0.copy(), OPEN_GRIP)
    for _ in range(max(1, int(round(1.0 / ep.physics_dt)))):
        step_sim(ep, recorder)

    return {"pieces": piece_logs}
