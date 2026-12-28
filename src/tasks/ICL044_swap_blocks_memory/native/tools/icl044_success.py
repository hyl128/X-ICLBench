"""Strict success contract for ICL044_swap_blocks_memory."""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation

CONTRACT_VERSION = "icl044_swap_blocks_memory_v1"
DEFAULT_POS_TOL_M = 0.030
DEFAULT_Z_TOL_M = 0.008
DEFAULT_TILT_MAX_DEG = 15.0
DEFAULT_YAW_TOL_DEG = 15.0
DEFAULT_MAX_LIN_SPEED = 0.015
DEFAULT_MAX_ANG_SPEED = 0.20


def _wrap_deg(angle_deg: float, period: float = 360.0) -> float:
    half = period * 0.5
    return ((angle_deg + half) % period) - half


def quat_wxyz_to_tilt_and_yaw_deg(quat_wxyz) -> tuple[float, float]:
    w, x, y, z = [float(v) for v in quat_wxyz]
    rot = Rotation.from_quat([x, y, z, w])
    z_axis = rot.as_matrix()[:, 2]
    cos_tilt = max(-1.0, min(1.0, float(z_axis[2])))
    tilt_deg = math.degrees(math.acos(cos_tilt))
    yaw_deg = float(rot.as_euler("xyz", degrees=True)[2])
    return tilt_deg, yaw_deg


def evaluate_swap(
    final_states: dict[str, dict],
    layout: dict,
    *,
    robot_back_to_origin: bool = True,
    pos_tol_m: float = DEFAULT_POS_TOL_M,
    z_tol_m: float = DEFAULT_Z_TOL_M,
    tilt_max_deg: float = DEFAULT_TILT_MAX_DEG,
    yaw_tol_deg: float = DEFAULT_YAW_TOL_DEG,
    strict_360_yaw: bool = False,
) -> dict:
    """Evaluate final physical states of block_a and block_b against swap+orientation contract.

    final_states[name] expects:
      - pos: [x, y, z]
      - quat_wxyz: [w, x, y, z]
      - lin_vel (optional): [vx, vy, vz]
      - ang_vel (optional): [wx, wy, wz]
    """
    failures: list[str] = []
    details: dict[str, dict] = {}
    table_z = float(layout.get("tabletop_z", 0.765))

    for b in layout["blocks"]:
        name = b["name"]
        if name not in final_states:
            failures.append(f"{name}:missing_state")
            continue
        st = final_states[name]
        pos = [float(v) for v in st["pos"]]
        quat = [float(v) for v in st["quat_wxyz"]]
        tx, ty = b["target_xy"]
        expected_z = table_z + float(b["extents_m"][2]) * 0.5
        xy_err = math.hypot(pos[0] - tx, pos[1] - ty)
        z_err = abs(pos[2] - expected_z)
        tilt_deg, yaw_deg = quat_wxyz_to_tilt_and_yaw_deg(quat)
        target_yaw = float(b["target_yaw_deg"])
        yaw_err_360 = abs(_wrap_deg(yaw_deg - target_yaw, 360.0))
        yaw_err_mod90 = abs(_wrap_deg(yaw_deg - target_yaw, 90.0))
        yaw_err = yaw_err_360 if strict_360_yaw else yaw_err_mod90

        lin_speed = float(np.linalg.norm(st.get("lin_vel", [0.0, 0.0, 0.0])))
        ang_speed = float(np.linalg.norm(st.get("ang_vel", [0.0, 0.0, 0.0])))

        if xy_err > pos_tol_m:
            failures.append(f"{name}:xy_error={xy_err:.4f}m>{pos_tol_m:.4f}m")
        if z_err > z_tol_m:
            failures.append(f"{name}:z_error={z_err:.4f}m>{z_tol_m:.4f}m")
        if tilt_deg > tilt_max_deg:
            failures.append(f"{name}:tilt={tilt_deg:.2f}deg>{tilt_max_deg:.2f}deg")
        if yaw_err > yaw_tol_deg:
            failures.append(f"{name}:yaw_err={yaw_err:.2f}deg>{yaw_tol_deg:.2f}deg")
        if lin_speed > DEFAULT_MAX_LIN_SPEED:
            failures.append(f"{name}:lin_speed={lin_speed:.4f}>{DEFAULT_MAX_LIN_SPEED}")
        if ang_speed > DEFAULT_MAX_ANG_SPEED:
            failures.append(f"{name}:ang_speed={ang_speed:.4f}>{DEFAULT_MAX_ANG_SPEED}")

        details[name] = {
            "xy_error_m": round(xy_err, 5),
            "z_error_m": round(z_err, 5),
            "tilt_deg": round(tilt_deg, 3),
            "measured_yaw_deg": round(yaw_deg, 3),
            "target_yaw_deg": round(target_yaw, 3),
            "yaw_err_mod90_deg": round(yaw_err_mod90, 3),
            "yaw_err_360_deg": round(yaw_err_360, 3),
            "lin_speed": round(lin_speed, 5),
            "ang_speed": round(ang_speed, 5),
        }

    if not robot_back_to_origin:
        failures.append("robot:not_back_to_origin")

    return {
        "contract_version": CONTRACT_VERSION,
        "success": len(failures) == 0,
        "failure_reasons": failures,
        "blocks": details,
        "robot_back_to_origin": bool(robot_back_to_origin),
    }
