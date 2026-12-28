"""Strict success contract for ICL055_play_stacking_toy (5-column multi-peg Montessori)."""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation

from tools.build_montessori_assets import (
    BASE_H,
    COLUMN_XS,
    PEG_HEIGHT_ABOVE,
    PIECE_THICKNESS,
)

CONTRACT_VERSION = "icl055_montessori_5col_v1"
DEFAULT_XY_TOL_M = 0.008      # Piece must be physically seated over its pegs (relative to live base)
DEFAULT_Z_TOL_M = 0.008       # Must sit flush on the slab, not balanced on top of pegs
DEFAULT_TILT_MAX_DEG = 12.0
DEFAULT_YAW_TOL_DEG = 15.0
DEFAULT_MAX_LIN_SPEED = 0.035


def _wrap_deg(angle_deg: float, period: float) -> float:
    half = period * 0.5
    return ((angle_deg + half) % period) - half


def evaluate_stacking(
    final_pieces: dict[str, dict],
    layout: dict,
    *,
    base_state: dict | None = None,
    robot_back_to_origin: bool = True,
    xy_tol_m: float = DEFAULT_XY_TOL_M,
    z_tol_m: float = DEFAULT_Z_TOL_M,
    tilt_max_deg: float = DEFAULT_TILT_MAX_DEG,
    yaw_tol_deg: float = DEFAULT_YAW_TOL_DEG,
) -> dict:
    failures: list[str] = []
    details: dict[str, dict] = {}

    if base_state is not None:
        bp = np.asarray(base_state["pos"], dtype=float)
        bw, bx, by, bz = [float(v) for v in base_state["quat_wxyz"]]
        r_base = Rotation.from_quat([bx, by, bz, bw]).as_matrix()
        base_yaw = float(Rotation.from_matrix(r_base).as_euler("xyz", degrees=True)[2])
        peg_top_z = float(bp[2]) + BASE_H + PEG_HEIGHT_ABOVE
    else:
        bp = None
        r_base = None
        base_yaw = None
        peg_top_z = float(layout["base"]["peg_top_z_world"])

    for p in layout["pieces"]:
        name = p["name"]
        if name not in final_pieces:
            failures.append(f"{name}:missing_state")
            continue
        st = final_pieces[name]
        pos = [float(v) for v in st["pos"]]
        w, x, y, z = [float(v) for v in st["quat_wxyz"]]
        rot = Rotation.from_quat([x, y, z, w])
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(rot.as_matrix()[2, 2])))))
        yaw_deg = float(rot.as_euler("xyz", degrees=True)[2])

        if bp is not None and r_base is not None:
            lvl = int(p.get("stack_level", 0))
            col_world = bp + r_base @ np.array([COLUMN_XS[int(p["col_idx"])], 0.0, BASE_H + (lvl + 0.5) * PIECE_THICKNESS])
            tx, ty, tz = float(col_world[0]), float(col_world[1]), float(col_world[2])
            target_yaw = float(base_yaw)
        else:
            tx, ty = p["target_xy"]
            tz = float(p["target_z"])
            target_yaw = float(p["target_yaw_deg"])

        xy_err = math.hypot(pos[0] - tx, pos[1] - ty)
        z_err = abs(pos[2] - tz)
        sym = float(p["symmetry_deg"])
        yaw_err = 0.0 if p["shape"] == "circle" else abs(_wrap_deg(yaw_deg - target_yaw, sym))
        lin_speed = float(np.linalg.norm(st.get("lin_vel", [0.0, 0.0, 0.0])))

        if pos[2] >= peg_top_z - 0.005:
            failures.append(f"{name}:not_inserted_below_peg_top(z={pos[2]:.4f})")
        if xy_err > xy_tol_m:
            failures.append(f"{name}:xy_err={xy_err:.4f}m>{xy_tol_m:.4f}m")
        if z_err > z_tol_m:
            failures.append(f"{name}:z_err={z_err:.4f}m>{z_tol_m:.4f}m")
        if tilt_deg > tilt_max_deg:
            failures.append(f"{name}:tilt={tilt_deg:.2f}deg>{tilt_max_deg:.2f}deg")
        if yaw_err > yaw_tol_deg:
            failures.append(f"{name}:yaw_err={yaw_err:.2f}deg>{yaw_tol_deg:.2f}deg")
        if lin_speed > DEFAULT_MAX_LIN_SPEED:
            failures.append(f"{name}:lin_speed={lin_speed:.4f}>{DEFAULT_MAX_LIN_SPEED}")

        details[name] = {
            "xy_err_m": round(xy_err, 5),
            "z_err_m": round(z_err, 5),
            "measured_z": round(pos[2], 5),
            "target_z": round(tz, 5),
            "tilt_deg": round(tilt_deg, 2),
            "yaw_err_deg": round(yaw_err, 2),
            "lin_speed": round(lin_speed, 5),
        }

    if not robot_back_to_origin:
        failures.append("robot:not_back_to_origin")

    return {
        "contract_version": CONTRACT_VERSION,
        "success": len(failures) == 0,
        "failure_reasons": failures,
        "pieces": details,
        "robot_back_to_origin": bool(robot_back_to_origin),
    }
