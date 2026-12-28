"""Strict success contract for ICL051_deposit_coin (coin physically inside piggy bank cavity)."""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation

CONTRACT_VERSION = "icl051_deposit_coin_v1"
# Conservative inner cavity bounds in piggy_bank local frame (extents 0.148 x 0.210 x 0.115)
CAVITY_X_HALF = 0.055
CAVITY_Y_RANGE = (-0.075, 0.060)
CAVITY_Z_RANGE = (0.002, 0.095)


def evaluate_deposit(
    coin_state: dict,
    bank_state: dict,
    layout: dict,
    *,
    robot_back_to_origin: bool = True,
    official_reward_ok: bool = True,
) -> dict:
    failures: list[str] = []
    cp = np.asarray(coin_state["pos"], dtype=float)
    bp = np.asarray(bank_state["pos"], dtype=float)
    bw, bx, by, bz = [float(v) for v in bank_state["quat_wxyz"]]
    r_bank = Rotation.from_quat([bx, by, bz, bw]).as_matrix()
    local = r_bank.T @ (cp - bp)

    in_x = abs(float(local[0])) <= CAVITY_X_HALF
    in_y = CAVITY_Y_RANGE[0] <= float(local[1]) <= CAVITY_Y_RANGE[1]
    in_z = CAVITY_Z_RANGE[0] <= float(local[2]) <= CAVITY_Z_RANGE[1]
    inside_cavity = bool(in_x and in_y and in_z)

    if not inside_cavity:
        failures.append(f"coin:outside_piggy_cavity(local={[round(float(v),4) for v in local]})")
    if not official_reward_ok:
        failures.append("official_reward:failed")
    if not robot_back_to_origin:
        failures.append("robot:not_back_to_origin")

    return {
        "contract_version": CONTRACT_VERSION,
        "success": len(failures) == 0,
        "failure_reasons": failures,
        "coin_local_in_bank_m": [round(float(v), 5) for v in local],
        "inside_cavity": inside_cavity,
        "official_reward_ok": bool(official_reward_ok),
        "robot_back_to_origin": bool(robot_back_to_origin),
    }
