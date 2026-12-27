"""Explicit validation and mesh-aware top grasps for ICL053 real-layout trials."""

import hashlib
import math
from pathlib import Path
import re
import numpy as np

POLICY = "icl053_real_layout_v1"
X5_CLOSED_FINGER_GAP_M = 0.024896 + 0.0249 - 2 * 0.024494417
X5_MAX_OPENING_M = X5_CLOSED_FINGER_GAP_M + 2 * 0.044


def validate_real_case(case):
    if case.get("object_policy") != POLICY:
        raise ValueError("Unknown real-layout object policy")
    if case.get("collection_mode") != "validation_trial":
        raise ValueError("New real-layout assets are authorized for validation trials only")
    objects = case.get("objects", [])
    if len(objects) < 3 or sum((o.get("role") == "target" for o in objects)) != 1:
        raise ValueError("Expected one target and at least two distractors")
    if any((o.get("role") not in ("target", "distractor") for o in objects)):
        raise ValueError("Unknown object role")
    for key in ("name", "category"):
        values = [o.get(key) for o in objects]
        if any(
            (
                not isinstance(v, str) or not re.fullmatch("[A-Za-z_][A-Za-z_0-9]*", v)
                for v in values
            )
        ):
            raise ValueError("Invalid object " + key)
        if len(set(values)) != len(values):
            raise ValueError("Duplicate object " + key)
    if case.get("geometry_validation", {}).get("status") != "passed_asset_footprint_checks":
        raise ValueError("Real-layout geometry must be recomputed using the prepared assets")
    for obj in objects:
        for key in ("extents_m", "scale"):
            values = obj.get(key, [])
            if len(values) != 3 or any(
                (not math.isfinite(float(v)) or float(v) <= 0 for v in values)
            ):
                raise ValueError("Invalid " + key)
        for key in ("mass_kg", "radius_xy_m"):
            if not math.isfinite(float(obj.get(key, 0))) or float(obj[key]) <= 0:
                raise ValueError("Invalid " + key)
        xy = obj.get("pos_xy_m", [])
        if len(xy) != 2 or any((not math.isfinite(float(v)) for v in xy)):
            raise ValueError("Invalid object position")
        if not math.isfinite(float(obj.get("yaw_deg", float("nan")))) or not math.isfinite(
            float(obj.get("initial_z_m", float("nan")))
        ):
            raise ValueError("Invalid object pose")
        source = Path(obj.get("usd", ""))
        if not source.is_file():
            raise ValueError("Missing object USD: " + str(source))
        if hashlib.sha256(source.read_bytes()).hexdigest() != obj.get("asset_sha256"):
            raise ValueError("Object USD changed since asset validation: " + obj["name"])


def top_grasp_candidates(
    position, rotation, points, max_opening_m=X5_MAX_OPENING_M, clearance_m=0.004
):
    """Filter vertical grasps by the live object's projected collision footprint.

    This is an opening-width test, not an IK or physical grasp guarantee.
    """
    position = np.asarray(position, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    points = np.asarray(points, dtype=float)
    if (
        position.shape != (3,)
        or rotation.shape != (3, 3)
        or points.ndim != 2
        or (points.shape[1] != 3)
        or (not len(points))
    ):
        raise ValueError("Invalid object pose or collision points")
    if not all((np.isfinite(a).all() for a in (position, rotation, points))):
        raise ValueError("Nonfinite grasp geometry")
    if (
        not math.isfinite(max_opening_m)
        or max_opening_m <= 0
        or (not math.isfinite(clearance_m))
        or (clearance_m < 0)
    ):
        raise ValueError("Invalid gripper opening/clearance")
    world = points @ rotation.T
    angles = np.linspace(0.0, np.pi, 361, endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    widths = np.ptp(world[:, :2] @ directions.T, axis=0)
    result = []
    accepted = []
    for i in np.argsort(widths, kind="stable"):
        if widths[i] + clearance_m > max_opening_m + 1e-12:
            continue
        if any(
            (
                abs(float(np.cos(angles[i] - previous))) > np.cos(np.deg2rad(15))
                for previous in accepted
            )
        ):
            continue
        accepted.append(angles[i])
        for sign in (-1.0, 1.0):
            jaw = np.array([*directions[i] * sign, 0.0])
            down = np.array([0.0, 0.0, -1.0])
            frame = np.column_stack((down, jaw, np.cross(down, jaw)))
            result.append(
                dict(
                    rotation=frame,
                    width_m=float(widths[i]),
                    jaw_yaw_deg=float(np.degrees(angles[i])),
                    sign=sign,
                )
            )
        if len(accepted) >= 8:
            break
    return result


def validate_trial_selection(plan, selected_ids=None):
    """Reject known width-blocked real trials before any GPU process is started."""
    blocked = [
        p["plan_index"]
        for p in plan
        if p.get("object_policy") == POLICY
        and (selected_ids is None or p["plan_index"] in selected_ids)
        and (not p.get("top_grasp_precheck", {}).get("width_feasible", False))
    ]
    if blocked:
        raise ValueError(
            "Real-layout cases exceed current top-grasp opening: "
            + ",".join(map(str, blocked))
            + "; select width-supported --ids for trials; side grasp is not implemented"
        )
