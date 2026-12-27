"""Geometry for a vertical pickup lift followed by elevated drawer transfer."""

import math
import numpy as np


def vertical_lift_centers(
    center, points, rotation, rim_z, *, clearance=0.12, minimum_rise=0.1, waypoint_step=0.02
):
    center = np.asarray(center, dtype=float)
    points = np.asarray(points, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    if (
        center.shape != (3,)
        or points.ndim != 2
        or points.shape[1] != 3
        or (not len(points))
        or (rotation.shape != (3, 3))
        or (not all((np.isfinite(x).all() for x in (center, points, rotation))))
        or (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-05))
        or (np.linalg.det(rotation) < 0)
    ):
        raise ValueError("Invalid held-object geometry for vertical lift")
    if not all(
        (math.isfinite(v) and v > 0 for v in (clearance, minimum_rise, waypoint_step))
    ) or not math.isfinite(rim_z):
        raise ValueError("Invalid high-transfer clearances")
    bottom_offset = float((points @ rotation.T)[:, 2].min())
    target_z = max(float(center[2]) + minimum_rise, float(rim_z) + clearance - bottom_offset)
    count = int(math.ceil((target_z - center[2]) / waypoint_step))
    centers = np.repeat(center[None, :], count, axis=0)
    centers[:, 2] = np.linspace(center[2], target_z, count + 1)[1:]
    return centers


def validate_vertical_samples(centers, fixed_xy, *, xy_tolerance=0.02, dip_tolerance=0.002):
    centers = np.asarray(centers, dtype=float)
    xy = np.asarray(fixed_xy, dtype=float)
    if (
        centers.ndim != 2
        or centers.shape[1] != 3
        or (not len(centers))
        or (not np.isfinite(centers).all())
        or (xy.shape != (2,))
    ):
        raise ValueError("Invalid vertical path samples")
    if np.linalg.norm(centers[:, :2] - xy, axis=1).max() > xy_tolerance:
        raise RuntimeError("vertical lift path leaves fixed XY corridor")
    if (np.maximum.accumulate(centers[:, 2]) - centers[:, 2]).max() > dip_tolerance:
        raise RuntimeError("vertical lift path descends before reaching safe height")


MIN_TRANSFER_CLEARANCE_M = 0.04
HIGH_LIFT_CLEARANCES = (0.12, 0.08, 0.05)


def vertical_lift_profiles(preferred=None):
    """Bounded alternative targets/segment sizes; never change collision tolerances."""
    profiles = [dict(clearance_m=c, waypoint_step_m=0.02) for c in HIGH_LIFT_CLEARANCES]
    profiles.append(dict(clearance_m=0.05, waypoint_step_m=0.01))
    if preferred in HIGH_LIFT_CLEARANCES:
        profiles.sort(key=lambda p: (abs(p["clearance_m"] - preferred), -p["waypoint_step_m"]))
    return profiles


def lift_orientation_candidates(held_rotation, inward):
    from tasks.ICL053_put_object_cabinet.native.common.transfer import banana_carry_orientations

    held = np.asarray(held_rotation, dtype=float)
    approach = np.asarray(inward, dtype=float)
    if (
        approach.shape != (3,)
        or not np.isfinite(approach).all()
        or (not np.isclose(np.linalg.norm(approach), 1))
    ):
        raise ValueError("Invalid cabinet inward direction")
    jaw = held[:, 1] - approach * np.dot(approach, held[:, 1])
    if np.linalg.norm(jaw) < 1e-06:
        jaw = np.array([-approach[1], approach[0], 0.0])
    jaw /= np.linalg.norm(jaw)
    horizontal = np.column_stack([approach, jaw, np.cross(approach, jaw)])
    return banana_carry_orientations(held, horizontal)


def staged_lift_waypoints(
    center,
    points,
    held_rotation,
    target_rotation,
    relative_rotation,
    rim_z,
    *,
    clearance=0.12,
    waypoint_step=0.02,
):
    """Lift at fixed XY, optionally rotate in place, then finish the rise.

    This constructs Cartesian goals only; every robot path still needs collision,
    forward-kinematics corridor and post-execution checks.
    """
    from scipy.spatial.transform import Rotation, Slerp

    center = np.asarray(center, dtype=float)
    held = np.asarray(held_rotation, dtype=float)
    target = np.asarray(target_rotation, dtype=float)
    relative = np.asarray(relative_rotation, dtype=float)
    final = vertical_lift_centers(
        center, points, target @ relative, rim_z, clearance=clearance, waypoint_step=waypoint_step
    )[-1]
    if np.allclose(held, target, atol=1e-07):
        return [
            (c, held.copy())
            for c in vertical_lift_centers(
                center,
                points,
                target @ relative,
                rim_z,
                clearance=clearance,
                waypoint_step=waypoint_step,
            )
        ]
    pivot = center.copy()
    pivot[2] = min(center[2] + 0.06, final[2] - 0.02)
    waypoints = []

    def rise(start, end, rotation):
        count = max(1, int(np.ceil((end[2] - start[2]) / waypoint_step)))
        return [
            (start + (end - start) * f, rotation.copy()) for f in np.linspace(0, 1, count + 1)[1:]
        ]

    waypoints.extend(rise(center, pivot, held))
    angle = Rotation.from_matrix(target @ held.T).magnitude()
    count = max(1, int(np.ceil(angle / np.deg2rad(12))))
    interpolation = Slerp([0, 1], Rotation.from_matrix([held, target]))
    for f in np.linspace(0, 1, count + 1)[1:]:
        waypoints.append((pivot.copy(), interpolation(f).as_matrix()))
    waypoints.extend(rise(pivot, final, target))
    return waypoints
