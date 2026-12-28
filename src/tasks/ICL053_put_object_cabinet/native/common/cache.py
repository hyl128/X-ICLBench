"""Tight state compatibility checks for replaying a previously validated motion."""

import numpy as np


def compatible_cached_lower(
    actual_joints,
    planned_start,
    opening_before,
    opening_now,
    joint_tolerance=0.0005,
    drawer_tolerance=0.0005,
):
    actual = np.asarray(actual_joints, dtype=float)
    planned = np.asarray(planned_start, dtype=float)
    if (
        actual.shape != planned.shape
        or actual.ndim != 1
        or (not len(actual))
        or (not np.isfinite(actual).all())
        or (not np.isfinite(planned).all())
    ):
        return dict(compatible=False, reason="invalid_joint_state")
    if not np.isfinite([opening_before, opening_now]).all():
        return dict(compatible=False, reason="invalid_drawer_state")
    joint_error = float(np.max(np.abs(actual - planned)))
    drawer_error = abs(float(opening_before - opening_now))
    return dict(
        compatible=joint_error <= joint_tolerance and drawer_error <= drawer_tolerance,
        joint_start_error_rad=joint_error,
        drawer_change_m=drawer_error,
        joint_tolerance_rad=joint_tolerance,
        drawer_tolerance_m=drawer_tolerance,
    )
