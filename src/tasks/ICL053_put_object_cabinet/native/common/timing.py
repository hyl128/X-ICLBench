"""One held joint-position action per observation interval."""

import math
import numpy as np


def interval_steps(fps, physics_dt=0.004):
    value = 1.0 / (float(fps) * physics_dt)
    if (
        not math.isfinite(value)
        or value < 1
        or (not math.isclose(value, round(value), abs_tol=1e-08))
    ):
        raise ValueError("Observation period must be an integer multiple of physics dt")
    return int(round(value))


def rounded_steps(requested, interval):
    if requested < 0:
        raise ValueError("Negative step count")
    return int(math.ceil(requested / interval)) * interval


def trajectory_actions(trajectory, interval):
    """Old trajectory executed two 4ms half-steps per point. Keep duration,
    selecting each 40ms interval's endpoint as the held upper-level target.
    """
    tr = np.asarray(trajectory, dtype=float)
    if tr.ndim != 2 or not len(tr) or (not np.isfinite(tr).all()):
        raise ValueError("Expected nonempty finite joint trajectory")
    previous = np.vstack([tr[:1], tr[:-1]])
    dense = np.empty((2 * len(tr), tr.shape[1]))
    dense[0::2] = (previous + tr) / 2
    dense[1::2] = tr
    indices = np.minimum(
        np.arange(interval - 1, len(dense) + interval - 1, interval), len(dense) - 1
    )
    return dense[indices]


def bounded_trajectory_actions(trajectory, interval, start, speed_scale=0.5, max_joint_step=0.02):
    """Slow down near-obstacle trajectories and bound each held target change.

    Retain every original dense-path vertex so limiting target jumps never
    creates a shortcut across multiple planner segments. Budget time along
    that path, with at least one action for each retained segment.
    """
    if not 0 < speed_scale <= 1 or not math.isfinite(max_joint_step) or max_joint_step <= 0:
        raise ValueError("Invalid bounded trajectory settings")
    tr = np.asarray(trajectory, dtype=float)
    current = np.asarray(start, dtype=float)
    if (
        tr.ndim != 2
        or not len(tr)
        or tr.shape[1:] != current.shape
        or (not np.isfinite(tr).all())
        or (not np.isfinite(current).all())
    ):
        raise ValueError("Invalid trajectory/start")
    out = []
    for point in tr:
        count = max(
            1,
            int(math.ceil(float(np.max(np.abs(point - current))) / max_joint_step)),
            int(math.ceil(2 / (interval * speed_scale))),
        )
        before = current.copy()
        for i in range(1, count + 1):
            out.append(before + (point - before) * (i / count))
        current = point
    return np.asarray(out)


def phase_motion_time_scale(phase, free_space_scale=1.0, contact_scale=1.0):
    """Speed up only explicitly selected free-space phases; contact defaults to 1."""
    if not math.isfinite(free_space_scale) or not 0.4 <= free_space_scale <= 2.0:
        raise ValueError("Motion time scale must be finite and between 0.4 and 2")
    if not math.isfinite(contact_scale) or not 0.4 <= contact_scale <= 2.0:
        raise ValueError("Contact time scale must be finite and between 0.4 and 2")
    free = (
        phase
        in {
            "handle_approach",
            "pick_hover",
            "pick_approach",
            "carry_over_drawer",
            "pre_rotation_lift",
            "horizontal_held_block",
            "carry_raise_in_place",
            "close_approach",
            "final_backoff",
        }
        or phase.startswith(("post_pick_vertical_lift_", "place_retreat_"))
        or "home" in phase
    )
    return float(free_space_scale) if free else float(contact_scale)


def timed_trajectory_actions(trajectory, fps, source_point_dt=0.008, time_scale=1.0):
    """Sample the original executed trajectory in seconds, independently of physics dt.

    One legacy planner point took two 4ms substeps. Interpolate at observation
    boundaries while preserving that duration and the final planned joint target.
    """
    tr = np.asarray(trajectory, dtype=float)
    if tr.ndim != 2 or not len(tr) or (not np.isfinite(tr).all()):
        raise ValueError("Expected nonempty finite joint trajectory")
    if (
        not math.isfinite(fps)
        or fps <= 0
        or (not math.isfinite(source_point_dt))
        or (source_point_dt <= 0)
    ):
        raise ValueError("Invalid trajectory sampling clock")
    if not math.isfinite(time_scale) or not 0.4 <= time_scale <= 2.0:
        raise ValueError("Motion time scale must be finite and between 0.4 and 2")
    source_point_dt *= time_scale
    duration = len(tr) * source_point_dt
    count = max(1, int(math.ceil(duration * fps - 1e-10)))
    sample_times = np.minimum(np.arange(1, count + 1) / fps, duration)
    source_times = np.arange(len(tr) + 1) * source_point_dt
    values = np.vstack([tr[:1], tr])
    return np.column_stack(
        [np.interp(sample_times, source_times, values[:, i]) for i in range(tr.shape[1])]
    )
