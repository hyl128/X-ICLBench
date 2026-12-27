"""Bounded candidate fruit placements for cuRobo preplanning."""

import math


def banana_carry_orientations(held_rotation, horizontal_rotation):
    """Prefer no wrist turn, then progressively tilt toward the drawer approach."""
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp

    held = np.asarray(held_rotation, dtype=float)
    horizontal = np.asarray(horizontal_rotation, dtype=float)
    for rotation in (held, horizontal):
        if (
            rotation.shape != (3, 3)
            or not np.isfinite(rotation).all()
            or (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-05))
            or (np.linalg.det(rotation) < 0)
        ):
            raise ValueError("Carry orientations must be proper rotation matrices")
    interpolation = Slerp([0, 1], Rotation.from_matrix([held, horizontal]))
    return [
        ("keep_grasp", held.copy()),
        ("tilt_one_third", interpolation(1 / 3).as_matrix()),
        ("tilt_two_thirds", interpolation(2 / 3).as_matrix()),
        ("horizontal", horizontal.copy()),
    ]


def opening_candidates(inner_front, cabinet_front, object_half_extent, *, margin=0.007):
    """Centers in the exposed opening, biased toward its drawer-front side."""
    values = (inner_front, cabinet_front, object_half_extent, margin)
    if not all((math.isfinite(float(x)) for x in values)) or object_half_extent <= 0 or margin < 0:
        raise ValueError("Invalid exposed drawer opening")
    lo = float(inner_front + object_half_extent + margin)
    hi = float(cabinet_front - object_half_extent - margin)
    if lo > hi:
        raise ValueError("Fruit does not fit inside exposed opening with clearance")
    preferred = lo + min(0.004, (hi - lo) / 2)
    center = (lo + hi) / 2
    return [preferred] if abs(preferred - center) < 1e-06 else [preferred, center]


def transfer_candidates(preferred_y, usable_limits, rim_z, object_half_height, *, manual=False):
    (lo, hi) = map(float, usable_limits)
    values = (preferred_y, lo, hi, rim_z, object_half_height)
    if not all((math.isfinite(float(x)) for x in values)) or lo > hi or object_half_height <= 0:
        raise ValueError("Invalid drawer placement geometry")
    if not lo <= preferred_y <= hi:
        raise ValueError("Preferred placement outside the drawer")
    y_values = [float(preferred_y)]
    if not manual:
        margin = min(0.002, (hi - lo) / 2)
        for y in (min(max(0.0, lo + margin), hi - margin), lo + margin, hi - margin):
            if not any((abs(y - other) < 1e-06 for other in y_values)):
                y_values.append(float(y))
    return [
        dict(
            local_y_m=y,
            clearance_m=clearance,
            center_z_m=float(rim_z + object_half_height + clearance),
        )
        for y in y_values
        for clearance in (0.05, 0.04, 0.03)
    ]
