"""Cabinet-relative lateral staging point before changing gripper orientation."""

import itertools
import numpy as np


def backward_clearance_targets(start, outward, distance=0.12, spacing=0.02):
    """Straight retreat targets before any home joint-space motion."""
    start = np.asarray(start, dtype=float)
    outward = np.asarray(outward, dtype=float)
    if (
        start.shape != (3,)
        or outward.shape != (3,)
        or (not np.isfinite(start).all())
        or (not np.isfinite(outward).all())
    ):
        raise ValueError("Invalid backward clearance frame")
    if (
        not np.isfinite(distance)
        or not 0.02 <= distance <= 0.2
        or (not np.isfinite(spacing))
        or (not 0 < spacing <= 0.02)
    ):
        raise ValueError("Invalid backward clearance distance/spacing")
    norm = float(np.linalg.norm(outward))
    if abs(norm - 1.0) > 1e-06:
        raise ValueError("Outward direction must be unit length")
    count = int(np.ceil(distance / spacing))
    return [start + outward * (distance * i / count) for i in range(1, count + 1)]


def side_staging_point(pose, tcp_world, side, bounds, tcp_offset, margin):
    if side not in ("left", "right") or margin <= 0:
        raise ValueError("Invalid side/margin")
    corners = np.array(list(itertools.product((0.04, 0.21), (-0.09, 0.09), (-0.035, 0.035))))
    radius = float(np.linalg.norm(corners - [tcp_offset, 0, 0], axis=1).max())
    c = pose.corridor_coordinates(tcp_world)
    edge = (-bounds["max"][1] if side == "left" else -bounds["min"][1]) * pose.scale[1]
    limit = edge + (-1 if side == "left" else 1) * (radius + margin)
    x = min(c[0], limit) if side == "left" else max(c[0], limit)
    target = pose.metric_to_world([c[1], -x, c[2]])
    return (
        target,
        dict(
            side=side,
            side_edge_m=float(edge),
            rotation_radius_m=radius,
            margin_m=float(margin),
            target_corridor_m=[float(x), float(c[1]), float(c[2])],
        ),
    )


def home_side_candidates(pose, tcp_world, home_tcp_world, spacing=0.02):
    """Near-to-far lateral probes, stopping at the home's lateral coordinate.

    Preserve retreat depth/height; never move past home to a cabinet-fixed side.
    Candidates are for planning, not mandatory execution waypoints.
    """
    if spacing <= 0 or not np.isfinite(spacing):
        raise ValueError("Invalid spacing")
    start = pose.corridor_coordinates(tcp_world)
    home = pose.corridor_coordinates(home_tcp_world)
    delta = float(home[0] - start[0])
    if abs(delta) < 0.005:
        return []
    distances = list(np.arange(spacing, abs(delta), spacing)) + [abs(delta)]
    return [
        pose.metric_to_world([start[1], -(start[0] + np.sign(delta) * d), start[2]])
        for d in distances
    ]
