"""Cabinet asset coordinates ↔ world; slide opening is in physical metres.

Asset +X points into the cabinet, +Y across it, +Z up. A drawer opens
along asset -X. Scale applies to asset geometry, never to measured opening.
"""

import numpy as np


class CabinetPose:

    def __init__(self, pos_xy, z, yaw_deg, scale_xy, scale_z):
        self.origin = np.asarray([*pos_xy, z], dtype=float)
        self.scale = np.asarray([scale_xy, scale_xy, scale_z], dtype=float)
        angle = np.deg2rad(float(yaw_deg))
        (c, s) = (np.cos(angle), np.sin(angle))
        self.rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        self.rotation[np.abs(self.rotation) < 1e-15] = 0.0
        if self.origin.shape != (3,) or not np.all(np.isfinite(self.origin)):
            raise ValueError("Cabinet position must contain finite coordinates")
        if (
            not np.all(np.isfinite(self.rotation))
            or not np.all(np.isfinite(self.scale))
            or np.any(self.scale <= 0)
        ):
            raise ValueError("Cabinet yaw must be finite and scales positive")
        self.inward = self.rotation[:, 0]
        self.outward = -self.inward

    def metric_to_world(self, points, opening=0.0):
        return (np.asarray(points) - np.array([opening, 0.0, 0.0])) @ self.rotation.T + self.origin

    def world_to_metric(self, points, opening=0.0):
        return (np.asarray(points) - self.origin) @ self.rotation + np.array([opening, 0.0, 0.0])

    def to_world(self, points, opening=0.0):
        return self.metric_to_world(np.asarray(points) * self.scale, opening)

    def to_asset(self, points, opening=0.0):
        return self.world_to_metric(points, opening) / self.scale

    def corridor_coordinates(self, points):
        """Cabinet-relative metre frame: right, inward, up (old world axes at 90°)."""
        local = self.world_to_metric(points)
        return np.stack((-local[..., 1], local[..., 0], local[..., 2]), axis=-1)
