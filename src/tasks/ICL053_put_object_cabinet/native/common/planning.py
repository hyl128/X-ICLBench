"""Cabinet collision specialization of the existing X5 planning backend."""

from types import SimpleNamespace
import numpy as np
from core.common.curobo_planning import CuroboPlanningBackend


class CabinetCuroboBackend(CuroboPlanningBackend):
    def __init__(self, collector):
        self.collector = collector
        self.planner = collector.planner
        # The retained proxy already expresses geometry and poses in the
        # selected arm's base frame; the common backend therefore uses identity
        # mounts, while the task changes that proxy when switching arms.
        mount = {"default_root_pos": [0.0, 0.0, 0.0], "default_root_rot": [1.0, 0.0, 0.0, 0.0]}
        self.env = SimpleNamespace(
            args=SimpleNamespace(output_dir=collector.a.out), configs=[dict(mount), dict(mount)]
        )

    def scene(self, index, carried, phase=None):
        return self.collector.proxy.model(phase or self.collector.phase)


def plan_retained_goal(collector, current, goal, origin):
    position = np.asarray(goal[:3], dtype=float)
    orientation = collector.t3d.quaternions.quat2mat(np.asarray(goal[3:], dtype=float))
    path = collector.curobo_backend.plan_pose(
        0 if collector.active_arm == "left" else 1, current, position, orientation, collector.phase
    )
    return {"status": "Success", "position": path}
