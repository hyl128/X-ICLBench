"""Native cuRobo motion with a fixed open gripper and measured endpoint guards."""

import numpy as np
from scipy.spatial.transform import Rotation

from core.common.curobo_planning import resample_path
from core.common.native_curobo import NativeCuroboBackend
from core.common.native_x5 import NativeX5Arm


class PushPlanner(NativeCuroboBackend):
    def exclude_obstacle(self, name, carried, phase):
        return bool(name == "target" and phase and phase.startswith(("approach", "retreat", "push")))


class PushArm(NativeX5Arm):
    def move_to(self, p, r, phase, *, seconds):
        self.phase = phase
        grip = self.env.motion["open_m"]
        q = self.robot.get_joint_positions()[self.arm].copy()
        path = self.env.curobo_backend.plan_pose(self.index, q, p, r, phase, None)
        for joint in resample_path(path, int(seconds / self.env.physics_dt)):
            self.command(joint, grip)
            self.env.step()
        for _ in range(self.env.motion["settle_steps"]):
            self.env.step()
        actual, orientation = self.pose()
        error = float(np.linalg.norm(actual - p))
        angle = float(np.degrees(Rotation.from_matrix(r @ orientation.T).magnitude()))
        self.env.result["events"].append(
            {
                "phase": phase,
                "step": self.env.step_count,
                "position_error_m": error,
                "orientation_error_deg": angle,
            }
        )
        print("MOTION", phase, error, angle, flush=True)
        if error > self.env.limits["max_tracking_m"] or angle > self.env.limits["max_tracking_deg"]:
            raise RuntimeError(f"{phase}: tracking {error}m/{angle}deg")

    def return_home(self):
        self.phase = "return_to_origin"
        q = self.robot.get_joint_positions()[self.arm].copy()
        path = self.env.curobo_backend.plan_joints(
            self.index, q, self.env.parking[self.index], self.phase
        )
        for joint in resample_path(path, int(self.env.motion["seconds"]["home"] / self.env.physics_dt)):
            self.command(joint, self.env.motion["open_m"])
            self.env.step()
        for _ in range(self.env.motion["home_settle_steps"]):
            self.env.step()
