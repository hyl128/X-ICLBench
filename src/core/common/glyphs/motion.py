"""Digit-specific contact exemptions and measured X5 motion guards."""

import numpy as np
from scipy.spatial.transform import Rotation

from core.common.curobo_planning import resample_path
from core.common.native_curobo import NativeCuroboBackend
from core.common.native_x5 import NativeX5Arm


class DigitPlanner(NativeCuroboBackend):
    def exclude_obstacle(self, name, carried, phase):
        # Permit only the intended gripper/object and object/pad contacts.
        if name == carried:
            return True
        if name == self.env.active and phase and phase.startswith(("approach", "grasp", "retreat")):
            return True
        return bool(
            phase and phase.startswith(("place", "retreat")) and name == self.env.active_pad_name
        )


class DigitArm(NativeX5Arm):
    def move_to(self, p, r, phase, grip=None, seconds=None):
        self.phase = phase
        if grip is None:
            grip = self.env.motion["open_m"]
        if seconds is None:
            seconds = self.env.motion["seconds"]["approach"]
        q = self.robot.get_joint_positions()[self.arm].copy()
        carried = self.target if grip == self.env.motion["close_m"] else None
        path = self.env.curobo_backend.plan_pose(self.index, q, p, r, phase, carried)
        self.env.result["events"].append(
            {"phase": phase, "arm": self.index, "step": self.env.step_count}
        )
        print("MOTION", phase, "arm", self.index, flush=True)
        for joint in resample_path(path, int(seconds / self.env.physics_dt)):
            self.command(joint, grip)
            self.env.step()
        for _ in range(self.env.motion["settle_steps"]):
            self.env.step()
        actual, rotation = self.pose()
        pe = float(np.linalg.norm(actual - p))
        re = float(np.degrees(Rotation.from_matrix(r @ rotation.T).magnitude()))
        if pe > self.env.limits["max_tracking_m"] or re > self.env.limits["max_tracking_deg"]:
            raise RuntimeError(f"{phase}: tracking {pe}m/{re}deg")

    def return_home(self):
        self.phase = "return_to_origin"
        self.target = None
        q = self.robot.get_joint_positions()[self.arm].copy()
        path = self.env.curobo_backend.plan_joints(
            self.index, q, self.env.parking[self.index], self.phase
        )
        for joint in resample_path(path, int(self.env.motion["seconds"]["home"] / self.env.physics_dt)):
            self.command(joint, self.env.motion["open_m"])
            self.env.step()
        for _ in range(self.env.motion["home_settle_steps"]):
            self.env.step()
