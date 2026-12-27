"""Timing/endpoint checks for native cuRobo paths; no replacement IK or planner."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from core.common.curobo_planning import resample_path
from core.common.glyphs.motion import DigitArm


def endpoint_error(kine, path, position, rotation):
    end = kine.fk(np.asarray(path)[-1])
    return float(np.linalg.norm(end[:3, 3] - position)), float(
        np.degrees(Rotation.from_matrix(np.asarray(rotation) @ end[:3, :3].T).magnitude())
    )


def execution_steps(path, requested_seconds, physics_dt, max_joint_speed=0.75):
    path = np.asarray(path, float)
    if path.ndim != 2 or path.shape[1] != 6 or not len(path) or not np.isfinite(path).all():
        raise ValueError("Invalid native cuRobo path")
    if physics_dt <= 0 or max_joint_speed <= 0:
        raise ValueError("Invalid execution timing")
    nominal = int(np.ceil(requested_seconds / physics_dt))
    if len(path) < 2:
        return max(1, nominal)
    largest = float(np.max(np.abs(np.diff(path, axis=0))))
    per_segment = int(np.ceil(largest / (max_joint_speed * physics_dt)))
    return max(nominal, (len(path) - 1) * (per_segment + 1))


class EquationHardArm(DigitArm):
    def move_to(self, p, r, phase, grip=None, seconds=None):
        motion = self.env.motion
        settings = self.env.variant
        limits = self.env.limits
        if grip is None:
            grip = motion["open_m"]
        if seconds is None:
            seconds = motion["seconds"]["approach"]
        self.phase = phase
        q = self.robot.get_joint_positions()[self.arm].copy()
        carried = self.target if grip < 0.035 else None
        for solve_attempt in range(settings["plan_attempts"]):
            path = self.env.curobo_backend.plan_pose(self.index, q, p, r, phase, carried)
            fk_position_error, fk_rotation_error = endpoint_error(self.kine, path, p, r)
            if (
                fk_position_error <= limits["max_tracking_m"]
                and fk_rotation_error <= limits["max_tracking_deg"]
            ):
                break
            print(
                "PLAN_ENDPOINT_REJECTED",
                json.dumps(
                    {
                        "phase": phase,
                        "attempt": solve_attempt,
                        "position_error_m": fk_position_error,
                        "rotation_error_deg": fk_rotation_error,
                    }
                ),
                flush=True,
            )
            self.env.curobo_backend._pose_cache = []
        else:
            raise RuntimeError(
                f"{phase}: native cuRobo endpoint FK mismatch {fk_position_error}m/{fk_rotation_error}deg"
            )
        steps = execution_steps(path, seconds, self.env.physics_dt, settings["max_joint_speed_rad_s"])
        self.env.result["events"].append(
            {
                "phase": phase,
                "arm": self.index,
                "step": self.env.step_count,
                "native_path_waypoints": len(path),
                "execution_steps": steps,
                "max_joint_speed_rad_s": settings["max_joint_speed_rad_s"],
                "endpoint_fk_position_error_m": fk_position_error,
                "endpoint_fk_rotation_error_deg": fk_rotation_error,
            }
        )
        print("MOTION", phase, "arm", self.index, flush=True)
        for joint in resample_path(path, steps):
            self.command(joint, grip)
            self.env.step()
        for _ in range(motion["settle_steps"]):
            self.env.step()
        actual, rotation = self.pose()
        pe = float(np.linalg.norm(actual - p))
        re = float(np.degrees(Rotation.from_matrix(r @ rotation.T).magnitude()))
        if pe > limits["max_tracking_m"] or re > limits["max_tracking_deg"]:
            print(
                "MOTION_TRACKING_DIAGNOSTIC",
                json.dumps(
                    {
                        "phase": phase,
                        "target_position": np.asarray(p).tolist(),
                        "actual_position": np.asarray(actual).tolist(),
                        "planned_final_joints": np.asarray(path[-1]).tolist(),
                        "measured_final_joints": self.robot.get_joint_positions()[self.arm].tolist(),
                        "position_error_m": pe,
                        "rotation_error_deg": re,
                        "execution_steps": steps,
                    }
                ),
                flush=True,
            )
            raise RuntimeError(f"{phase}: tracking {pe}m/{re}deg")
