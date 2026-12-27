"""Shared contact-based grasp, transfer and release of a glyph."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from core.common.x5_collection.task import X5Task


class GlyphTask(X5Task):
    def create_planner(self):
        from .motion import DigitPlanner

        return DigitPlanner(self)

    def arm_class(self):
        from .motion import DigitArm

        return DigitArm

    def transfer_height(self, current):
        return max(self.motion["transfer_z_m"], float(current[2]))

    def retreat_goal(self, arm, name, ep, er):
        return ep + np.array([0, 0, self.motion["retreat_m"]])

    def move_digit(self, name, pad):
        m = self.motion
        obj = self.native_objects[name]
        source, source_r = self.pose(obj)
        pad_p, _ = self.pose(self.geometry[pad])
        arm = self.arms[0 if source[0] < 0 else 1]
        self.active = name
        self.active_pad_name = self.geometry_names[pad]
        arm.target = name
        metadata = json.loads(
            (
                self.models
                / "Rigid"
                / obj.instance_config["category"]
                / f"{int(obj.instance_config['category_idx']):05d}"
                / "metadata.json"
            ).read_text()
        )
        vertices = np.asarray(metadata["geometry"]["aligned_bbox"]["vertices"])
        target_z = float(
            pad_p[2] + self.scene["pad_half_height_m"] - vertices[:, 2].min() + m["release_gap_m"]
        )
        dest = np.array([pad_p[0], pad_p[1], target_z])
        r, approach, grasp = self.plan_grasp(arm, name, source, source_r, dest, vertices)
        relp, relr = self.pick_digit(arm, name, obj, source_r, vertices, r, approach, grasp)
        self.transfer_digit(arm, name, obj, dest, relp, relr)
        self.release_digit(arm, name, obj, dest)

    def plan_grasp(self, arm, name, source, source_r, dest, vertices=None):
        """Require a complete cuRobo route before committing to a pinch."""
        result = self.result
        m = self.motion
        # Choose a top-down narrow-axis pinch; yaw alternatives are still solved by cuRobo.
        yaw = float(Rotation.from_matrix(source_r).as_euler("xyz")[2])
        for extra in m["yaw_candidates_deg"]:
            r = (
                Rotation.from_euler("z", yaw + np.radians(extra)).as_matrix()
                @ Rotation.from_euler("y", 90, degrees=True).as_matrix()
            )
            value = int(self.native_objects[name].instance_config["category_idx"]) % 10
            # The 2's diagonal middle band can rotate out of an opposing
            # pinch. Use its broad lower horizontal stroke instead.
            local_offset = np.asarray(m["pinch_offsets_m"].get(str(value), [0.0, 0.0, 0.0]))
            pinch = source + source_r @ local_offset + np.array([0, 0, m["pinch_z_m"]])
            approach = pinch + np.array([0, 0, m["approach_m"]]) - r @ np.array(m["tcp_m"])
            grasp = pinch - r @ np.array(m["tcp_m"])
            try:
                q = arm.robot.get_joint_positions()[arm.arm].copy()
                pth = self.curobo_backend.plan_pose(
                    arm.index, q, approach, r, "approach_preflight", None
                )
                pth = self.curobo_backend.plan_pose(
                    arm.index, pth[-1], grasp, r, "grasp_preflight", None
                )
                relative = r.T @ (source - grasp)
                canonical = source_r.T @ r
                self.plan_transfer(arm, name, pth[-1], source, r, relative, canonical, dest, vertices)
                return r, approach, grasp
            except RuntimeError as exc:
                result.setdefault("grasp_candidate_failures", []).append(str(exc))
        raise RuntimeError("No cuRobo grasp route for " + name)

    def plan_transfer(self, arm, name, start, source, r, relative, canonical, dest, vertices):
        raise NotImplementedError

    def pick_digit(self, arm, name, obj, source_r, vertices, r, approach, grasp):
        result = self.result
        m = self.motion
        times = m["seconds"]
        arm.move_to(approach, r, "approach_" + name)
        arm.move_to(grasp, r, "grasp_" + name, seconds=times["grasp"])
        projection = (vertices @ source_r.T) @ r[:, 1]
        width = float(np.ptp(projection))
        # Glyph silhouettes are narrower at the pinch band than their full
        # bounding boxes. Command closure through contact; PhysX contacts
        # and the native finger drives determine the actual jaw separation.
        closure = m["close_m"]
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        for tick in range(m["close_steps"]):
            arm.command(q, m["open_m"] + (closure - m["open_m"]) * min(1, (tick + 1) / m["ramp_steps"]))
            self.step()
        result.setdefault("pinch_reports", []).append(
            {
                "object": name,
                "bbox_width_m": width,
                "commanded_finger_m": closure,
                "measured_fingers_m": arm.robot.get_joint_positions()[arm.grip].tolist(),
            }
        )
        before, obr = self.pose(obj)
        ep, er = arm.pose()
        relp = er.T @ (before - ep)
        relr = er.T @ obr
        lift = before + np.array([0, 0, m["lift_m"]])
        arm.move_to(lift - er @ relp, er, "lift_" + name, grip=closure, seconds=times["lift"])
        after, _ = self.pose(obj)
        trial = {
            "object": name,
            "before": before.tolist(),
            "after": after.tolist(),
            "lift": float(after[2] - before[2]),
        }
        result.setdefault("grasp_trials", []).append(trial)
        if after[2] - before[2] < self.limits["min_lift_m"]:
            raise RuntimeError("Physical grasp failed " + name)
        return relp, relr

    def transfer_digit(self, arm, name, obj, dest, relp, relr):
        result = self.result
        m = self.motion
        times = m["seconds"]
        closure = m["close_m"]
        # Correct the held digit to canonical readable orientation using measured grasp transform.
        goal_r = relr.T
        current, _ = self.pose(obj)
        high = np.array([dest[0], dest[1], self.transfer_height(current)])
        arm.move_to(
            high - goal_r @ relp, goal_r, "transfer_" + name, grip=closure, seconds=times["transfer"]
        )
        # Re-read the actual grasp before final placement; reject gross slip.
        measured, mr = self.pose(obj)
        ep, er = arm.pose()
        relp = er.T @ (measured - ep)
        relr = er.T @ mr
        goal_r = relr.T
        current, _ = self.pose(obj)
        # Short cuRobo segments avoid a large free-space wrist sweep on
        # the descent. Feedback proves that the digit still follows.
        count = max(1, int(np.ceil((current[2] - dest[2]) / m["descent_segment_m"])))
        for step in range(1, count + 1):
            desired = dest.copy()
            desired[2] = current[2] + (dest[2] - current[2]) * step / count
            phase = f"place_{name}_lower_{step}"
            arm.move_to(desired - goal_r @ relp, goal_r, phase, grip=closure, seconds=times["lower"])
            measured, mr = self.pose(obj)
            ep, er = arm.pose()
            drift = float(np.linalg.norm(er.T @ (measured - ep) - relp))
            result.setdefault("lowering_guards", []).append(
                {"object": name, "segment": step, "grasp_drift_m": drift}
            )
            if drift > self.limits["max_slip_m"]:
                raise RuntimeError(f"{name}: slipped during descent by {drift}m")

    def release_digit(self, arm, name, obj, dest):
        m = self.motion
        times = m["seconds"]
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        for _ in range(m["release_steps"]):
            arm.command(q, m["open_m"])
            self.step()
        arm.target = None
        ep, er = arm.pose()
        arm.move_to(
            self.retreat_goal(arm, name, ep, er), er, "retreat_" + name, seconds=times["retreat"]
        )
        arm.return_home()
        self.active = self.active_pad_name = None
        self.hold(times["post_release"])
        actual, _ = self.pose(obj)
        if np.linalg.norm(actual[:2] - dest[:2]) > self.limits["max_release_error_m"]:
            raise RuntimeError("Released digit missed pad " + name)
