"""Instance-owned cabinet simulation components, extracted from the retained X5 collector."""

from tasks.ICL053_put_object_cabinet.native.common.shared_capture import CabinetCapture


class HardCapture(CabinetCapture):

    def sample_actions(self, trajectory, label):
        return self.timed_trajectory_actions(
            trajectory,
            self.RECORDING_FPS,
            2 * self.PLANNER_DT,
            self.phase_motion_time_scale(label, self.MOTION_TIME_SCALE, self.CONTACT_TIME_SCALE),
        )

    def read_rgb(self, name):
        return self.video_frames[name].copy()

    def state(self):
        return {
            "step": self.steps,
            "time_s": self.steps * self.PHYSICS_DT,
            "phase": self.phase,
            "drawer_q": self.array(self.art.get_joint_positions()).tolist(),
            "active_arm": self.active_arm,
            "robot_q": self.array(self.left.data.joint_pos[0]).tolist(),
            "robot_target": self.array(self.target[0]).tolist(),
            "arms_q": {
                n: self.array(ar.data.joint_pos[0]).tolist() for (n, ar) in self.arms.items()
            },
            "arms_target": {n: self.array(t[0]).tolist() for (n, t) in self.targets.items()},
            "block_position": (
                self.array(self.block.get_world_pose()[0]).tolist()
                if self.block is not None
                else None
            ),
        }

    def capture_observation(self):
        self.recorder.capture(force=True)

    def step(self, n):
        count = self.rounded_steps(n, self.ACTION_STEPS)
        if not count:
            return 0
        for _ in range(count):
            for ar in self.arms.values():
                ar.write_data_to_sim()
            self.sim.step(render=False)
            for ar in self.arms.values():
                ar.update(self.PHYSICS_DT)
            self.steps += 1
            self.records.write(self.json.dumps(self.state()) + "\n")
            dynamics = self.report.get("release_dynamics")
            if dynamics is not None and dynamics["monitoring"]:
                drawer_q = float(self.array(self.art.get_joint_positions())[self.drawer])
                drawer_v = float(self.array(self.art.get_joint_velocities())[self.drawer])
                dynamics["min_opening_m"] = min(dynamics["min_opening_m"], drawer_q)
                dynamics["max_opening_m"] = max(dynamics["max_opening_m"], drawer_q)
                dynamics["peak_abs_velocity_m_s"] = max(
                    dynamics["peak_abs_velocity_m_s"], abs(drawer_v)
                )
                dynamics["sample_count"] += 1
            if self.guard_open:
                opening = float(self.array(self.art.get_joint_positions())[self.drawer])
                old = self.report["open_guard"]["minimum_m"]
                self.report["open_guard"]["minimum_m"] = (
                    opening if old is None else min(old, opening)
                )
                if opening < 0.08:
                    self.report["open_guard"]["failure"] = {
                        "phase": self.phase,
                        "step": self.steps,
                        "opening_m": opening,
                    }
                    raise RuntimeError(f"drawer closing during {self.phase}: {opening:.4f} m")
            if self.steps % self.ACTION_STEPS == 0:
                self.capture_observation()
        log = self.a.out / "kit.log"
        if log.exists() and "switching to software" in log.read_text(errors="ignore"):
            raise RuntimeError("CPU fallback")
        return count
