"""Operations shared by Clean and Hard cabinet controllers."""


class CabinetMotion:

    def opening(self):
        return float(self.array(self.art.get_joint_positions())[self.drawer])

    def handle(self):
        return self.cabinet_pose.to_world(self.raw_center, self.opening())

    def pose(self, tcp, rot):
        link = self.np.asarray(tcp) - rot[:, 0] * self.TCP
        return (self.Rbase.T @ (link - self.BASE)).tolist() + self.t3d.quaternions.mat2quat(
            self.Rbase.T @ rot
        ).tolist()

    def measured_tcp(self):
        bi = self.left.body_names.index("link6")
        lp = self.array(self.left.data.body_link_pos_w[0, bi])
        lr = self.t3d.quaternions.quat2mat(self.array(self.left.data.body_link_quat_w[0, bi]))
        return lp + lr[:, 0] * self.TCP

    def use_arm(self, name):
        self.left = self.arms[name]
        self.target = self.targets[name]
        self.BASE = self.bases[name]
        self.active_arm = name
        other = "right" if name == "left" else "left"
        self.proxy.set_active(self.BASE, self.arms[other], self.robot_paths[other] + "/")
        self.report.setdefault("arm_switches", []).append({"arm": name, "step": self.steps})
        print("[ARM] active", name, flush=True)

    def mark(self, skill):
        self.report["skills"].append(
            {"skill": skill, "step": self.steps, "drawer_m": self.opening()}
        )
        self.snapshot(f"{len(self.report['skills']):02d}_{skill}")

    def segmented_move(self, destination, rot, label):
        start = self.measured_tcp().copy()
        count = max(
            1,
            int(
                self.np.ceil(
                    self.np.linalg.norm(self.np.asarray(destination) - start)
                    / float(self.MOTION["waypoint_step_m"])
                )
            ),
        )
        for i in range(1, count + 1):
            self.move(
                start + (self.np.asarray(destination) - start) * i / count, rot, f"{label}_{i:02d}"
            )

    def nearest(self, point):
        d = {
            n: float(self.np.linalg.norm(self.bases[n][:2] - self.np.asarray(point)[:2]))
            for n in self.arms
        }
        return self.TIE_RULE if abs(d["left"] - d["right"]) <= self.TIE_TOL_M else min(d, key=d.get)

    def shared_plan_pose(self, current, goal, origin):
        from .planning import plan_retained_goal

        return plan_retained_goal(self, current, goal, origin)
