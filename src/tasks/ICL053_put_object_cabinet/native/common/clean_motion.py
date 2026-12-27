"""Instance-owned cabinet simulation components, extracted from the retained X5 collector."""

from tasks.ICL053_put_object_cabinet.native.common.shared_motion import CabinetMotion


class CleanMotion(CabinetMotion):

    def grip(self, value, label):
        self.phase = label
        self.target[0, self.gi] = value
        self.left.set_joint_position_target(self.target)
        self.step(250)

    def check_retreat_trajectory(self, tr, label, start):
        import itertools

        corners = self.np.array(
            list(itertools.product((0.04, 0.21), (-0.09, 0.09), (-0.035, 0.035)))
        )
        front = self.DG["front_panel_x"] * self.cfg["scale"] - self.opening()
        start = self.cabinet_pose.corridor_coordinates(start)
        ys = []
        zs = []
        tcp_ys = []
        tcp_xs = []
        xs = []
        xmins = []
        samples = []
        for i, q in enumerate(tr):
            samples.extend([(tr[max(0, i - 1)] + q) / 2, q])
        for q in samples:
            fk = self.planner.motion_planner.compute_kinematics(
                self.planner._build_joint_state(q.tolist())
            )
            tool = fk.tool_poses.get_link_pose("link6")
            lp = self.Rbase @ self.array(tool.position).reshape(-1, 3)[0] + self.BASE
            lr = self.Rbase @ self.t3d.quaternions.quat2mat(
                self.array(tool.quaternion).reshape(-1, 4)[0]
            )
            tcp = self.cabinet_pose.corridor_coordinates(lp + lr[:, 0] * self.TCP)
            envelope = self.cabinet_pose.corridor_coordinates(corners @ lr.T + lp)
            ys.append(float(envelope[:, 1].max()))
            xs.append(float(envelope[:, 0].max()))
            xmins.append(float(envelope[:, 0].min()))
            zs.append(float(tcp[2]))
            tcp_ys.append(float(tcp[1]))
            tcp_xs.append(float(tcp[0]))
        test = {
            "phase": label,
            "coordinate_frame": "cabinet_right_inward_up_metres",
            "samples": len(samples),
            "front_y": front,
            "max_envelope_y": max(ys),
            "max_envelope_x": max(xs),
            "max_tcp_y": max(tcp_ys),
            "z_span": max(zs) - min(zs),
        }
        strict = label.startswith(("clear_back_", "clear_side_", "clear_turn_"))
        if strict:
            tol = float(self.MOTION["corridor_tolerance_m"])
            anchor = self.clearance_anchor
            if label.startswith("clear_back_"):
                ok = max(tcp_ys) <= start[1] + self.MOTION["clear_back_depth_tol_m"]
                ok = (
                    ok
                    and max((abs(v - anchor[2]) for v in zs)) <= self.MOTION["clear_back_z_tol_m"]
                )
                ok = (
                    ok
                    and max((abs(v - anchor[0]) for v in tcp_xs))
                    <= self.MOTION["clear_back_lateral_tol_m"]
                )
            else:
                ok = max(tcp_ys) <= anchor[1] + self.MOTION["clear_side_depth_tol_m"]
                if label.startswith("clear_side_"):
                    ok = (
                        ok
                        and max((abs(v - anchor[2]) for v in zs))
                        <= self.MOTION["clear_side_z_tol_m"]
                    )
                ok = ok and max(ys) <= front + self.MOTION["front_envelope_tol_m"]
            test["anchor_cabinet_m"] = anchor.tolist()
        elif label.startswith("retreat_back_"):
            ok = (
                max(tcp_ys) <= start[1] + 0.03
                and max((abs(v - start[2]) for v in zs)) < self.MOTION["retreat_session_z_tol_m"]
            )
        elif label.startswith(("retreat_side_", "side_rotate")) or label.endswith(
            "_home_after_open"
        ):
            left_edge = -float(self.geo["bounds"]["max"][1]) * self.cfg["scale"]
            right_edge = -float(self.geo["bounds"]["min"][1]) * self.cfg["scale"]
            clearance = (
                float(self.MOTION["gripper_front_clearance_m"])
                if label.endswith("_home_after_open")
                else 0
            )
            if self.active_arm == "left":
                safe_samples = [
                    y < front - clearance + self.MOTION["front_envelope_tol_m"]
                    or x < left_edge + self.MOTION["front_envelope_tol_m"]
                    for (x, y) in zip(xs, ys)
                ]
            else:
                safe_samples = [
                    y < front - clearance + self.MOTION["front_envelope_tol_m"]
                    or x > right_edge - self.MOTION["front_envelope_tol_m"]
                    for (x, y) in zip(xmins, ys)
                ]
            ok = sum(safe_samples) >= 0.85 * len(safe_samples)
            test.update(
                policy=f"front_or_{self.active_arm}_side_per_sample",
                left_edge_x=left_edge,
                right_edge_x=right_edge,
                clearance_m=clearance,
                unsafe_samples=sum((not v for v in safe_samples)),
            )
        else:
            ok = max(ys) < front + self.MOTION["front_envelope_tol_m"]
        test["passed"] = bool(ok)
        self.report.setdefault("retreat_path_checks", []).append(test)
        strict = strict or label.endswith("_home_after_open")
        test["mode"] = "enforce" if strict else self.a.corridor_check
        test["enforced"] = strict or self.a.corridor_check == "enforce"
        if not ok:
            if test["enforced"]:
                raise RuntimeError("retreat safety corridor rejected: " + label)
            print(
                "[CORRIDOR WARN] "
                + label
                + ": heuristic clearance check failed; logged only, not blocking execution",
                flush=True,
            )

    def wait_for_tracking(self, expected, joint_goal, max_steps=100):
        bi = self.left.body_names.index("link6")
        waited = 0
        while True:
            got = self.array(self.left.data.body_link_pos_w[0, bi])
            joints = self.array(self.left.data.joint_pos[0])[self.ai]
            err = float(self.np.linalg.norm(got - expected))
            joint_err = float(self.np.max(self.np.abs(joints - joint_goal)))
            if not self.np.isfinite(err) or not self.np.isfinite(joint_err):
                raise RuntimeError("nonfinite tracking state")
            converged = err <= 0.003 and joint_err <= 0.03
            if converged or waited >= max_steps:
                return {
                    "error_m": err,
                    "joint_error_rad": joint_err,
                    "settle_steps": waited,
                    "settle_seconds": waited * 0.004,
                    "settle_converged": bool(converged),
                }
            n = min(self.ACTION_STEPS, max_steps - waited)
            waited += self.step(n)

    def move(self, tcp, rot, label, prepared_plan=None):
        self.phase = label
        goal = self.pose(tcp, rot)
        if self.carried:
            bi = self.left.body_names.index("link6")
            lp = self.array(self.left.data.body_link_pos_w[0, bi])
            lr = self.t3d.quaternions.quat2mat(self.array(self.left.data.body_link_quat_w[0, bi]))
            drift = float(
                self.np.linalg.norm(
                    self.array(self.block.get_world_pose()[0]) - (lp + lr @ self.carry_relative)
                )
            )
            if drift > 0.015:
                raise RuntimeError("carried object slipped before " + label)
        self.planner.motion_planner.update_world(self.Scene.create(self.proxy.model(label)))
        res = (
            prepared_plan
            if prepared_plan is not None
            else self.shared_plan_pose(
                self.array(self.left.data.joint_pos[0])[self.ai].tolist(), goal, self.identity
            )
        )
        entry = {
            "phase": label,
            "goal": goal,
            "status": res["status"],
            "diagnostics": res.get("diagnostics"),
        }
        self.report["moves"].append(entry)
        print("[FLOW]", label, res["status"], flush=True)
        if res["status"] != "Success":
            raise RuntimeError("planning failed: " + label)
        tr = self.np.asarray(res["position"], float)
        if label.startswith(
            ("retreat_back_", "retreat_down_", "retreat_side_", "side_rotate", "clear_")
        ):
            self.check_retreat_trajectory(
                self.np.vstack([self.array(self.left.data.joint_pos[0])[self.ai], tr]),
                label,
                self.measured_tcp(),
            )
        self.np.savez_compressed(
            self.a.out / f"trajectory_{len(self.report['moves']):03d}.npz", position=tr, dt=0.004
        )
        actions = self.trajectory_actions(tr, self.ACTION_STEPS)
        if label.startswith("clear_"):
            start_q = self.array(self.left.data.joint_pos[0])[self.ai]
            self.check_retreat_trajectory(
                self.np.vstack([start_q, actions]), label, self.measured_tcp()
            )
        entry.update(
            execution_policy="time_resampled_25hz",
            action_count=len(actions),
            planned_execution_s=len(actions) / self.RECORDING_FPS,
        )
        for point in actions:
            self.target[0, self.ai] = self.torch.tensor(
                point, device="cuda:0", dtype=self.torch.float32
            )
            self.left.set_joint_position_target(self.target)
            self.step(self.ACTION_STEPS)
        expected = self.Rbase @ self.np.array(goal[:3]) + self.BASE
        entry.update(self.wait_for_tracking(expected, tr[-1]))
        entry["drawer_m"] = self.opening()
        print(
            "[TRACK]",
            label,
            "wait_s",
            entry["settle_seconds"],
            "error_m",
            entry["error_m"],
            flush=True,
        )
        tracking_limit_m = 0.03 if label == "carry_over_drawer" else 0.025
        entry["tracking_limit_m"] = tracking_limit_m
        if entry["error_m"] > tracking_limit_m:
            raise RuntimeError("tracking failed: " + label)
        if label.startswith("clear_") and entry["error_m"] > float(
            self.MOTION["corridor_tolerance_m"]
        ):
            raise RuntimeError("clearance waypoint tracking failed: " + label)

    def go_home(self, label):
        self.phase = label
        self.planner.motion_planner.update_world(self.Scene.create(self.proxy.model(label)))
        current = self.array(self.left.data.joint_pos[0])[self.ai]
        home_error = float(
            self.np.max(self.np.abs(current - self.np.asarray(self.home_q[self.active_arm])))
        )
        if home_error < 0.03:
            self.report["moves"].append(
                {
                    "phase": label,
                    "arm": self.active_arm,
                    "status": "Success",
                    "skipped": True,
                    "reason": "already_home",
                    "home_error_rad": home_error,
                }
            )
            self.prepared_return_home = None
            print("[RETURN] already home; skipped", flush=True)
            return
        res = (
            self.prepared_return_home
            if label.endswith("_home_after_open") and self.prepared_return_home is not None
            else self.planner.plan_joint(current.tolist(), self.home_q[self.active_arm])
        )
        self.prepared_return_home = None
        self.report["moves"].append(
            {
                "phase": label,
                "arm": self.active_arm,
                "goal_joints": self.home_q[self.active_arm],
                "status": res["status"],
                "diagnostics": res.get("diagnostics"),
            }
        )
        print("[FLOW]", label, self.active_arm, res["status"], flush=True)
        if res["status"] != "Success":
            raise RuntimeError("planning failed: " + label)
        tr = self.np.asarray(res["position"], float)
        if label.endswith("_home_after_open"):
            start_q = self.array(self.left.data.joint_pos[0])[self.ai]
            actions = self.trajectory_actions(tr, self.ACTION_STEPS)
            self.check_retreat_trajectory(self.np.vstack([start_q, tr]), label, self.measured_tcp())
            self.check_retreat_trajectory(
                self.np.vstack([start_q, actions]), label, self.measured_tcp()
            )
            self.report["moves"][-1].update(
                execution_policy="time_resampled_25hz",
                action_count=len(actions),
                duration_s=len(actions) / self.RECORDING_FPS,
            )
            self.np.savez_compressed(
                self.a.out / f"trajectory_{len(self.report['moves']):03d}_home.npz",
                planned=tr,
                executed_targets=actions,
                action_dt=1.0 / self.RECORDING_FPS,
            )
        else:
            actions = self.trajectory_actions(tr, self.ACTION_STEPS)
        for point in actions:
            self.target[0, self.ai] = self.torch.tensor(
                point, device="cuda:0", dtype=self.torch.float32
            )
            self.left.set_joint_position_target(self.target)
            self.step(self.ACTION_STEPS)
        for _ in range(25):
            if (
                self.np.max(
                    self.np.abs(
                        self.array(self.left.data.joint_pos[0])[self.ai]
                        - self.np.asarray(self.home_q[self.active_arm])
                    )
                )
                < 0.03
            ):
                break
            self.step(4)
        self.report["moves"][-1]["home_error_rad"] = float(
            self.np.max(
                self.np.abs(
                    self.array(self.left.data.joint_pos[0])[self.ai]
                    - self.np.asarray(self.home_q[self.active_arm])
                )
            )
        )

    def prepare_dynamic_return(self):
        from tasks.ICL053_put_object_cabinet.native.common.retreat import home_side_candidates

        current = self.array(self.left.data.joint_pos[0])[self.ai]
        self.report["dynamic_return"] = {"attempts": []}
        if self.np.max(self.np.abs(current - self.np.asarray(self.home_q[self.active_arm]))) < 0.03:
            self.report["dynamic_return"]["selected"] = "already_home"
            return
        fk = self.planner.motion_planner.compute_kinematics(
            self.planner._build_joint_state(self.home_q[self.active_arm])
        )
        tool = fk.tool_poses.get_link_pose("link6")
        hp = self.Rbase @ self.array(tool.position).reshape(-1, 3)[0] + self.BASE
        hr = self.Rbase @ self.t3d.quaternions.quat2mat(
            self.array(tool.quaternion).reshape(-1, 4)[0]
        )
        home_tcp = hp + hr[:, 0] * self.TCP
        origin = self.measured_tcp().copy()
        candidates = [None] + home_side_candidates(self.cabinet_pose, origin, home_tcp)
        home_label = f"{self.active_arm}_home_after_open"
        for number, destination in enumerate(candidates):
            attempt = {
                "candidate": number,
                "side_distance_m": (
                    0.0 if destination is None else float(self.np.linalg.norm(destination - origin))
                ),
            }
            self.report["dynamic_return"]["attempts"].append(attempt)
            self.planner.motion_planner.update_world(
                self.Scene.create(self.proxy.model("return_probe"))
            )
            side_plan = None
            start_home = current
            try:
                if destination is not None:
                    side_plan = self.planner.plan_path(
                        current.tolist(), self.pose(destination, self.handle_rot), self.identity
                    )
                    if side_plan["status"] != "Success":
                        attempt["rejected"] = "side_planning_failed"
                        continue
                    tr = self.np.asarray(side_plan["position"], float)
                    self.check_retreat_trajectory(
                        self.np.vstack([current, tr]), "clear_side_probe", origin
                    )
                    self.check_retreat_trajectory(
                        self.np.vstack([current, self.trajectory_actions(tr, self.ACTION_STEPS)]),
                        "clear_side_probe",
                        origin,
                    )
                    start_home = tr[-1]
                home_plan = self.planner.plan_joint(
                    start_home.tolist(), self.home_q[self.active_arm]
                )
                if home_plan["status"] != "Success":
                    attempt["rejected"] = "home_planning_failed"
                    continue
                tr = self.np.asarray(home_plan["position"], float)
                self.check_retreat_trajectory(self.np.vstack([start_home, tr]), home_label, origin)
                self.check_retreat_trajectory(
                    self.np.vstack([start_home, self.trajectory_actions(tr, self.ACTION_STEPS)]),
                    home_label,
                    origin,
                )
            except RuntimeError as exc:
                if not str(exc).startswith("retreat safety corridor rejected:"):
                    raise
                attempt["rejected"] = str(exc)
                continue
            attempt["accepted"] = True
            self.report["dynamic_return"]["selected"] = number
            print("[RETURN] selected", attempt, flush=True)
            if destination is not None:
                self.move(
                    destination, self.handle_rot, "clear_side_dynamic", prepared_plan=side_plan
                )
            self.prepared_return_home = home_plan
            return
        raise RuntimeError(
            "No checked return path between current position and home-side coordinate"
        )
