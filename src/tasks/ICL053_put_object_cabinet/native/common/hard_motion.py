"""Instance-owned cabinet simulation components, extracted from the retained X5 collector."""

from tasks.ICL053_put_object_cabinet.native.common.shared_motion import CabinetMotion


class HardMotion(CabinetMotion):

    def grip(self, value, label):
        self.phase = label
        self.target[0, self.gi] = value
        self.left.set_joint_position_target(self.target)
        self.step(round(self.PHYSICS_HZ * self.GRIPPER_TIME_SCALE))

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
            required_fraction = (
                1.0
                if label.endswith("_home_after_open") and self.SC.get("strict_home_corridor", False)
                else 0.85
            )
            ok = sum(safe_samples) >= required_fraction * len(safe_samples)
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

    def wait_for_tracking(self, expected, joint_goal, max_steps=None):
        if max_steps is None:
            max_steps = round(0.4 / self.PHYSICS_DT)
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
                    "settle_seconds": waited * self.PHYSICS_DT,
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
            self.a.out / f"trajectory_{len(self.report['moves']):03d}.npz",
            position=tr,
            dt=self.PLANNER_DT,
        )
        actions = self.sample_actions(tr, label)
        if label.startswith("clear_"):
            start_q = self.array(self.left.data.joint_pos[0])[self.ai]
            self.check_retreat_trajectory(
                self.np.vstack([start_q, actions]), label, self.measured_tcp()
            )
        entry.update(
            execution_policy=f"time_resampled_{self.RECORDING_FPS}hz",
            action_count=len(actions),
            planned_execution_s=len(actions) / self.RECORDING_FPS,
            motion_time_scale=self.phase_motion_time_scale(
                label, self.MOTION_TIME_SCALE, self.CONTACT_TIME_SCALE
            ),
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
        if label.startswith("clear_") and (
            entry["error_m"] > float(self.MOTION["corridor_tolerance_m"])
            or entry["joint_error_rad"] > 0.03
        ):
            backoff_joint_limit = float(
                self.SC.get("backoff_tracking", {}).get("joint_tolerance_rad", 0.03)
            )
            backoff_position_limit = float(
                self.SC.get("backoff_tracking", {}).get("link_tolerance_m", 0.003)
            )
            if not (
                self.math.isfinite(backoff_joint_limit)
                and 0.03 <= backoff_joint_limit <= 0.15
                and self.math.isfinite(backoff_position_limit)
                and (0.003 <= backoff_position_limit <= 0.005)
            ):
                raise ValueError("Invalid bounded backoff tracking limits")
            if (
                label.startswith("clear_back_return_")
                and self.SC.get("measured_backoff_acceptance", False)
                and (entry["error_m"] <= backoff_position_limit)
                and (entry["joint_error_rad"] <= backoff_joint_limit)
            ):
                measured_q = self.array(self.left.data.joint_pos[0])[self.ai]
                self.check_retreat_trajectory(
                    self.np.array([measured_q]), label, self.measured_tcp()
                )
                entry["backoff_acceptance"] = {
                    "policy": "bounded_measured_backoff",
                    "joint_tolerance_rad": backoff_joint_limit,
                    "link_tolerance_m": backoff_position_limit,
                    "measured_corridor_checked": True,
                    "full_retreat_verification_required": True,
                }
            else:
                raise RuntimeError("clearance waypoint tracking failed: " + label)

    def go_home(self, label, prepared_plan=None):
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
            prepared_plan
            if prepared_plan is not None
            else (
                self.prepared_return_home
                if label.endswith("_home_after_open") and self.prepared_return_home is not None
                else self.planner.plan_joint(current.tolist(), self.home_q[self.active_arm])
            )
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
            actions = self.sample_actions(tr, label)
            self.check_retreat_trajectory(self.np.vstack([start_q, tr]), label, self.measured_tcp())
            self.check_retreat_trajectory(
                self.np.vstack([start_q, actions]), label, self.measured_tcp()
            )
            self.report["moves"][-1].update(
                execution_policy=f"time_resampled_{self.RECORDING_FPS}hz",
                action_count=len(actions),
                duration_s=len(actions) / self.RECORDING_FPS,
                motion_time_scale=self.phase_motion_time_scale(
                    label, self.MOTION_TIME_SCALE, self.CONTACT_TIME_SCALE
                ),
            )
            self.np.savez_compressed(
                self.a.out / f"trajectory_{len(self.report['moves']):03d}_home.npz",
                planned=tr,
                executed_targets=actions,
                action_dt=1.0 / self.RECORDING_FPS,
            )
        else:
            actions = self.sample_actions(tr, label)
        self.report["moves"][-1].update(
            action_count=len(actions),
            duration_s=len(actions) / self.RECORDING_FPS,
            motion_time_scale=self.phase_motion_time_scale(
                label, self.MOTION_TIME_SCALE, self.CONTACT_TIME_SCALE
            ),
        )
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
        return_rot = self.t3d.quaternions.quat2mat(
            self.array(self.left.data.body_link_quat_w[0, self.left.body_names.index("link6")])
        )
        sides = home_side_candidates(self.cabinet_pose, origin, home_tcp)
        candidates = sides + [None] if self.SC.get("home_side_first", False) else [None] + sides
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
                        current.tolist(), self.pose(destination, return_rot), self.identity
                    )
                    if side_plan["status"] != "Success":
                        attempt["rejected"] = "side_planning_failed"
                        continue
                    tr = self.np.asarray(side_plan["position"], float)
                    self.check_retreat_trajectory(
                        self.np.vstack([current, tr]), "clear_side_probe", origin
                    )
                    self.check_retreat_trajectory(
                        self.np.vstack([current, self.sample_actions(tr, "clear_side_probe")]),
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
                    self.np.vstack([start_home, self.sample_actions(tr, home_label)]),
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
                self.move(destination, return_rot, "clear_side_dynamic", prepared_plan=side_plan)
            self.prepared_return_home = home_plan
            return
        raise RuntimeError(
            "No checked return path between current position and home-side coordinate"
        )

    def carried_path_envelope(self, trajectory):
        centers = []
        bottoms = []
        tr = self.np.asarray(trajectory, dtype=float)
        for index, q in enumerate(tr):
            for sample in ((tr[max(0, index - 1)] + q) / 2, q):
                fk = self.planner.motion_planner.compute_kinematics(
                    self.planner._build_joint_state(sample.tolist())
                )
                tool = fk.tool_poses.get_link_pose("link6")
                lp = self.Rbase @ self.array(tool.position).reshape(-1, 3)[0] + self.BASE
                lr = self.Rbase @ self.t3d.quaternions.quat2mat(
                    self.array(tool.quaternion).reshape(-1, 4)[0]
                )
                center = lp + lr @ self.carry_relative
                centers.append(center)
                bottoms.append(
                    float(
                        center[2]
                        + (self.fruit_collision_points @ (lr @ self.carry_rotation).T)[:, 2].min()
                    )
                )
        return (self.np.asarray(centers), self.np.asarray(bottoms))

    def raise_picked_object(self, obj):
        from tasks.ICL053_put_object_cabinet.native.common.high_transfer import (
            staged_lift_waypoints,
            lift_orientation_candidates,
            vertical_lift_profiles,
            validate_vertical_samples,
            MIN_TRANSFER_CLEARANCE_M,
        )

        (center, quat) = obj.get_world_pose()
        center = self.array(center)
        object_rotation = self.t3d.quaternions.quat2mat(self.array(quat))
        bi = self.left.body_names.index("link6")
        held_rotation = self.t3d.quaternions.quat2mat(
            self.array(self.left.data.body_link_quat_w[0, bi])
        )
        rim = self.z + self.DG["rim_z"] * self.sz
        preferred = self.report.get("grasp_high_profile", {}).get("clearance_m")
        preferred_orientation = self.report.get("grasp_high_profile", {}).get(
            "lift_orientation", "keep_grasp"
        )
        orientations = dict(lift_orientation_candidates(held_rotation, self.cabinet_pose.inward))
        profiles = [
            {**p, "orientation": preferred_orientation} for p in vertical_lift_profiles(preferred)
        ]
        alternates = [
            n
            for n in ("horizontal", "tilt_two_thirds", "tilt_one_third", "keep_grasp")
            if n != preferred_orientation
        ][:2]
        profiles.extend(
            ({"clearance_m": 0.05, "waypoint_step_m": 0.02, "orientation": n} for n in alternates)
        )
        entry = {
            "policy": "bounded_lift_then_tilt_v3",
            "minimum_verified_rim_clearance_m": MIN_TRANSFER_CLEARANCE_M,
            "start_center_world_m": center.tolist(),
            "status": "planning",
            "attempts": [],
            "strategies": [],
        }
        self.report["post_pick_vertical_lift"] = entry
        selected = None
        for number, profile in enumerate(profiles, 1):
            waypoints = staged_lift_waypoints(
                center,
                self.fruit_collision_points,
                held_rotation,
                orientations[profile["orientation"]],
                self.carry_rotation,
                rim,
                clearance=profile["clearance_m"],
                waypoint_step=profile["waypoint_step_m"],
            )
            centers = self.np.asarray([c for (c, rot) in waypoints])
            strategy = {
                **profile,
                "strategy": number,
                "status": "planning",
                "target_center_world_m": centers[-1].tolist(),
            }
            entry["strategies"].append(strategy)
            current_q = self.array(self.left.data.joint_pos[0])[self.ai].tolist()
            plans = []
            for index, (waypoint, waypoint_rotation) in enumerate(waypoints):
                label = f"post_pick_vertical_lift_s{number:02d}_{index + 1:02d}"
                tcp = (
                    waypoint
                    - waypoint_rotation @ self.carry_relative
                    + waypoint_rotation[:, 0] * self.TCP
                )
                self.planner.motion_planner.update_world(self.Scene.create(self.proxy.model(label)))
                plan = self.planner.plan_path(
                    current_q, self.pose(tcp, waypoint_rotation), self.identity
                )
                attempt = {
                    "phase": label,
                    "strategy": number,
                    "status": plan["status"],
                    "diagnostics": plan.get("diagnostics"),
                }
                entry["attempts"].append(attempt)
                if plan["status"] != "Success":
                    strategy.update(status="planning_failed", failed_phase=label)
                    break
                (path_centers, _) = self.carried_path_envelope(
                    self.np.vstack([current_q, plan["position"]])
                )
                try:
                    validate_vertical_samples(path_centers, center[:2])
                except RuntimeError as exc:
                    strategy.update(
                        status="path_corridor_rejected", failed_phase=label, error=str(exc)
                    )
                    break
                plans.append((label, tcp, waypoint_rotation, plan))
                current_q = self.np.asarray(plan["position"])[-1].tolist()
            else:
                strategy["status"] = "accepted"
                selected = (profile, centers, plans)
                break
            print("[LIFT RETRY]", strategy, flush=True)
        if selected is None:
            entry["status"] = "planning_failed"
            self.report.setdefault("moves", []).append(
                {
                    "phase": "post_pick_vertical_lift",
                    "status": "Fail",
                    "diagnostics": {
                        "strategies_exhausted": len(entry["strategies"]),
                        "last_failure": entry["strategies"][-1],
                    },
                }
            )
            raise RuntimeError(
                "planning failed: post_pick_vertical_lift; bounded strategies exhausted"
            )
        (profile, centers, plans) = selected
        entry.update(
            target_rim_clearance_m=profile["clearance_m"],
            waypoint_step_m=profile["waypoint_step_m"],
            target_center_world_m=centers[-1].tolist(),
            selected_orientation=profile["orientation"],
        )
        if self.CONTINUOUS_LIFT:
            label = "post_pick_vertical_lift_continuous"
            (_, tcp, waypoint_rotation, _) = plans[-1]
            start_q = self.array(self.left.data.joint_pos[0])[self.ai].tolist()
            self.planner.motion_planner.update_world(self.Scene.create(self.proxy.model(label)))
            direct = self.planner.plan_path(
                start_q, self.pose(tcp, waypoint_rotation), self.identity
            )
            direct_ok = direct["status"] == "Success"
            if direct_ok:
                try:
                    (path_centers, _) = self.carried_path_envelope(
                        self.np.vstack([start_q, direct["position"]])
                    )
                    validate_vertical_samples(path_centers, center[:2])
                except RuntimeError:
                    direct_ok = False
            if direct_ok:
                combined = direct
                entry["execution_policy"] = "single_checked_vertical_plan"
            else:
                combined = {
                    "status": "Success",
                    "position": self.np.vstack([p["position"] for (_, _, _, p) in plans]),
                }
                entry["execution_policy"] = "continuous_checked_segment_chain"
            entry["source_segments"] = len(plans)
            self.move(tcp, waypoint_rotation, label, prepared_plan=combined)
        else:
            for label, tcp, waypoint_rotation, plan in plans:
                self.move(tcp, waypoint_rotation, label, prepared_plan=plan)
        (actual, quat) = obj.get_world_pose()
        actual = self.array(actual)
        rotation = self.t3d.quaternions.quat2mat(self.array(quat))
        bottom = float(actual[2] + (self.fruit_collision_points @ rotation.T)[:, 2].min())
        entry.update(
            status="executed",
            measured_center_world_m=actual.tolist(),
            measured_bottom_clearance_m=bottom - rim,
            measured_xy_drift_m=float(self.np.linalg.norm(actual[:2] - center[:2])),
        )
        print("[POST PICK VERTICAL LIFT]", entry, flush=True)
        if bottom - rim < MIN_TRANSFER_CLEARANCE_M or entry["measured_xy_drift_m"] > 0.02:
            entry["status"] = "clearance_or_drift_failed"
            raise RuntimeError("post-pick vertical lift clearance or XY tracking failed")

    def probe_grasp_high_lift(
        self, object_position, object_rotation, grasp_point, orientation, hover_plan, variant=0
    ):
        from tasks.ICL053_put_object_cabinet.native.common.high_transfer import (
            vertical_lift_centers,
            HIGH_LIFT_CLEARANCES,
            lift_orientation_candidates,
        )
        from tasks.ICL053_put_object_cabinet.native.common.fruit_geometry import (
            convex_slab_cover_spheres,
        )

        if self.carried:
            raise RuntimeError("Cannot probe grasps while physically carrying a target")
        predicted_link = grasp_point - orientation[:, 0] * self.TCP
        relative = orientation.T @ (object_position - predicted_link)
        relative_rotation = orientation.T @ object_rotation
        if self.COMPACT_CARRY_SPHERES:
            from tasks.ICL053_put_object_cabinet.native.common.fruit_geometry import (
                convex_grid_cover_spheres,
            )

            spheres = convex_grid_cover_spheres(
                self.fruit_collision_meshes[0], relative_rotation, relative, self.collision_margin_m
            )
        else:
            spheres = convex_slab_cover_spheres(
                self.fruit_collision_meshes[0], relative_rotation, relative, self.collision_margin_m
            )
        q = self.np.asarray(hover_plan["position"])[-1].tolist()
        previous_carried = self.proxy.carried
        try:
            self.carry_manager.update(
                self.torch.as_tensor(spheres, device="cuda:0", dtype=self.torch.float32),
                self.planner._build_joint_state(q),
            )
            self.proxy.carried = True
            self.planner.motion_planner.update_world(
                self.Scene.create(self.proxy.model("grasp_high_lift_preflight"))
            )
            attempts = []
            orientations = dict(lift_orientation_candidates(orientation, self.cabinet_pose.inward))
            for lift_orientation in (
                "tilt_two_thirds",
                "tilt_one_third",
                "horizontal",
                "keep_grasp",
            ):
                high_rotation = orientations[lift_orientation]
                clearances = (
                    HIGH_LIFT_CLEARANCES
                    if variant == 0
                    else (0.08, 0.12, 0.05) if variant == 1 else (0.05, 0.08, 0.12)
                )
                for clearance in clearances:
                    high_center = vertical_lift_centers(
                        object_position + [0.0, 0.0, 0.08],
                        self.fruit_collision_points,
                        high_rotation @ relative_rotation,
                        self.z + self.DG["rim_z"] * self.sz,
                        clearance=clearance,
                    )[-1]
                    tcp = high_center - high_rotation @ relative + high_rotation[:, 0] * self.TCP
                    result = self.planner.plan_path(q, self.pose(tcp, high_rotation), self.identity)
                    attempts.append(
                        {
                            "orientation": lift_orientation,
                            "clearance_m": clearance,
                            "status": result["status"],
                            "diagnostics": result.get("diagnostics"),
                        }
                    )
                    print("[GRASP HEIGHT TRY]", attempts[-1], flush=True)
                    if result["status"] == "Success":
                        break
                if result["status"] == "Success":
                    break
            return {
                "status": result["status"],
                "diagnostics": result.get("diagnostics"),
                "clearance_m": clearance,
                "lift_orientation": lift_orientation,
                "attempts": attempts,
                "target_center_world_m": high_center.tolist(),
                "geometry": "virtual carried convex hull spheres; no physical motion",
                "scope": "high pose screening; actual post-grasp vertical chain rechecked from measured state",
            }
        finally:
            self.carry_manager.detach("attached_object")
            self.proxy.carried = previous_carried
            self.planner.motion_planner.update_world(
                self.Scene.create(self.proxy.model("pick_hover"))
            )

    def plan_empty_hand_exit(self, start_q, tcp, rotation, probe=False):
        """Plan release-to-home or a separating wrist pose; never execute a probe."""
        from tasks.ICL053_put_object_cabinet.native.common.fruit_geometry import (
            post_release_exit_candidates,
        )

        previous = self.proxy.carried
        restore_spheres = (
            self.report.get("attachment", {}).get("spheres_link6")
            if probe and self.carried
            else None
        )
        attempts = []
        try:
            if restore_spheres is not None:
                self.carry_manager.detach("attached_object")
            self.proxy.carried = False
            self.planner.motion_planner.update_world(
                self.Scene.create(self.proxy.model("place_retreat_probe"))
            )
            home = self.planner.plan_joint(list(start_q), self.home_q[self.active_arm])
            attempts.append(
                {
                    "phase": "place_retreat_home",
                    "status": home["status"],
                    "diagnostics": home.get("diagnostics"),
                }
            )
            if home["status"] == "Success":
                return {"mode": "home", "plan": home, "attempts": attempts}
            for label, point, orientation in post_release_exit_candidates(
                tcp, rotation, self.cabinet_pose.outward
            ):
                plan = self.planner.plan_path(
                    list(start_q), self.pose(point, orientation), self.identity
                )
                attempts.append(
                    {
                        "phase": label,
                        "status": plan["status"],
                        "diagnostics": plan.get("diagnostics"),
                    }
                )
                if plan["status"] == "Success":
                    return {
                        "mode": "cartesian",
                        "label": label,
                        "tcp": point,
                        "rotation": orientation,
                        "plan": plan,
                        "attempts": attempts,
                    }
            return {"mode": "failed", "attempts": attempts}
        finally:
            if restore_spheres is not None:
                self.carry_manager.update(
                    self.torch.as_tensor(
                        restore_spheres, device="cuda:0", dtype=self.torch.float32
                    ),
                    self.planner._build_joint_state(
                        self.array(self.left.data.joint_pos[0])[self.ai].tolist()
                    ),
                )
            self.proxy.carried = previous
