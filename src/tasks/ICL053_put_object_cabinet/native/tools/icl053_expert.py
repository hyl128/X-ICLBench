"""Open a drawer, place the target inside, close it, and verify the result."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks.ICL053_put_object_cabinet.native.common.environment import CabinetEpisode
from tasks.ICL053_put_object_cabinet.native.common.clean_scene import CleanScene
from tasks.ICL053_put_object_cabinet.native.common.clean_capture import CleanCapture
from tasks.ICL053_put_object_cabinet.native.common.clean_collision import CleanCollision
from tasks.ICL053_put_object_cabinet.native.common.clean_motion import CleanMotion
from tasks.ICL053_put_object_cabinet.native.common.hard_scene import HardScene
from tasks.ICL053_put_object_cabinet.native.common.hard_capture import HardCapture
from tasks.ICL053_put_object_cabinet.native.common.hard_collision import HardCollision
from tasks.ICL053_put_object_cabinet.native.common.hard_motion import HardMotion
from tasks.ICL053_put_object_cabinet.native.common.recording import CabinetRecording


class PutObjectCabinet(CabinetRecording, CabinetEpisode):
    """ICL053 task semantics shared by its retained Clean and Hard experts."""

    task_id = "ICL053_put_object_cabinet"

    def evaluate(self):
        self.verify_task(self.block)
        return self.report.get("independent_task_success") is True


class CleanPutObjectCabinet(
    CleanScene, CleanCapture, CleanCollision, CleanMotion, PutObjectCabinet
):

    def open_drawer(self):
        self.move(
            self.handle() + self.cabinet_pose.outward * 0.06, self.handle_rot, "handle_approach"
        )
        self.move(self.handle(), self.handle_rot, "handle_grasp")
        self.grip(self.GRIP_CLOSE, "handle_close")
        for q in [0.09]:
            self.move(self.cabinet_pose.to_world(self.raw_center, q), self.handle_rot, f"pull_{q}")
            if self.opening() < q - 0.015:
                raise RuntimeError("handle not following")
        self.guard_open = True
        self.report["open_guard"]["enabled"] = True
        self.grip(self.GRIP_OPEN, "handle_release")
        h = self.handle()
        self.clearance_anchor = self.cabinet_pose.corridor_coordinates(self.measured_tcp())
        self.move(
            h + self.cabinet_pose.outward * float(self.MOTION["post_open_retreat_m"]),
            self.handle_rot,
            "clear_back_single",
        )
        self.clearance_anchor = self.cabinet_pose.corridor_coordinates(self.measured_tcp())
        self.prepare_dynamic_return()
        self.report["post_open_clearance"] = {
            "parameters": self.MOTION,
            "tcp_world_m": self.measured_tcp().tolist(),
            "anchor_cabinet_m": self.clearance_anchor.tolist(),
            "next_action": "return_home",
        }
        self.snapshot("retreated_and_staged_at_side")
        self.mark("open_drawer")

    def pick_object(self, obj):
        low_z = 0.95
        pos = self.array(obj.get_world_pose()[0])
        g = pos - [0, 0, 0.003]
        grasp_down = self.np.column_stack([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.move([g[0], g[1], low_z], grasp_down, "pick_hover")
        self.move(g + [0, 0, 0.08], grasp_down, "pick_approach")
        self.move(g, grasp_down, "pick_descend")
        self.grip(self.GRIP_CLOSE, "pick_close")
        self.attach_collision(obj)
        self.move(g + [0, 0, 0.08], grasp_down, "pick_lift")
        j6 = float(self.array(self.left.data.joint_pos[0])[self.ai][5])
        self.report["wrist_joint6_after_pick_rad"] = j6
        print("[WRIST] joint6 after pick", round(j6, 3), flush=True)
        rise = float(self.array(obj.get_world_pose()[0])[2] - pos[2])
        self.report["lift_m"] = rise
        if rise < 0.04:
            raise RuntimeError("object not lifted")
        self.mark("pick_object")

    def place_in_drawer(self, obj):

        def move_center(center, rot, label):
            link = self.np.asarray(center) - rot @ self.carry_relative
            self.move(link + rot[:, 0] * self.TCP, rot, label)

        bi = self.left.body_names.index("link6")
        held_rot = self.t3d.quaternions.quat2mat(self.array(self.left.data.body_link_quat_w[0, bi]))
        approach = self.cabinet_pose.inward
        jaw = held_rot[:, 1] - approach * self.np.dot(approach, held_rot[:, 1])
        if self.np.linalg.norm(jaw) < 1e-06:
            jaw = -self.cabinet_pose.rotation[:, 1]
        jaw = jaw / self.np.linalg.norm(jaw)
        horizontal = self.np.column_stack([approach, jaw, self.np.cross(approach, jaw)])
        center = self.array(obj.get_world_pose()[0])
        move_center([center[0], center[1], 1.0], held_rot, "pre_rotation_lift")
        center = self.array(obj.get_world_pose()[0])
        move_center(center, horizontal, "horizontal_held_block")
        rim = self.z + self.DG["rim_z"] * self.sz
        floor = self.z + self.DG["floor_z"] * self.sz
        horizontal_half_height = (
            self.block_half * self.np.abs((horizontal @ self.carry_rotation)[2]).sum()
        )
        center = self.array(obj.get_world_pose()[0])
        carry = rim + 0.05 + horizontal_half_height
        self.report["carry_height"] = {
            "object_center_z_m": carry,
            "drawer_rim_z_m": rim,
            "estimated_object_bottom_clearance_m": carry - horizontal_half_height - rim,
        }
        print("[CARRY HEIGHT]", self.report["carry_height"], flush=True)
        move_center([center[0], center[1], carry], horizontal, "carry_raise_in_place")
        drawer_inner = self.DG["inner_front_x"]
        cabinet_front = min(
            (
                m["bounds"]["min"][0]
                for m in self.detailed_geo["mesh_bounds"]
                if "/link_0/visuals/" in m["path"] and m["bounds"]
            )
        )
        inner_y = drawer_inner * self.cfg["scale"] - self.opening()
        front_y = cabinet_front * self.cfg["scale"]
        if front_y - inner_y < 2 * self.block_half + 0.005:
            raise RuntimeError(f"drawer gap too small for block: {front_y - inner_y:.3f} m")
        held_world_rotation = horizontal @ self.carry_rotation
        lateral_half = (
            self.block_half
            * self.np.abs(self.cabinet_pose.rotation[:, 1] @ held_world_rotation).sum()
        )
        lateral_limits = [
            self.DG["cavity_y"][0] * self.cfg["scale"] + lateral_half + 0.005,
            self.DG["cavity_y"][1] * self.cfg["scale"] - lateral_half - 0.005,
        ]
        from tasks.ICL053_put_object_cabinet.native.common.placement import lateral_placement

        (place_y, placement_info) = lateral_placement(
            self.cabinet_pose,
            self.bases[self.active_arm],
            lateral_limits,
            manual=self.PLACE_LOCAL_Y,
        )
        desired_xy = self.cabinet_pose.metric_to_world([(inner_y + front_y) / 2, place_y, 0.0])[
            :2
        ].tolist()
        self.report["place_target"] = {
            **placement_info,
            "pick_arm": self.active_arm,
            "gap_local_x_m": [inner_y, front_y],
            "center_world_xy_m": desired_xy,
            "carry_center_z_m": carry,
            "drawer_rim_z_m": rim,
        }
        print("[PLACE TARGET]", self.report["place_target"], flush=True)
        move_center([*desired_xy, carry], horizontal, "carry_over_drawer")
        release = self.np.array([*desired_xy, rim + 0.025 + horizontal_half_height])
        self.report["place_target"]["release_center_z_m"] = float(release[2])
        move_center(release, horizontal, "place_lower")
        self.grip(self.GRIP_OPEN, "place_release")
        self.detach_collision()
        self.guard_open = False
        self.report["open_guard"]["disabled_after"] = "place_release"
        self.report["open_guard"]["opening_at_release_m"] = self.opening()
        lp = self.array(self.left.data.body_link_pos_w[0, bi])
        lr = self.t3d.quaternions.quat2mat(self.array(self.left.data.body_link_quat_w[0, bi]))
        tcp = lp + lr[:, 0] * self.TCP
        self.move(tcp - horizontal[:, 0] * 0.06, horizontal, "place_retreat")
        self.step(250)
        if (
            not self.inside_drawer(obj)
            or self.np.linalg.norm(self.array(obj.get_linear_velocity())) > 0.02
        ):
            raise RuntimeError("object placement verification failed")
        self.mark("place_in_drawer")

    def close_drawer(self, obj):
        if not self.inside_drawer(obj):
            raise RuntimeError("cannot close: object not inside")
        h = self.handle()
        self.move(h + self.cabinet_pose.outward * 0.08, self.handle_rot, "close_approach")
        self.move(h, self.handle_rot, "close_grasp")
        self.grip(self.GRIP_CLOSE, "close_gripper")
        self.guard_open = False
        for q in self.np.linspace(self.opening(), 0.002, 4)[1:]:
            self.move(
                self.cabinet_pose.to_world(self.raw_center, q), self.handle_rot, f"push_{q:.3f}"
            )
            if abs(self.opening() - q) > 0.015:
                raise RuntimeError("drawer closing not following")
        self.grip(self.GRIP_OPEN, "release_closed")
        self.move(
            self.handle() + self.cabinet_pose.outward * 0.08, self.handle_rot, "final_backoff"
        )
        self.step(250)
        self.mark("close_drawer")

    def verify_task(self, obj):
        checks = {
            "closed": abs(self.opening()) < 0.005,
            "object_inside": self.inside_drawer(obj),
            "object_still": bool(self.np.linalg.norm(self.array(obj.get_linear_velocity())) < 0.02),
            "grippers_open": bool(
                all(
                    (
                        self.np.min(self.array(ar.data.joint_pos[0])[self.gi]) > 0.035
                        for ar in self.arms.values()
                    )
                )
            ),
        }
        self.report["final_checks"] = checks
        if not all(checks.values()):
            raise RuntimeError("final task check failed")
        self.report["independent_task_success"] = True
        self.mark("verify_task")

    def run_expert(self):
        self.TIE_TOL_M = float(self.ROB["arm_assignment"]["tie_tolerance_m"])
        self.TIE_RULE = self.ROB["arm_assignment"]["tie_rule"]
        self.drawer_arm = self.nearest(self.handle0)
        self.pick_arm = self.nearest(self.array(self.block.get_world_pose()[0]))
        self.report["arm_assignment"] = {
            "drawer_arm": self.drawer_arm,
            "pick_arm": self.pick_arm,
            "tie_tolerance_m": self.TIE_TOL_M,
            "tie_rule": self.TIE_RULE,
            "handle_dist_m": {
                n: float(self.np.linalg.norm(self.bases[n][:2] - self.handle0[:2]))
                for n in self.arms
            },
            "block_dist_m": {
                n: float(
                    self.np.linalg.norm(
                        self.bases[n][:2] - self.array(self.block.get_world_pose()[0])[:2]
                    )
                )
                for n in self.arms
            },
        }
        print("[ARM] assignment", self.report["arm_assignment"], flush=True)
        self.use_arm(self.drawer_arm)
        self.open_drawer()
        self.go_home(f"{self.drawer_arm}_home_after_open")
        self.use_arm(self.pick_arm)
        self.pick_object(self.block)
        self.place_in_drawer(self.block)
        self.go_home(f"{self.pick_arm}_home_after_place")
        self.use_arm(self.drawer_arm)
        self.close_drawer(self.block)
        self.go_home(f"{self.drawer_arm}_home_after_close")


class HardPutObjectCabinet(HardScene, HardCapture, HardCollision, HardMotion, PutObjectCabinet):

    def open_drawer(self):
        self.move(
            self.handle() + self.cabinet_pose.outward * 0.06, self.handle_rot, "handle_approach"
        )
        self.move(self.handle(), self.handle_rot, "handle_grasp")
        self.grip(self.GRIP_CLOSE, "handle_close")
        open_target = float(self.HARD.get("drawer_open_target_m", 0.09))
        if not 0.05 <= open_target <= 0.66 * self.cfg["scale"] - 0.01:
            raise ValueError("drawer_open_target_m must fit inside the scaled drawer travel")
        for q in [0.09, open_target] if open_target > 0.09 else [open_target]:
            self.move(self.cabinet_pose.to_world(self.raw_center, q), self.handle_rot, f"pull_{q}")
            if self.opening() < q - 0.015:
                raise RuntimeError("handle not following")
        self.guard_open = True
        self.report["open_guard"]["enabled"] = True
        self.grip(self.GRIP_OPEN, "handle_release")
        h = self.handle()
        self.clearance_anchor = self.cabinet_pose.corridor_coordinates(self.measured_tcp())
        retreat_m = 0.04 if self.REAL_LAYOUT else float(self.MOTION["post_open_retreat_m"])
        retreat_plan = None
        needs_return = self.REAL_LAYOUT and (
            self.report["arm_assignment"]["drawer_arm"] == self.report["arm_assignment"]["pick_arm"]
            or bool(self.SC.get("return_opening_arm_before_pick", False))
        )
        if needs_return:
            from tasks.ICL053_put_object_cabinet.native.common.retreat import (
                backward_clearance_targets,
            )

            retreat_m = float(
                self.SC.get("pre_home_retreat_by_target_m", {}).get(
                    self.TARGET["name"], self.SC.get("pre_home_retreat_m", 0.12)
                )
            )
            release_tcp = self.measured_tcp().copy()
            release_opening = self.opening()
            entry = {
                "required_retreat_m": retreat_m,
                "release_tcp_world_m": release_tcp.tolist(),
                "opening_before_m": release_opening,
                "waypoints": [],
                "verified": False,
            }
            self.report["pre_home_backward_clearance"] = entry
            if float(self.np.min(self.array(self.left.data.joint_pos[0])[self.gi])) < 0.035:
                raise RuntimeError("Opening gripper has not released before backward clearance")
            planned = []
            current = self.array(self.left.data.joint_pos[0])[self.ai]
            origin = release_tcp
            for number, destination in enumerate(
                backward_clearance_targets(release_tcp, self.cabinet_pose.outward, retreat_m), 1
            ):
                label = f"clear_back_return_{number:02d}"
                self.planner.motion_planner.update_world(self.Scene.create(self.proxy.model(label)))
                selected_rot = self.handle_rot
                if self.SC.get("adaptive_backoff_orientation", False):
                    rotations = [self.handle_rot]
                    for degrees in (15, -15, 30, -30):
                        for axis in self.np.eye(3):
                            rotations.append(
                                self.handle_rot
                                @ self.t3d.axangles.axangle2mat(axis, self.math.radians(degrees))
                            )
                    probes = []
                    trial = None
                    for rotation in rotations:
                        candidate = self.planner.plan_path(
                            current.tolist(), self.pose(destination, rotation), self.identity
                        )
                        probe = {"status": candidate["status"]}
                        probes.append(probe)
                        if candidate["status"] != "Success":
                            continue
                        path = self.np.vstack([current, candidate["position"]])
                        probe["maximum_wrist_bend_rad"] = float(
                            self.np.max(self.np.abs(path[:, 4]))
                        )
                        if probe["maximum_wrist_bend_rad"] > 1.5:
                            probe["rejected"] = "avoid_observed_wrist_stall_region"
                            continue
                        try:
                            self.check_retreat_trajectory(path, label, origin)
                            self.check_retreat_trajectory(
                                self.np.vstack(
                                    [current, self.sample_actions(candidate["position"], label)]
                                ),
                                label,
                                origin,
                            )
                        except RuntimeError as exc:
                            if not str(exc).startswith("retreat safety corridor rejected:"):
                                raise
                            probe["rejected"] = str(exc)
                            continue
                        trial = candidate
                        selected_rot = rotation
                        probe["selected"] = True
                        break
                    entry.setdefault("orientation_probes", []).append(
                        {"phase": label, "candidates": probes}
                    )
                    if trial is None:
                        raise RuntimeError(
                            "No checked adaptive wrist orientation for backward clearance: " + label
                        )
                else:
                    trial = self.planner.plan_path(
                        current.tolist(), self.pose(destination, self.handle_rot), self.identity
                    )
                entry["waypoints"].append(
                    {
                        "phase": label,
                        "destination_world_m": destination.tolist(),
                        "status": trial["status"],
                    }
                )
                if trial["status"] != "Success":
                    raise RuntimeError(
                        "No checked backward clearance path before return home: " + label
                    )
                self.check_retreat_trajectory(
                    self.np.vstack([current, trial["position"]]), label, origin
                )
                self.check_retreat_trajectory(
                    self.np.vstack([current, self.sample_actions(trial["position"], label)]),
                    label,
                    origin,
                )
                planned.append((label, destination, selected_rot, trial))
                current = self.np.asarray(trial["position"])[-1]
                origin = destination
            for label, destination, selected_rot, trial in planned:
                if (
                    self.report["moves"]
                    and self.report["moves"][-1].get("joint_error_rad", 0) > 0.03
                ):
                    trial = None
                self.move(destination, selected_rot, label, prepared_plan=trial)
            displacement = self.measured_tcp() - release_tcp
            measured_retreat = float(self.np.dot(displacement, self.cabinet_pose.outward))
            transverse = float(
                self.np.linalg.norm(displacement - self.cabinet_pose.outward * measured_retreat)
            )
            opening_change = abs(self.opening() - release_opening)
            entry.update(
                measured_retreat_m=measured_retreat,
                transverse_error_m=transverse,
                opening_after_m=self.opening(),
                opening_change_m=opening_change,
            )
            if measured_retreat < retreat_m - 0.005 or transverse > 0.005 or opening_change > 0.01:
                raise RuntimeError(
                    "Backward clearance not physically verified; refusing return home"
                )
            entry["verified"] = True
        else:
            self.move(
                h + self.cabinet_pose.outward * retreat_m,
                self.handle_rot,
                "clear_back_short" if self.REAL_LAYOUT else "clear_back_single",
                prepared_plan=retreat_plan,
            )
        self.clearance_anchor = self.cabinet_pose.corridor_coordinates(self.measured_tcp())
        if not self.REAL_LAYOUT:
            self.prepare_dynamic_return()
        self.report["post_open_clearance"] = {
            "parameters": self.MOTION,
            "tcp_world_m": self.measured_tcp().tolist(),
            "anchor_cabinet_m": self.clearance_anchor.tolist(),
            "retreat_m": retreat_m,
            "next_action": (
                "checked_return_home_then_pick"
                if needs_return or not self.REAL_LAYOUT
                else "switch_to_pick_arm"
            ),
        }
        self.snapshot("retreated_and_staged_at_side")
        self.mark("open_drawer")

    def pick_object(self, obj):
        low_z = 0.95
        pos = self.array(obj.get_world_pose()[0])
        g = pos - [0, 0, 0.003]
        grasp_down = self.np.column_stack([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        hover_plan = None
        if self.REAL_LAYOUT:
            from tasks.ICL053_put_object_cabinet.native.common.real_layout import (
                top_grasp_candidates,
                X5_CLOSED_FINGER_GAP_M,
            )

            (_, quat) = obj.get_world_pose()
            candidates = top_grasp_candidates(
                pos,
                self.t3d.quaternions.quat2mat(self.array(quat)),
                self.fruit_collision_points,
                max_opening_m=2 * self.GRIP_OPEN + X5_CLOSED_FINGER_GAP_M,
            )
            if not candidates:
                raise RuntimeError(
                    "real-layout target exceeds supported top-grasp opening; side grasp is not implemented"
                )
            offset = 2 * int(self.report.get("motion_variant", 0)) % len(candidates)
            candidates = candidates[offset:] + candidates[:offset]
            hover_heights = [low_z]
            if self.TARGET["name"] == "peach":
                hover_heights.extend((h for h in (0.9, 0.87, 1.0) if h >= float(g[2]) + 0.07))
            candidates = [
                {**candidate, "hover_z_m": height}
                for height in hover_heights
                for candidate in candidates
            ]
            self.planner.motion_planner.update_world(
                self.Scene.create(self.proxy.model("pick_hover"))
            )
            attempts = []
            for candidate in candidates:
                orientation = candidate["rotation"]
                plan = self.planner.plan_path(
                    self.array(self.left.data.joint_pos[0])[self.ai].tolist(),
                    self.pose([g[0], g[1], candidate["hover_z_m"]], orientation),
                    self.identity,
                )
                attempt = {
                    "width_m": candidate["width_m"],
                    "jaw_yaw_deg": candidate["jaw_yaw_deg"],
                    "hover_z_m": candidate["hover_z_m"],
                    "sign": candidate["sign"],
                    "status": plan["status"],
                    "diagnostics": plan.get("diagnostics"),
                }
                attempts.append(attempt)
                if plan["status"] == "Success":
                    high_probe = self.probe_grasp_high_lift(
                        pos,
                        self.t3d.quaternions.quat2mat(self.array(quat)),
                        g,
                        orientation,
                        plan,
                        int(self.report.get("motion_variant", 0)),
                    )
                    attempt["high_lift_preflight"] = high_probe
                    print("[GRASP HIGH PREFLIGHT]", attempt, flush=True)
                    if high_probe["status"] != "Success":
                        continue
                    self.report["grasp_high_profile"] = high_probe
                    grasp_down = orientation
                    hover_plan = plan
                    low_z = candidate["hover_z_m"]
                    break
            self.report["real_layout_grasp"] = {
                "policy": "mesh_width_filtered_top_grasp_v1",
                "attempts": attempts,
            }
            print("[REAL LAYOUT GRASP]", self.report["real_layout_grasp"], flush=True)
            if hover_plan is None:
                self.report["moves"].append(
                    {
                        "phase": "pick_grasp_high_preflight",
                        "status": "Fail",
                        "diagnostics": {"candidates_tried": len(attempts)},
                    }
                )
                raise RuntimeError("real-layout top-grasp hover/high-lift preflight failed")
        elif self.TARGET["name"] == "banana":
            from tasks.ICL053_put_object_cabinet.native.common.fruit_geometry import banana_grasp

            (_, quat) = obj.get_world_pose()
            (g, orientations, grasp_info) = banana_grasp(
                pos, self.t3d.quaternions.quat2mat(self.array(quat)), self.fruit_collision_points
            )
            if grasp_info["midsection_width_m"] + 0.004 > 2 * self.GRIP_OPEN:
                raise RuntimeError("banana midsection exceeds gripper opening")
            low_z = max(low_z, float(g[2]) + 0.1)
            self.planner.motion_planner.update_world(
                self.Scene.create(self.proxy.model("pick_hover"))
            )
            attempts = []
            for index, orientation in enumerate(orientations):
                plan = self.planner.plan_path(
                    self.array(self.left.data.joint_pos[0])[self.ai].tolist(),
                    self.pose([g[0], g[1], low_z], orientation),
                    self.identity,
                )
                attempts.append(
                    {
                        "orientation_index": index,
                        "status": plan["status"],
                        "diagnostics": plan.get("diagnostics"),
                    }
                )
                if plan["status"] == "Success":
                    grasp_down = orientation
                    hover_plan = plan
                    grasp_info["selected_orientation_index"] = index
                    grasp_info["jaw_axis_world"] = orientation[:, 1].tolist()
                    break
            self.report["banana_grasp"] = {**grasp_info, "planning_attempts": attempts}
            print("[BANANA GRASP]", self.report["banana_grasp"], flush=True)
            if hover_plan is None:
                raise RuntimeError("planning failed: banana pick_hover orientations")
        self.report["pick_grasp_rotation_world"] = grasp_down.tolist()
        self.move([g[0], g[1], low_z], grasp_down, "pick_hover", prepared_plan=hover_plan)
        self.move(g + [0, 0, 0.08], grasp_down, "pick_approach")
        self.move(g, grasp_down, "pick_descend")
        self.grip(self.GRIP_CLOSE, "pick_close")
        self.attach_collision(obj)
        self.move(g + [0, 0, 0.08], grasp_down, "pick_lift")
        j6 = float(self.array(self.left.data.joint_pos[0])[self.ai][5])
        self.report["wrist_joint6_after_pick_rad"] = j6
        print("[WRIST] joint6 after pick", round(j6, 3), flush=True)
        rise = float(self.array(obj.get_world_pose()[0])[2] - pos[2])
        self.report["lift_m"] = rise
        if rise < 0.04:
            raise RuntimeError("object not lifted")
        self.raise_picked_object(obj)
        self.mark("pick_object")

    def place_in_drawer(self, obj):

        def move_center(center, rot, label, prepared_plan=None):
            link = self.np.asarray(center) - rot @ self.carry_relative
            self.move(link + rot[:, 0] * self.TCP, rot, label, prepared_plan=prepared_plan)

        bi = self.left.body_names.index("link6")
        held_rot = self.t3d.quaternions.quat2mat(self.array(self.left.data.body_link_quat_w[0, bi]))
        approach = self.cabinet_pose.inward
        jaw = held_rot[:, 1] - approach * self.np.dot(approach, held_rot[:, 1])
        if self.np.linalg.norm(jaw) < 1e-06:
            jaw = -self.cabinet_pose.rotation[:, 1]
        jaw = jaw / self.np.linalg.norm(jaw)
        horizontal = self.np.column_stack([approach, jaw, self.np.cross(approach, jaw)])
        is_banana = self.TARGET["name"] == "banana"
        rim = self.z + self.DG["rim_z"] * self.sz
        floor = self.z + self.DG["floor_z"] * self.sz
        drawer_inner = self.DG["inner_front_x"]
        cabinet_front = min(
            (
                m["bounds"]["min"][0]
                for m in self.detailed_geo["mesh_bounds"]
                if "/link_0/visuals/" in m["path"] and m["bounds"]
            )
        )
        inner_y = drawer_inner * self.cfg["scale"] - self.opening()
        front_y = cabinet_front * self.cfg["scale"]
        from tasks.ICL053_put_object_cabinet.native.common.placement import lateral_placement
        from tasks.ICL053_put_object_cabinet.native.common.transfer import (
            opening_candidates,
            transfer_candidates,
            banana_carry_orientations,
        )

        self.report["place_planning_attempts"] = []
        current_q = self.array(self.left.data.joint_pos[0])[self.ai].tolist()
        selected = None
        selected_lower_plan = None
        if self.REAL_LAYOUT:
            self.report["real_layout_transfer_policy"] = {
                "version": "preplan_all_orientations_v1",
                "in_place_rotation_during_search": False,
                "preplan_lowering_for_horizontal": True,
            }
        orientations = banana_carry_orientations(held_rot, horizontal)
        if self.REAL_LAYOUT and self.report.get("pick_grasp_rotation_world") is not None:
            original_grasp = self.np.asarray(self.report["pick_grasp_rotation_world"], dtype=float)
            if not any(
                (self.np.allclose(original_grasp, r, atol=1e-06) for (_, r) in orientations)
            ):
                orientations.append(("restore_pick_grasp", original_grasp))
            orientations.sort(
                key=lambda item: self.projected_mesh_half_extent(
                    self.fruit_collision_points, item[1] @ self.carry_rotation, [0.0, 0.0, 1.0]
                )
            )
            if self.TARGET["name"] in {"brown_block", "small_pumpkin"}:
                orientations.sort(key=lambda item: item[0] != "keep_grasp")
            from scipy.spatial.transform import Rotation

            for angle in (-90, -60, -30, 30, 60, 90):
                spun = Rotation.from_euler("z", angle, degrees=True).as_matrix() @ horizontal
                if not any((self.np.allclose(spun, r, atol=1e-06) for (_, r) in orientations)):
                    orientations.append((f"yaw_{angle:+d}", spun))
        self.report["place_high_transfer_policy"] = {
            "allow_diagonal_descent_to_opening": True,
            "clearance_candidates_m": [0.12, 0.08, 0.05],
            "restore_original_grasp_candidate": True,
        }
        gentle_banana = (
            is_banana
            and self.HARD.get("banana_placement", {}).get("policy") == "flat_center_first_v1"
        )
        if gentle_banana:
            orientations.sort(
                key=lambda item: self.projected_mesh_half_extent(
                    self.fruit_collision_points, item[1] @ self.carry_rotation, [0.0, 0.0, 1.0]
                )
            )
        seen_high_targets = set()
        for orientation_name, orientation in orientations:
            if (
                not self.REAL_LAYOUT
                and (not is_banana)
                and (orientation_name == "horizontal")
                and (not self.report.get("post_pick_vertical_lift"))
            ):
                center = self.array(obj.get_world_pose()[0])
                move_center([center[0], center[1], 1.0], held_rot, "pre_rotation_lift")
                center = self.array(obj.get_world_pose()[0])
                move_center(center, horizontal, "horizontal_held_block")
                half_height = self.projected_mesh_half_extent(
                    self.fruit_collision_points, horizontal @ self.carry_rotation, [0.0, 0.0, 1.0]
                )
                center = self.array(obj.get_world_pose()[0])
                carry = rim + 0.05 + half_height
                move_center([center[0], center[1], carry], horizontal, "carry_raise_in_place")
                current_q = self.array(self.left.data.joint_pos[0])[self.ai].tolist()
            held_world_rotation = orientation @ self.carry_rotation
            half_height = self.projected_mesh_half_extent(
                self.fruit_collision_points, held_world_rotation, [0.0, 0.0, 1.0]
            )
            opening_half = self.projected_mesh_half_extent(
                self.fruit_collision_points, held_world_rotation, self.cabinet_pose.rotation[:, 0]
            )
            lateral_half = self.projected_mesh_half_extent(
                self.fruit_collision_points, held_world_rotation, self.cabinet_pose.rotation[:, 1]
            )
            lateral_limits = [
                self.DG["cavity_y"][0] * self.cfg["scale"] + lateral_half + 0.005,
                self.DG["cavity_y"][1] * self.cfg["scale"] - lateral_half - 0.005,
            ]
            try:
                (place_y, placement_info) = lateral_placement(
                    self.cabinet_pose,
                    self.bases[self.active_arm],
                    lateral_limits,
                    manual=self.PLACE_LOCAL_Y,
                )
                opening_xs = opening_candidates(
                    inner_y, front_y, opening_half, margin=0.005 + self.collision_margin_m
                )
                lateral_candidates = transfer_candidates(
                    place_y, lateral_limits, rim, half_height, manual=self.PLACE_LOCAL_Y is not None
                )
                variant = int(self.report.get("motion_variant", 0))
                compact_target = (
                    self.REAL_LAYOUT and self.TARGET["name"] in self.COMPACT_DROP_TARGETS
                )
                if compact_target:
                    lateral_candidates.sort(key=lambda c: (c["clearance_m"], abs(c["local_y_m"])))
                    opening_xs.sort(key=lambda value: abs(value - (inner_y + front_y) / 2))
                if variant == 1 and (not compact_target):
                    lateral_candidates.sort(
                        key=lambda c: (
                            abs(c["local_y_m"]),
                            {0.04: 0, 0.03: 1, 0.05: 2}[round(c["clearance_m"], 2)],
                        )
                    )
                if variant == 1 and (not compact_target):
                    opening_xs.sort(key=lambda value: abs(value - (inner_y + front_y) / 2))
                elif variant == 2 and (not compact_target):
                    lateral_candidates.sort(
                        key=lambda c: (
                            {0.03: 0, 0.04: 1, 0.05: 2}[round(c["clearance_m"], 2)],
                            abs(c["local_y_m"]),
                        )
                    )
                if gentle_banana:
                    opening_xs.sort(key=lambda value: abs(value - (inner_y + front_y) / 2))
                    lateral_candidates.sort(
                        key=lambda entry: (abs(entry["local_y_m"]), entry["clearance_m"])
                    )
            except ValueError as exc:
                self.report["place_planning_attempts"].append(
                    {
                        "orientation": orientation_name,
                        "status": "geometry_rejected",
                        "error": str(exc),
                    }
                )
                continue
            candidates = [
                {**entry, "local_x_m": x} for x in opening_xs for entry in lateral_candidates
            ]
            for candidate in candidates:
                staged = self.report.get("post_pick_vertical_lift")
                if staged is not None:
                    candidate = dict(candidate)
                    requested_clearance = {0.05: 0.12, 0.04: 0.08, 0.03: 0.05}[
                        round(candidate["clearance_m"], 2)
                    ]
                    candidate["center_z_m"] = rim + requested_clearance + half_height
                    candidate["clearance_m"] = requested_clearance
                    key = (
                        orientation_name,
                        *(round(candidate[k], 7) for k in ("local_x_m", "local_y_m", "center_z_m")),
                    )
                    if key in seen_high_targets:
                        continue
                    seen_high_targets.add(key)
                xy = self.cabinet_pose.metric_to_world(
                    [candidate["local_x_m"], candidate["local_y_m"], 0.0]
                )[:2]
                center = self.np.array([*xy, candidate["center_z_m"]])
                link = center - orientation @ self.carry_relative
                goal = self.pose(link + orientation[:, 0] * self.TCP, orientation)
                self.planner.motion_planner.update_world(
                    self.Scene.create(self.proxy.model("carry_over_drawer"))
                )
                plan = self.planner.plan_path(current_q, goal, self.identity)
                attempt = {
                    **candidate,
                    "orientation": orientation_name,
                    "center_world_xy_m": xy.tolist(),
                    "status": plan["status"],
                    "diagnostics": plan.get("diagnostics"),
                }
                if staged is not None and plan["status"] == "Success":
                    (_, bottoms) = self.carried_path_envelope(
                        self.np.vstack([current_q, plan["position"]])
                    )
                    clearance = float(bottoms.min() - rim)
                    attempt["path_minimum_bottom_clearance_m"] = clearance
                    from tasks.ICL053_put_object_cabinet.native.common.high_transfer import (
                        MIN_TRANSFER_CLEARANCE_M,
                    )

                    if clearance < MIN_TRANSFER_CLEARANCE_M:
                        attempt["status"] = "high_transfer_clearance_rejected"
                        self.report["place_planning_attempts"].append(attempt)
                        continue
                lower = None
                if (
                    self.REAL_LAYOUT
                    or is_banana
                    or orientation_name != "horizontal"
                    or self.report.get("post_pick_vertical_lift")
                ) and plan["status"] == "Success":
                    release = self.np.array([*xy, rim + 0.025 + half_height])
                    link = release - orientation @ self.carry_relative
                    self.planner.motion_planner.update_world(
                        self.Scene.create(self.proxy.model("place_lower"))
                    )
                    lower = self.planner.plan_path(
                        self.np.asarray(plan["position"])[-1].tolist(),
                        self.pose(link + orientation[:, 0] * self.TCP, orientation),
                        self.identity,
                    )
                    attempt.update(
                        lower_status=lower["status"], lower_diagnostics=lower.get("diagnostics")
                    )
                pumpkin_carry_drop = (
                    self.TARGET["name"] == "small_pumpkin"
                    and candidate["clearance_m"] <= 0.05 + 1e-06
                )
                if (
                    self.TARGET["name"] == "small_pumpkin"
                    and plan["status"] == "Success"
                    and (pumpkin_carry_drop or (lower is not None and lower["status"] == "Success"))
                ):
                    release_link = (
                        center if pumpkin_carry_drop else release
                    ) - orientation @ self.carry_relative
                    release_q = self.np.asarray(
                        plan["position"] if pumpkin_carry_drop else lower["position"]
                    )[-1]
                    exit_probe = self.plan_empty_hand_exit(
                        release_q,
                        release_link + orientation[:, 0] * self.TCP,
                        orientation,
                        probe=True,
                    )
                    attempt["release_exit_preflight"] = {
                        "mode": exit_probe["mode"],
                        "attempts": exit_probe["attempts"],
                    }
                    if exit_probe["mode"] == "failed":
                        attempt["status"] = "release_exit_preflight_failed"
                        self.report["place_planning_attempts"].append(attempt)
                        continue
                self.report["place_planning_attempts"].append(attempt)
                print("[PLACE TRY]", attempt, flush=True)
                short_drop_fallback = (
                    not is_banana
                    and lower is not None
                    and (lower["status"] != "Success")
                    and (
                        candidate["clearance_m"] <= 0.03 + 1e-06
                        or (
                            self.REAL_LAYOUT
                            and self.TARGET["name"] in self.COMPACT_DROP_TARGETS
                            and (candidate["clearance_m"] <= 0.05 + 1e-06)
                        )
                    )
                )
                if plan["status"] == "Success" and (
                    lower is None or lower["status"] == "Success" or short_drop_fallback
                ):
                    if short_drop_fallback:
                        attempt["lower_policy"] = "checked_carry_pose_5mm_fallback"
                    selected = (candidate, xy.tolist(), plan)
                    selected_lower_plan = (
                        lower if lower is not None and lower["status"] == "Success" else None
                    )
                    horizontal = orientation
                    horizontal_half_height = half_height
                    self.report["selected_transfer_orientation"] = orientation_name
                    break
            if selected is not None:
                break
        if selected is None:
            self.report["moves"].append(
                {
                    "phase": "carry_over_drawer",
                    "status": "Fail",
                    "diagnostics": {
                        "candidates_tried": len(self.report["place_planning_attempts"])
                    },
                }
            )
            print("[FLOW] carry_over_drawer Fail", flush=True)
            raise RuntimeError("planning failed: carry_over_drawer")
        (selected_candidate, desired_xy, prepared) = selected
        place_y = selected_candidate["local_y_m"]
        carry = selected_candidate["center_z_m"]
        self.report["carry_height"] = {
            "object_center_z_m": carry,
            "drawer_rim_z_m": rim,
            "estimated_object_bottom_clearance_m": carry - horizontal_half_height - rim,
            "orientation": self.report["selected_transfer_orientation"],
        }
        print("[CARRY HEIGHT]", self.report["carry_height"], flush=True)
        self.report["place_target"] = {
            **placement_info,
            "local_y_m": place_y,
            "pick_arm": self.active_arm,
            "gap_local_x_m": [inner_y, front_y],
            "local_x_m": selected_candidate["local_x_m"],
            "center_world_xy_m": desired_xy,
            "carry_center_z_m": carry,
            "drawer_rim_z_m": rim,
            "selected_clearance_m": selected_candidate["clearance_m"],
            "side": (
                "center"
                if abs(place_y) < 1e-08
                else "local_positive_y" if place_y > 0 else "local_negative_y"
            ),
        }
        print("[PLACE TARGET]", self.report["place_target"], flush=True)
        link = self.np.asarray([*desired_xy, carry]) - horizontal @ self.carry_relative
        opening_before_carry = self.opening()
        self.move(
            link + horizontal[:, 0] * self.TCP,
            horizontal,
            "carry_over_drawer",
            prepared_plan=prepared,
        )
        release = self.np.array([*desired_xy, rim + 0.025 + horizontal_half_height])
        self.report["place_target"]["release_center_z_m"] = float(release[2])
        lower_link = release - horizontal @ self.carry_relative
        self.planner.motion_planner.update_world(self.Scene.create(self.proxy.model("place_lower")))
        from tasks.ICL053_put_object_cabinet.native.common.cache import compatible_cached_lower

        compatibility = compatible_cached_lower(
            self.array(self.left.data.joint_pos[0])[self.ai],
            self.np.asarray(prepared["position"])[-1],
            opening_before_carry,
            self.opening(),
        )
        if selected_lower_plan is not None and compatibility["compatible"]:
            lower_plan = selected_lower_plan
            self.report["place_lower_planning"] = {
                "mode": "reuse_prechecked_lower",
                **compatibility,
            }
        else:
            attempts = []
            for retry in range(3):
                lower_plan = self.planner.plan_path(
                    self.array(self.left.data.joint_pos[0])[self.ai].tolist(),
                    self.pose(lower_link + horizontal[:, 0] * self.TCP, horizontal),
                    self.identity,
                )
                attempts.append(
                    {
                        "attempt": retry + 1,
                        "status": lower_plan["status"],
                        "diagnostics": lower_plan.get("diagnostics"),
                    }
                )
                if lower_plan["status"] == "Success":
                    break
            self.report["place_lower_planning"] = {
                "mode": "replan_from_measured_state",
                "attempts": attempts,
                **compatibility,
            }
        print("[LOWER PLAN]", self.report["place_lower_planning"], flush=True)
        checked_short_drop = (
            self.REAL_LAYOUT
            and self.TARGET["name"] in self.COMPACT_DROP_TARGETS
            and (selected_candidate["clearance_m"] <= 0.05 + 1e-06)
        )
        if checked_short_drop:
            self.report["place_lower_fallback"] = {
                "mode": "release_from_checked_5cm_carry_pose",
                "skipped_distance_m": float(carry - release[2]),
                "reason": "compact target is over the geometry-checked opening; avoid unnecessary descent near the rim",
            }
            self.report["place_target"]["release_center_z_m"] = float(carry)
            print("[PLACE LOWER] checked 5 cm compact-object drop", flush=True)
        elif lower_plan["status"] == "Success":
            move_center(release, horizontal, "place_lower", prepared_plan=lower_plan)
        elif (
            not is_banana
            and 0 <= carry - release[2] <= 0.006
            and (selected_candidate["clearance_m"] <= 0.03 + 1e-06)
        ):
            self.report["place_lower_fallback"] = {
                "mode": "release_from_checked_carry_pose",
                "skipped_distance_m": float(carry - release[2]),
                "planning_diagnostics": lower_plan.get("diagnostics"),
            }
            print(
                "[PLACE LOWER] release from checked carry pose; 5 mm lowering unavailable",
                flush=True,
            )
        else:
            self.report["moves"].append(
                {
                    "phase": "place_lower",
                    "status": "Fail",
                    "diagnostics": lower_plan.get("diagnostics"),
                }
            )
            print("[FLOW] place_lower Fail", flush=True)
            raise RuntimeError("planning failed: place_lower")
        release_opening = self.opening()
        self.report["release_dynamics"] = {
            "monitoring": True,
            "start_opening_m": release_opening,
            "min_opening_m": release_opening,
            "max_opening_m": release_opening,
            "peak_abs_velocity_m_s": 0.0,
            "sample_count": 0,
            "physics_dt_s": self.PHYSICS_DT,
            "target_mass_kg": float(self.TARGET["mass_kg"]),
        }
        self.grip(self.GRIP_OPEN, "place_release")
        self.detach_collision()
        self.guard_open = False
        self.report["open_guard"]["disabled_after"] = "place_release"
        self.report["open_guard"]["opening_at_release_m"] = self.opening()
        lp = self.array(self.left.data.body_link_pos_w[0, bi])
        lr = self.t3d.quaternions.quat2mat(self.array(self.left.data.body_link_quat_w[0, bi]))
        tcp = lp + lr[:, 0] * self.TCP
        from tasks.ICL053_put_object_cabinet.native.common.fruit_geometry import (
            post_release_retreat_targets,
        )

        retreat_attempts = []
        retreat_plan = None
        if self.TARGET["name"] == "small_pumpkin":
            exit_result = self.plan_empty_hand_exit(
                self.array(self.left.data.joint_pos[0])[self.ai], tcp, horizontal
            )
            self.report["post_release_exit"] = {
                "mode": exit_result["mode"],
                "attempts": exit_result["attempts"],
            }
            if exit_result["mode"] == "home":
                self.go_home("place_retreat_home", prepared_plan=exit_result["plan"])
                if self.report["moves"][-1]["home_error_rad"] > 0.03:
                    raise RuntimeError("Post-release return home tracking failed")
                retreat_plan = ("already_home", None, None)
            elif exit_result["mode"] == "cartesian":
                self.move(
                    exit_result["tcp"],
                    exit_result["rotation"],
                    exit_result["label"],
                    prepared_plan=exit_result["plan"],
                )
                retreat_plan = ("exit_executed", None, None)
            else:
                raise RuntimeError(
                    "planning failed: place_retreat including wrist rotation and direct home"
                )
        for label, retreat_tcp in (
            []
            if retreat_plan is not None
            else post_release_retreat_targets(tcp, horizontal, self.cabinet_pose.outward)
        ):
            self.planner.motion_planner.update_world(self.Scene.create(self.proxy.model(label)))
            trial = self.planner.plan_path(
                self.array(self.left.data.joint_pos[0])[self.ai].tolist(),
                self.pose(retreat_tcp, horizontal),
                self.identity,
            )
            retreat_attempts.append(
                {"label": label, "status": trial["status"], "diagnostics": trial.get("diagnostics")}
            )
            if trial["status"] == "Success":
                retreat_plan = (label, retreat_tcp, trial)
                break
        self.report["post_release_retreat_attempts"] = retreat_attempts
        print("[PLACE RETREAT]", retreat_attempts, flush=True)
        if retreat_plan is None:
            self.report["moves"].append(
                {
                    "phase": "place_retreat",
                    "status": "Fail",
                    "diagnostics": {"candidates_tried": len(retreat_attempts)},
                }
            )
            raise RuntimeError("planning failed: place_retreat")
        (label, retreat_tcp, trial) = retreat_plan
        if label not in {"already_home", "exit_executed"}:
            self.move(retreat_tcp, horizontal, label, prepared_plan=trial)
        self.step(self.PHYSICS_HZ)
        self.report["release_dynamics"]["monitoring"] = False
        self.report["release_dynamics"]["peak_to_peak_m"] = (
            self.report["release_dynamics"]["max_opening_m"]
            - self.report["release_dynamics"]["min_opening_m"]
        )
        print("[RELEASE DYNAMICS]", self.report["release_dynamics"], flush=True)
        placement_status = self.drawer_status(obj)
        self.report["placement_validation"] = placement_status
        print("[PLACEMENT CHECK]", placement_status, flush=True)
        if not placement_status["inside"] or placement_status["speed_m_s"] > 0.02:
            raise RuntimeError("object placement verification failed")
        self.mark("place_in_drawer")

    def close_drawer(self, obj):
        if not self.inside_drawer(obj):
            raise RuntimeError("cannot close: object not inside")
        h = self.handle()
        self.move(h + self.cabinet_pose.outward * 0.08, self.handle_rot, "close_approach")
        self.move(h, self.handle_rot, "close_grasp")
        self.grip(self.GRIP_CLOSE, "close_gripper")
        self.guard_open = False
        for q in self.np.linspace(self.opening(), 0.002, 4)[1:]:
            self.move(
                self.cabinet_pose.to_world(self.raw_center, q), self.handle_rot, f"push_{q:.3f}"
            )
            actual = self.opening()
            print(
                "[DRAWER CLOSE TRACK]",
                {"target_m": float(q), "actual_m": float(actual)},
                flush=True,
            )
            if actual - q > 0.015:
                raise RuntimeError("drawer closing not following")
        self.grip(self.GRIP_OPEN, "release_closed")
        self.move(
            self.handle() + self.cabinet_pose.outward * 0.08, self.handle_rot, "final_backoff"
        )
        self.step(self.PHYSICS_HZ)
        self.mark("close_drawer")

    def verify_task(self, obj):
        distractor_motion = [
            float(self.np.linalg.norm(self.array(body.get_world_pose()[0]) - initial))
            for (body, initial) in zip(self.distractor_bodies, self.fruit_initial_positions)
        ]
        self.report["distractor_displacement_m"] = distractor_motion
        checks = {
            "closed": abs(self.opening()) < 0.005,
            "object_inside": self.inside_drawer(obj),
            "object_still": bool(self.np.linalg.norm(self.array(obj.get_linear_velocity())) < 0.02),
            "grippers_open": bool(
                all(
                    (
                        self.np.min(self.array(ar.data.joint_pos[0])[self.gi]) > 0.035
                        for ar in self.arms.values()
                    )
                )
            ),
            "distractors_not_displaced": bool(
                all((distance < 0.02 for distance in distractor_motion))
            ),
        }
        self.report["final_checks"] = checks
        if not all(checks.values()):
            raise RuntimeError("final task check failed")
        self.report["independent_task_success"] = True
        self.mark("verify_task")

    def run_expert(self):
        self.TIE_TOL_M = float(self.ROB["arm_assignment"]["tie_tolerance_m"])
        self.TIE_RULE = self.ROB["arm_assignment"]["tie_rule"]
        self.drawer_arm = self.nearest(self.handle0)
        self.pick_arm = self.nearest(self.array(self.block.get_world_pose()[0]))
        self.report["arm_assignment"] = {
            "drawer_arm": self.drawer_arm,
            "pick_arm": self.pick_arm,
            "tie_tolerance_m": self.TIE_TOL_M,
            "tie_rule": self.TIE_RULE,
            "handle_dist_m": {
                n: float(self.np.linalg.norm(self.bases[n][:2] - self.handle0[:2]))
                for n in self.arms
            },
            "block_dist_m": {
                n: float(
                    self.np.linalg.norm(
                        self.bases[n][:2] - self.array(self.block.get_world_pose()[0])[:2]
                    )
                )
                for n in self.arms
            },
        }
        print("[ARM] assignment", self.report["arm_assignment"], flush=True)
        self.use_arm(self.drawer_arm)
        self.open_drawer()
        self.return_opening_arm = bool(self.SC.get("return_opening_arm_before_pick", False))
        self.report["opening_arm_return_policy"] = {
            "required": bool(
                not self.REAL_LAYOUT or self.drawer_arm == self.pick_arm or self.return_opening_arm
            ),
            "explicit_cross_arm_return": self.return_opening_arm,
        }
        if not self.REAL_LAYOUT or self.drawer_arm == self.pick_arm or self.return_opening_arm:
            if self.REAL_LAYOUT:
                self.prepare_dynamic_return()
            self.go_home(f"{self.drawer_arm}_home_after_open")
            if self.report["moves"][-1].get("home_error_rad", 0) > 0.03:
                raise RuntimeError("opening arm did not reach home before picking")
        self.use_arm(self.pick_arm)
        self.pick_object(self.block)
        self.place_in_drawer(self.block)
        self.go_home(f"{self.pick_arm}_home_after_place")
        self.use_arm(self.drawer_arm)
        self.close_drawer(self.block)
        self.go_home(f"{self.drawer_arm}_home_after_close")
