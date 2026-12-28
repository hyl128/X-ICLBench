"""Instance-owned cabinet simulation components, extracted from the retained X5 collector."""

from tasks.ICL053_put_object_cabinet.native.common.shared_collision import CabinetCollision


class HardCollision(CabinetCollision):

    def make_fruit(self, spec):
        angle = self.math.radians(float(spec["yaw_deg"])) / 2
        category = spec["category"]
        prim = f"/World/Rigid/{category}/{category}_0_0"
        return self.RigidObject(
            prim_path=prim,
            usd_path=spec["usd"],
            inst_config={
                "visual": {"color": spec.get("visual_color_rgb")},
                "physics": {
                    "type": "rigid",
                    "mass": float(spec["mass_kg"]),
                    "static_friction": 0.6,
                    "dynamic_friction": 0.5,
                    "restitution": 0.05,
                },
            },
            env_origin=[0.0, 0.0, 0.0],
            default_pos=(*spec["pos_xy_m"], float(spec["initial_z_m"])),
            default_ori=(self.math.cos(angle), 0.0, 0.0, self.math.sin(angle)),
            scale=tuple(spec["scale"]),
        )

    def fruit_speeds(self):
        return [
            float(self.np.linalg.norm(self.array(body.get_linear_velocity())))
            for body in self.settle_bodies
        ]

    def attach_collision(self, obj):
        import itertools

        bi = self.left.body_names.index("link6")
        lp = self.array(self.left.data.body_link_pos_w[0, bi])
        lr = self.t3d.quaternions.quat2mat(self.array(self.left.data.body_link_quat_w[0, bi]))
        (op, oq) = obj.get_world_pose()
        op = self.array(op)
        orr = self.t3d.quaternions.quat2mat(self.array(oq))
        self.carry_relative = lr.T @ (op - lp)
        self.carry_rotation = lr.T @ orr
        if self.REAL_LAYOUT:
            from tasks.ICL053_put_object_cabinet.native.common.fruit_geometry import (
                convex_slab_cover_spheres,
                convex_grid_cover_spheres,
            )

            if len(self.fruit_collision_meshes) != 1:
                raise RuntimeError(
                    "Prepared real-layout asset must have exactly one convex collision hull"
                )
            sphere_cover = (
                convex_grid_cover_spheres
                if self.COMPACT_CARRY_SPHERES
                else convex_slab_cover_spheres
            )
            spheres = sphere_cover(
                self.fruit_collision_meshes[0],
                self.carry_rotation,
                self.carry_relative,
                self.collision_margin_m,
            )
        else:
            spheres = self.mesh_cover_spheres(
                self.fruit_collision_meshes,
                self.carry_rotation,
                self.carry_relative,
                self.collision_margin_m,
            )
        manager = self.carry_manager
        q = self.array(self.left.data.joint_pos[0])[self.ai].tolist()
        manager.update(
            self.torch.as_tensor(spheres, device="cuda:0", dtype=self.torch.float32),
            self.planner._build_joint_state(q),
        )
        actual = manager.kinematics_params.get_link_spheres("attached_object")
        if actual.shape != (8, 4) or not bool(self.torch.all(actual[:, 3] > 0)):
            raise RuntimeError("attachment spheres not active")
        self.carried = True
        self.proxy.carried = True
        self.report["attachment"] = {
            "sphere_count": 8,
            "spheres_link6": spheres.tolist(),
            "geometry": (
                (
                    "convex_grid_sphere_cover_v1"
                    if self.COMPACT_CARRY_SPHERES
                    else "convex_slab_sphere_cover_v1"
                )
                if self.REAL_LAYOUT
                else "sphere_per_usd_collision_hull"
            ),
            "coverage_basis": (
                (
                    "each ball encloses a clipped convex grid cell including all edge-plane intersections"
                    if self.COMPACT_CARRY_SPHERES
                    else "each ball encloses a convex slab including edge-plane intersections"
                )
                if self.REAL_LAYOUT
                else "one ball per convex mesh"
            ),
            "collision_mesh_count": len(self.fruit_collision_meshes),
            "padding_m": self.collision_margin_m,
            "physical_constraint_created": False,
            "gripper_contact_self_exemption": ["link6"],
        }
        print("[CARRY] collision spheres active=8; no PhysX attachment", flush=True)

    def drawer_status(self, obj):
        (pos, quat) = obj.get_world_pose()
        pos = self.array(pos)
        quat = self.array(quat)
        status = self.drawer_points_check(
            pos,
            self.t3d.quaternions.quat2mat(quat),
            self.fruit_collision_points,
            self.cabinet_pose,
            self.opening(),
            self.DG,
            self.SC["fruit_containment"]["front_tolerance_m"],
            self.SC["fruit_containment"]["side_tolerance_m"],
            top_tolerance_m=0.04 if self.TARGET["name"] == "banana" else 0.0,
        )
        status["geometry"] = "usd_collision_mesh_vertices"
        status.update(
            position_world_m=pos.tolist(),
            quaternion_wxyz=quat.tolist(),
            speed_m_s=float(self.np.linalg.norm(self.array(obj.get_linear_velocity()))),
            drawer_opening_m=self.opening(),
        )
        return status

    def inside_drawer(self, obj):
        return self.drawer_status(obj)["inside"]
