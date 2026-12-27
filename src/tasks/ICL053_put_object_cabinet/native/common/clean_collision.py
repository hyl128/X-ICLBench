"""Instance-owned cabinet simulation components, extracted from the retained X5 collector."""

from tasks.ICL053_put_object_cabinet.native.common.shared_collision import CabinetCollision


class CleanCollision(CabinetCollision):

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
        sub = self.block_half / 2
        centers = (
            self.np.array(list(itertools.product([-sub, sub], repeat=3))) @ self.carry_rotation.T
            + self.carry_relative
        )
        spheres = self.np.column_stack([centers, self.np.full(8, self.np.sqrt(3) * sub)])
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
            "physical_constraint_created": False,
            "gripper_contact_self_exemption": ["link6"],
        }
        print("[CARRY] collision spheres active=8; no PhysX attachment", flush=True)

    def inside_drawer(self, obj):
        (pos, quat) = obj.get_world_pose()
        pos = self.array(pos)
        rot = self.t3d.quaternions.quat2mat(self.array(quat))
        import itertools

        corners = (
            self.np.array(list(itertools.product([-self.block_half, self.block_half], repeat=3)))
            @ rot.T
            + pos
        )
        raw = self.cabinet_pose.to_asset(corners, self.opening())
        return bool(
            self.np.all(raw[:, 0] > self.DG["cavity_x"][0])
            and self.np.all(raw[:, 0] < self.DG["cavity_x"][1])
            and self.np.all(raw[:, 1] > self.DG["cavity_y"][0])
            and self.np.all(raw[:, 1] < self.DG["cavity_y"][1])
            and (self.np.min(raw[:, 2]) > self.DG["floor_z"] - 0.01 / self.sz)
            and (self.np.max(raw[:, 2]) < self.DG["wall_top_z"])
        )
