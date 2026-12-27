"""按部件构建保守盒代理，基座坐标系输出；不修改 PhysX 碰撞。"""

import hashlib
import json
import numpy as np
import transforms3d as t3d
from tasks.ICL053_put_object_cabinet.native.common.pose import CabinetPose


class DrawerCollisionScene:

    def __init__(
        self,
        geometry,
        scale,
        z,
        stage,
        right_arm,
        drawer_positions,
        block,
        output,
        fixture_y=0.0,
        scale_z=None,
        handle_link="link_3",
        handle_visuals=(8, 9, 10),
        cabinet_pose=None,
    ):
        self.parts = [
            m for m in geometry["mesh_bounds"] if "/visuals/" in m["path"] and m["bounds"]
        ]
        (self.scale, self.z, self.stage, self.right) = (scale, z, stage, right_arm)
        (self.drawer_positions, self.block, self.output) = (drawer_positions, block, output)
        self.R = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        self.base = np.array([-0.3, -0.45, 0.765])
        self.fixture_y = float(fixture_y)
        (self.handle_link, self.handle_visuals) = (handle_link, tuple(handle_visuals))
        self.scale_vec = np.array(
            [scale, scale, scale if scale_z is None else scale_z], dtype=float
        )
        self.cabinet_pose = cabinet_pose or CabinetPose(
            [0.0, fixture_y], z, 90.0, scale, self.scale_vec[2]
        )
        self.inventory = []
        self.carried = False
        self.other = self._collect(
            right_arm, str(right_arm.cfg.prim_path).replace("env_.*", "env_0") + "/"
        )

    def _collect(self, other_arm, prefix):
        from pxr import UsdGeom, Usd

        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
        other = []
        for i, name in enumerate(other_arm.body_names):
            prim = self.stage.GetPrimAtPath(prefix + name)
            if not prim:
                continue
            bound = cache.ComputeLocalBound(prim).ComputeAlignedRange()
            if bound.IsEmpty():
                continue
            (lo, hi) = (np.array(bound.GetMin()), np.array(bound.GetMax()))
            other.append((i, name, (lo + hi) / 2, np.maximum(hi - lo, 0.001)))
        if len(other) < 6:
            raise RuntimeError("incomplete other-arm proxy inventory")
        return other

    def set_active(self, base, other_arm, other_prefix):
        """切换执行手臂：障碍坐标改为相对执行臂基座，另一只手臂作为障碍。"""
        self.base = np.asarray(base, dtype=float)
        self.right = other_arm
        self.other = self._collect(other_arm, other_prefix)

    @staticmethod
    def arr(x):
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

    def model(self, phase="initial"):
        cuboids = {
            "table": {"dims": [3.0, 3.0, 0.05], "pose": [0.0, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0]}
        }
        positions = self.drawer_positions()
        contact = phase in {
            "handle_grasp",
            "handle_backoff",
            "close_grasp",
            "final_backoff",
        } or phase.startswith(("pull_", "push_"))
        exempt = []
        for i, m in enumerate(self.parts):
            path = m["path"]
            part = path.split("/visuals/")[0].split("/")[-1]
            (lo, hi) = (np.array(m["bounds"]["min"]), np.array(m["bounds"]["max"]))
            opening = (
                positions[int(part[-1]) - 1] if part in ("link_1", "link_2", "link_3") else 0.0
            )
            center = self.cabinet_pose.to_world((lo + hi) / 2, opening)
            center = self.R.T @ (center - self.base)
            permitted = (
                contact
                and part == self.handle_link
                and any((f"/visual_{j}/" in path for j in self.handle_visuals))
            )
            if permitted:
                center = np.array([100.0, 100.0, 100.0])
                exempt.append(path)
            cuboids[f"fixture_{i}"] = {
                "dims": np.maximum((hi - lo) * self.scale_vec, 0.001).tolist(),
                "pose": center.tolist()
                + t3d.quaternions.mat2quat(self.R.T @ self.cabinet_pose.rotation).tolist(),
            }
        for i, name, local, dims in self.other:
            pos = self.arr(self.right.data.body_link_pos_w[0, i])
            rot = t3d.quaternions.quat2mat(self.arr(self.right.data.body_link_quat_w[0, i]))
            center = self.R.T @ (pos + rot @ local - self.base)
            cuboids["other_" + name] = {
                "dims": dims.tolist(),
                "pose": center.tolist() + t3d.quaternions.mat2quat(self.R.T @ rot).tolist(),
            }
        (pos, quat) = self.block.get_world_pose()
        pos = self.arr(pos)
        rot = t3d.quaternions.quat2mat(self.arr(quat))
        c = self.R.T @ (pos - self.base)
        if self.carried or phase == "pick_descend":
            c = np.array([100.0, 100.0, 100.0])
            exempt.append("target_block:grasp_or_carried")
        cuboids["target_block"] = {
            "dims": [float(getattr(self, "block_size", 0.05))] * 3,
            "pose": c.tolist() + t3d.quaternions.mat2quat(self.R.T @ rot).tolist(),
        }
        model = {"cuboid": cuboids}
        text = json.dumps(model, sort_keys=True)
        with (self.output / "collision_scenes.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "phase": phase,
                        "drawer_positions": positions,
                        "count": len(cuboids),
                        "contact_exemptions": exempt,
                        "sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "model": model,
                    }
                )
                + "\n"
            )
        return model
