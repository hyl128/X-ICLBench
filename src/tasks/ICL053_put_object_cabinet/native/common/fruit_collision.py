"""Add measured fruit and clutter proxies to the T04 cuRobo scene."""

import json
import numpy as np
import transforms3d as t3d
from tasks.ICL053_put_object_cabinet.native.common.collision import DrawerCollisionScene


class FruitCollisionScene(DrawerCollisionScene):

    def set_fruit_geometry(self, target_extents, distractors):
        self.target_extents = np.asarray(target_extents, dtype=float)
        self.distractors = distractors

    def model(self, phase="initial"):
        model = super().model(phase)
        if not hasattr(self, "target_extents"):
            raise RuntimeError("Fruit collision geometry was not configured")
        model["cuboid"]["target_block"]["dims"] = self.target_extents.tolist()
        if phase.startswith("place_retreat"):
            model["cuboid"]["target_block"]["pose"][:3] = [100.0, 100.0, 100.0]
        for index, (body, extent) in enumerate(self.distractors):
            (position, quaternion) = body.get_world_pose()
            (position, quaternion) = (self.arr(position), self.arr(quaternion))
            rotation = t3d.quaternions.quat2mat(quaternion)
            model["cuboid"][f"fruit_distractor_{index}"] = {
                "dims": np.asarray(extent, dtype=float).tolist(),
                "pose": (self.R.T @ (position - self.base)).tolist()
                + t3d.quaternions.mat2quat(self.R.T @ rotation).tolist(),
            }
        with (self.output / "fruit_collision_scenes.jsonl").open("a") as stream:
            stream.write(json.dumps({"phase": phase, "model": model}) + "\n")
        return model
