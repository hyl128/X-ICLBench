"""Custom RoboDojo TaskEnv for ICL044_swap_blocks_memory (2 bare cubes, no mats/button)."""
from __future__ import annotations

import math
import numpy as np


def make_icl044_task_class(layout: dict):
    """Build a RoboDojo TaskEnv subclass wired with official RewardManager checks."""
    from env.environment.task_env import TaskEnv
    from env.reward_manager.reward_manager import RewardManager

    blocks_meta = {b["name"]: b for b in layout["blocks"]}

    class ICL044SwapBlocksTask(TaskEnv):
        def __init__(self, config, app, **kwargs):
            super().__init__(config, app, **kwargs)
            self.reward_manager = RewardManager(self.num_envs)
            self.step_lim = 1200
            self._icl044_targets = {
                name: list(b["target_xy"]) for name, b in blocks_meta.items()
            }

        def set_swap_targets(self, new_layout: dict):
            self._icl044_targets = {
                b["name"]: list(b["target_xy"]) for b in new_layout["blocks"]
            }

        def _post_setup_scene(self, sim):
            super()._post_setup_scene(sim)
            self.reward_manager.initialize(self)

        def reset(self, seed=None, options=None):
            super().reset(seed=seed, options=options)
            self.reward_manager.reset()

        def run_reward(self):
            # Official RewardManager check: robot back to origin + both cubes at swapped XY.
            self.reward_manager.check([self.reward_manager.all_robot_back_to_origin()])

        def check_official_swap_reward(self, live_objects: dict, origin_ok: bool) -> dict:
            from shared_runtime.native_x5 import numpy_value

            errs = {}
            all_ok = bool(origin_ok)
            for name, target_xy in self._icl044_targets.items():
                p = numpy_value(live_objects[name].get_world_pose()[0]).reshape(3)
                d = float(math.hypot(float(p[0]) - target_xy[0], float(p[1]) - target_xy[1]))
                errs[name] = round(d, 5)
                if d > 0.030:
                    all_ok = False
            return {"official_reward_ok": all_ok, "xy_errors_m": errs, "robot_back_to_origin": bool(origin_ok)}

        def gen_instruction(self, env_idx):
            return ["Observe both blocks, exchange their locations, and preserve their original orientations."]

    return ICL044SwapBlocksTask
