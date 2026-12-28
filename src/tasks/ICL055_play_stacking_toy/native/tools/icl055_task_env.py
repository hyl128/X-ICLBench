"""Custom RoboDojo TaskEnv for ICL055_play_stacking_toy (5-column Montessori sorter)."""
from __future__ import annotations


def make_icl055_task_class(layout: dict):
    from env.environment.task_env import TaskEnv
    from env.reward_manager.reward_manager import RewardManager

    class ICL055StackingToyTask(TaskEnv):
        def __init__(self, config, app, **kwargs):
            super().__init__(config, app, **kwargs)
            self.reward_manager = RewardManager(self.num_envs)
            self.step_lim = 1800
            self._icl055_layout = layout

        def set_layout(self, new_layout: dict):
            self._icl055_layout = new_layout

        def _post_setup_scene(self, sim):
            super()._post_setup_scene(sim)
            self.reward_manager.initialize(self)

        def reset(self, seed=None, options=None):
            super().reset(seed=seed, options=options)
            self.reward_manager.reset()

        def run_reward(self):
            self.reward_manager.check([self.reward_manager.all_robot_back_to_origin()])

        def gen_instruction(self, env_idx):
            return ["Place each stacking toy piece onto the matching pillar in the correct order until the toy stack is complete."]

    return ICL055StackingToyTask
