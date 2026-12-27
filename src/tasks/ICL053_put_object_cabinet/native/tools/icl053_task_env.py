"""RoboDojo TaskEnv integration for the retained ICL053 cabinet scenes."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from core.common.official_environment import (
    CameraProfile,
    load_official_config,
    register_camera_type,
)
from core.common.render_sync import configure_render_sync, render_sync_diagnostics


def make_icl053_task_class(collector):
    """Import the SDK base after Kit startup, as in the other native X5 tasks."""
    from env.environment.task_env import TaskEnv

    class ICL053CabinetTask(TaskEnv):
        def __init__(self, config, app, **kwargs):
            super().__init__(config, app, **kwargs)
            self.collector = collector
            self.step_lim = 12000
            # RobotManager owns both articulations. Preserve the frozen source
            # mounts and joint defaults rather than spawning a second robot pair.
            for i, side in enumerate(("left", "right")):
                original = getattr(self._interactiveSceneCfg, f"robot{i}")
                joints = dict(original.init_state.joint_pos)
                if collector.ROB["init_joint_pos"] is not None:
                    joints.update(
                        {
                            f"joint{j+1}": float(v)
                            for j, v in enumerate(collector.ROB["init_joint_pos"])
                        }
                    )
                arm = collector.ROB["arms"][side]
                setattr(
                    self._interactiveSceneCfg,
                    f"robot{i}",
                    original.replace(
                        init_state=original.init_state.replace(
                            pos=tuple(arm["base_pos"]),
                            rot=tuple(arm["base_quat_wxyz"]),
                            joint_pos=joints,
                        )
                    ),
                )
            # CameraManager uses the source wrist mount and the shared camera
            # registration interface, including its original clipping range.
            wrist = collector.CAM["wrist"]
            q = Rotation.from_euler("xyz", wrist["rotate_xyz_deg"], degrees=True).as_quat()
            profile = CameraProfile(
                position=tuple(wrist["pos"]),
                quaternion_wxyz=tuple(np.roll(q, 1)),
                resolution=tuple(wrist["resolution"]),
                focal_length_mm=wrist["focal_length_mm"],
                horizontal_aperture_mm=wrist["horizontal_aperture_mm"],
                vertical_aperture_mm=wrist["vertical_aperture_mm"],
                clipping_range_m=tuple(wrist["clipping_range_m"]),
                camera_name="cam_wrist",
            )
            register_camera_type(profile)
            for i, side in enumerate(("left", "right")):
                camera = config.camera[f"cam_{side}_wrist"].camera
                camera.type = profile.camera_type
                camera.mount_link = f'robot{i}/{wrist["mount_link"]}'
                camera.pos = list(wrist["pos"])
                camera.ori = np.roll(q, 1).tolist()
            self.scene_manager.layout_manager.set_saved_layout(0, {})

        def _setup_scene(self, sim):
            super()._setup_scene(sim)
            self.collector.spawn_scene(sim)

        def _post_setup_scene(self, sim):
            # Keep native scene/camera/capture manager initialization. The task's
            # articulated cabinet geometry is built by the preceding scene hook.
            super()._post_setup_scene(sim)

        def gen_instruction(self, env_idx):
            return [self.collector.bundle.files["scene"]["instruction"]]

        def run_expert(self):
            return self.collector.run_expert()

        def evaluate(self):
            return self.collector.evaluate()

    return ICL053CabinetTask


def create_task(collector):
    """Use the common native configuration and actual SDK TaskEnv lifecycle."""
    from omegaconf import OmegaConf
    from core.common.asset_paths import asset_root

    head = collector.head_camera(collector.SC)
    profile = CameraProfile(
        position=tuple(head["pos"]),
        quaternion_wxyz=tuple(head["quat_wxyz"]),
        resolution=tuple(head["resolution"]),
        focal_length_mm=head["focal_length_mm"],
        horizontal_aperture_mm=head["horizontal_aperture_mm"],
        vertical_aperture_mm=head["vertical_aperture_mm"],
        clipping_range_m=tuple(head["clipping_range_m"]),
    )
    cfg = load_official_config(
        collector.runtime_root,
        "sort_nesting_dolls_by_size",
        0,
        collector.a.seed,
        camera_profile=profile,
        capture_depth=True,
    )
    OmegaConf.set_struct(cfg, False)
    # The source has an articulated drawer with per-link collision treatment,
    # not the generic task's sampled rigid objects, room, table or lighting.
    cfg.scene = OmegaConf.create({})
    cfg.task_env = OmegaConf.create({})
    cfg.sim.device = "cuda:0"
    cfg.sim.dt = float(getattr(collector, "PHYSICS_DT", 0.004))
    cfg.sim.decimation = 1
    cfg.sim.render_interval = 1
    configure_render_sync(cfg)
    for i, side in enumerate(("left", "right")):
        cfg.robot.robots[i].need_planner = False
        cfg.robot.robots[i].default_root_pos = list(collector.ROB["arms"][side]["base_pos"])
        cfg.robot.robots[i].default_root_rot = list(collector.ROB["arms"][side]["base_quat_wxyz"])
    register_camera_type(profile)
    from core.common.official_scene import create_official_scene, OfficialSceneProfile

    task, cfg, visuals = create_official_scene(
        collector.runtime_root,
        "sort_nesting_dolls_by_size",
        0,
        collector.a.seed,
        collector.app,
        {},
        native_config=cfg,
        task_factory=make_icl053_task_class(collector),
        profile=OfficialSceneProfile(camera=profile, table_color_mode="native"),
        capture_depth=True,
    )
    collector.native_env = task
    collector.report["scene_interface"] = visuals
    collector.sim = task.sim.sim
    collector.report["native_environment"] = {
        "class": type(task).__name__,
        "base": "env.environment.task_env.TaskEnv",
        "robot_manager": "env.robot_manager.robot_manager.RobotManager",
        "camera_manager": "env.camera_manager.camera_manager.CameraManager",
        "render_sync": render_sync_diagnostics(task),
    }
    return task
