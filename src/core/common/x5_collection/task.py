import argparse
import copy
import os
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from core.common.task_config import TaskConfig

from .recording import FrameWriter, save


class X5Task:
    """Manage a single native dual-arm X5 collection attempt."""

    root: Path

    def prepare_support(self):
        """Tasks may customize pad visuals after construction."""

    def after_capture(self):
        """Tasks may accumulate measured pose samples."""

    def arm_class(self):
        raise NotImplementedError

    def create_planner(self):
        raise NotImplementedError

    def after_physics(self):
        """Optional task-specific per-step checks, including unrecorded steps."""

    def create_scene(self, app):
        from core.common.official_scene import create_official_scene

        return create_official_scene(
            self.repo,
            self.scene["task"],
            0,
            self.args.seed,
            app,
            self.layout,
            capture_depth=True,
            enable_scene_query_support=True,
        )

    def __init__(self, args, result):
        self.args = args
        self.repo = args.robodojo_root
        self.result = result
        self.config = TaskConfig.load(self.root).files
        self.motion = self.config["motion"]
        self.limits = self.config["success"]
        self.scene = self.config["scene"]
        self.models = self.root / self.scene["models"] if "models" in self.scene else None
        self.variant = self.config["hard" if args.hard else "clean"]
        self.fps = self.config["collection"]["fps"]
        self.native_env = self.recorder = self.writer = None
        self.pending_controls = {}
        self.step_count = 0
        self.active = self.active_pad_name = None

    def create_environment(self, app):
        from omegaconf import OmegaConf

        from core.common.native_x5 import NativeJointView
        from core.common.tiled_video_capture import RGBVideoRecorder

        args = self.args
        result = self.result
        self.native_env, cfg, visuals = self.create_scene(app)
        self.physics_dt = float(cfg.sim.dt)
        result["visuals"] = visuals
        result["physics_dt"] = self.physics_dt
        self.manager = self.native_env.robot_manager
        self.manager.set_origin_endpose()
        self.manager.set_robot_init_state()
        self.native_env.reward_manager.init_state()
        self.stage = self.native_env.scene_manager.stage
        from isaacsim.core.api import SimulationContext

        SimulationContext.instance().get_physics_context().set_physx_update_transformations_settings(
            update_to_usd=True
        )
        self.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
        self.robots = [NativeJointView(key) for key in self.manager.robot_key]
        self.parking = [
            r.get_joint_positions()[[r.dof_names.index(f"joint{j}") for j in range(1, 7)]].copy()
            for r in self.robots
        ]
        self.native_objects = {
            str(o.instance_config["label"]): o
            for o in self.native_env.scene_manager.get_objects(env_ids=[0], object_type="rigid").values()
        }
        geometry = self.native_env.scene_manager.get_objects(env_ids=[0], object_type="geometry")
        self.geometry = {str(o.instance_config["label"]): o for o in geometry.values()}
        self.geometry_names = {str(o.instance_config["label"]): name for name, o in geometry.items()}
        self.prepare_support()
        arm_class = self.arm_class()
        self.arms = [arm_class(self, i) for i in range(2)]
        result["joint_names"] = {name: arm.names for name, arm in zip(("left", "right"), self.arms)}
        if args.hard:
            from .hard import HardScene

            self.hard = HardScene(self)
            self.hard.apply()
        self.curobo_backend = self.create_planner()
        self.writer = FrameWriter(self)
        self.recorder = RGBVideoRecorder(
            self.native_env,
            args.output_dir / "video.mp4",
            camera_name="cam_head",
            fps=self.fps,
            every_steps=1,
            all_cameras=True,
            include_third_person=True,
            episode_writer=self.writer,
        )
        self.writer.camera_videos = self.recorder.camera_videos
        result["camera_videos"] = self.recorder.camera_videos
        self.recorder.warmup(render_frames=10)
        if args.hard:
            self.hard.validate_render()
        self.next_capture = 1 / self.fps

    def pose(self, obj):
        p, q = obj.get_world_pose()
        return np.asarray(p).reshape(3), Rotation.from_quat(
            np.roll(np.asarray(q).reshape(4), -1)
        ).as_matrix()

    def object_pose(self, name):
        p, r = self.pose(self.native_objects.get(name, self.geometry.get(name)))
        return {
            "position": p.tolist(),
            "quaternion_wxyz": Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]].tolist(),
        }

    def step(self):
        from env.robot_manager.control_manager import MetaControl

        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        capture = (
            self.recorder is not None
            and (self.step_count + 1) * self.physics_dt
            + self.physics_dt * self.variant["capture_offset_steps"]
            + 1e-9
            >= self.next_capture
        )
        self.native_env.sim_step(render=capture)
        self.step_count += 1
        if self.args.hard:
            self.hard.guard_motion()
        self.after_physics()
        if capture:
            self.recorder.capture(force=True)
            self.next_capture += 1 / self.fps
            self.after_capture()

    def hold(self, seconds):
        for _ in range(round(seconds / self.physics_dt)):
            self.step()

    def close(self):
        try:
            if self.recorder:
                self.recorder.close()
        finally:
            try:
                if self.writer:
                    self.writer.close()
            finally:
                if self.native_env:
                    self.native_env.close()


def parse_args(argv=None, *, indexed=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-gpu", type=int, required=True)
    parser.add_argument("--robodojo-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--hard-episode-index", type=int, choices=range(75), default=0)
    parser.add_argument("--hard-batch-seed", type=int, default=42)
    parser.add_argument("--layout-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    if indexed:
        parser.add_argument("--layout-index", type=int, choices=range(75), default=0)
    return parser.parse_args(argv)


def run(task_type, args, configure_assets, verify):
    from core.common.gpu_identity import resolve_gpu_selection
    from core.common.official_launch import launch_official_app

    task_id, task_name = task_type.root.name.split("_", 1)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    result = {
        "task_id": task_id,
        "task_name": task_name,
        "group": "hard" if args.hard else "clean",
        "seed": args.seed,
        "success": False,
        "expert_data_eligible": False,
        "events": [],
        "failure_reasons": [],
        "no_teleport": True,
        "no_grasp_attachment": True,
        "state_schema": {
            "ee_pose": "link6 world xyz (m) and quaternion wxyz",
            "ee_delta": "world xyz (m) and rotation vector (rad), first sample zero",
            "depth": "uint16 little-endian millimetres, invalid zero",
        },
    }
    # IsaacLab otherwise shares a log directory across Linux users.
    import tempfile

    tmp = Path(os.environ["XICLBENCH_CACHE_ROOT"]) / task_type.root.name / "tmp" / result["group"]
    tmp.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = os.environ["TMPDIR"] = str(tmp.resolve())
    task = task_type(args, result)
    app = overlay = None
    try:
        task.configure_variant()
        overlay = configure_assets(task.repo, task.models, task.layout)
        gpu = resolve_gpu_selection(args.render_gpu, graphics_order="kit_pci")
        result["gpu_selection"] = gpu
        app = launch_official_app(
            task.repo,
            args.render_gpu,
            gpu_selection=gpu,
            isolate_cuda=True,
            isaaclab_root=os.environ["ROBODOJO_ISAACLAB_ROOT"],
        )
        try:
            task.collect(app)
        finally:
            task.close()
        result["dataset_validation"] = verify(out, result, task.limits)
        save(out / "dataset_validation.json", result["dataset_validation"])
        result.update(success=True, status="physical_success", expert_data_eligible=True)
    except Exception as error:
        result.update(status="failed", failure_reasons=[str(error)], traceback=traceback.format_exc())
        raise
    finally:
        save(out / "result.json", result)
        print(task_id + "_RESULT", result.get("status"), flush=True)
        if overlay:
            overlay.cleanup()
        if app is not None:
            app.close(wait_for_replicator=False)
    return 0
