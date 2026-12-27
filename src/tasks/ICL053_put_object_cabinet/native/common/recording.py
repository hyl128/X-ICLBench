"""Task state adapter for the repository's shared RGB and Parquet writers."""

import json
from pathlib import Path
import numpy as np

from core.common.multi_camera_capture import (
    CAMERA_FILES,
    THIRD_PERSON_CAMERA_FILES,
    validate_camera_videos,
)
from core.common.synchronized_parquet import SynchronizedParquet
from core.common.tiled_video_capture import RGBVideoRecorder
from .timing import (
    interval_steps,
    rounded_steps,
    trajectory_actions,
    timed_trajectory_actions,
    phase_motion_time_scale,
)


class CabinetModalities:
    """Supply measured task states to the shared recorder's frame callback."""

    def __init__(self, episode):
        self.episode = episode
        self.depths = {}

    def record_depth(self, name, depth):
        self.depths[name] = np.asarray(depth).copy()
        return {"source": "distance_to_image_plane"}

    def record_frame(self, frame, depth_metadata):
        e = self.episode
        robots, matrices = e.frame_state()
        dt = float(getattr(e, "PHYSICS_DT", .004))
        e.modalities.append(e.steps * dt, robots, self.depths, matrices)
        e.video_index.write(
            json.dumps(
                {
                    "frame_idx": frame,
                    "timestamp": e.steps * dt,
                    "frame": frame,
                    "step": e.steps,
                    "time_s": e.steps * dt,
                }
            )
            + "\n"
        )
        e.cap["frame"] = frame + 1
        e.last_rgb = e.recorder._previous_frame.copy()
        e.video_frames = {"cam_head": e.last_rgb}


class CabinetRecording:
    def start_recording(self):
        from pxr import Usd, UsdGeom
        import imageio.v2 as imageio
        import yaml

        self.yaml = yaml
        from .camera_stand import add_head_camera_stand

        self.imageio = imageio
        if self.a.split == "hard":
            self.report["head_camera_stand"] = add_head_camera_stand(
                self.stage, self.table_top_z(self.SC), self.SC.get("camera_stand")
            )
        self.RECORDING_FPS = int(self.CAM["fps"])
        self.interval_steps, self.rounded_steps, self.trajectory_actions = (
            interval_steps,
            rounded_steps,
            trajectory_actions,
        )
        self.timed_trajectory_actions = timed_trajectory_actions
        self.phase_motion_time_scale = phase_motion_time_scale
        self.ACTION_STEPS = interval_steps(self.RECORDING_FPS, float(getattr(self, "PHYSICS_DT", .004)))
        self.report["action_contract"] = "one_held_joint_target_per_observation_v1"
        self.modalities_adapter = CabinetModalities(self)
        self.recorder = RGBVideoRecorder(
            self.native_env,
            self.a.out / "video.mp4",
            camera_name="cam_head",
            fps=self.RECORDING_FPS,
            every_steps=1,
            all_cameras=True,
            include_third_person=True,
            episode_writer=self.modalities_adapter,
        )
        manager = self.native_env.camera_manager
        self.camera_mounts = {}
        self.cam_specs = []
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        for name in {**CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES}:
            if name in CAMERA_FILES:
                index = list(manager.camera_names[0]).index(name)
                path = manager.cameras[0][index].prim_path
            else:
                path = "/World/" + name
            sensor = UsdGeom.Camera(self.stage.GetPrimAtPath(path))
            resolution = tuple(
                self.CAM["wrist"]["resolution"] if name.endswith("_wrist") else (640, 480)
            )
            optics = {
                "resolution": resolution,
                "focal_length": sensor.GetFocalLengthAttr().Get(),
                "horizontal_aperture": sensor.GetHorizontalApertureAttr().Get(),
                "vertical_aperture": sensor.GetVerticalApertureAttr().Get(),
                "clipping_range": list(sensor.GetClippingRangeAttr().Get()),
            }
            self.cam_specs.append((name, path, optics))
            matrix = np.asarray(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(path))).T
            side = next((s for s in self.arms if name == f"cam_{s}_wrist"), None)
            if side:
                link = np.asarray(
                    cache.GetLocalToWorldTransform(
                        self.stage.GetPrimAtPath(self.robot_paths[side] + "/link6")
                    )
                ).T
                self.camera_mounts[name] = (side, np.linalg.inv(link) @ matrix)
            else:
                self.camera_mounts[name] = (None, matrix)
        self.report["camera_videos"] = self.recorder.camera_videos
        for name, path, optics in self.cam_specs:
            self.report["camera_videos"][name].update(
                prim_path=path,
                resolution=list(optics["resolution"]),
                focal_length_mm=optics["focal_length"],
                horizontal_aperture_mm=optics["horizontal_aperture"],
                vertical_aperture_mm=optics["vertical_aperture"],
                clipping_range_m=optics["clipping_range"],
            )
        self.modalities = SynchronizedParquet(
            self.a.out,
            {n: o["resolution"] for n, p, o in self.cam_specs},
            {n: [ar.joint_names[i] for i in self.ai + self.gi] for n, ar in self.arms.items()},
            fps=self.RECORDING_FPS,
            tcp_offset_m=self.TCP,
        )
        self.cap = {"frame": 0}
        self.video_index = (self.a.out / "video_frames.jsonl").open("w")
        self.records = (self.a.out / "state.jsonl").open("w")
        self.report.update(
            recording_format="project_shared_parquet_five_camera_v1",
            video_fps=self.RECORDING_FPS,
            physics_dt_s=float(getattr(self, "PHYSICS_DT", .004)),
            camera_frame_index="video_frames.jsonl",
            recording_backend="core.common.tiled_video_capture.RGBVideoRecorder",
            parquet_backend="core.common.synchronized_parquet.SynchronizedParquet",
        )
        # The SDK capture manager and public recorder own their render products.
        for _ in range(32):
            self.sim.render()
        self.capture_observation()
        self.step(int(getattr(self, "PHYSICS_HZ", 250)))
        imageio.imwrite(self.a.out / "start.png", self.last_rgb)
        if self.a.split == "hard":
            self.settle_hard_objects()
            self.distractor_initial = [
                self.array(b.get_world_pose()[0]).tolist() for b in self.distractor_bodies
            ]
            self.report["fruit_initial"] = {
                "target": self.array(self.block.get_world_pose()[0]).tolist(),
                "distractors": self.distractor_initial,
            }

    def close_native_writers(self):
        errors = []
        if hasattr(self, "recorder"):
            try:
                self.recorder.close()
            except Exception as exc:
                errors.append(str(exc))
        for name in ["records", "video_index"]:
            value = getattr(self, name, None)
            if value is not None:
                value.close()
        self.report["camera_file_writer_errors"] = errors
        if hasattr(self, "modalities"):
            try:
                self.report["data_validation"] = self.modalities.close(
                    self.cap["frame"], self.report["camera_videos"]
                )
            except Exception as exc:
                self.report["data_validation"] = {"passed": False, "error": str(exc)}
                self.rc = 1
        if hasattr(self, "recorder") and self.recorder.frame_count:
            try:
                decoded = validate_camera_videos(
                    self.a.out,
                    self.report,
                    self.recorder.frame_count,
                    fps=self.RECORDING_FPS,
                    include_third_person=True,
                )
                self.report["camera_validation"] = {"passed": True, "decoded_frames": decoded}
            except Exception as exc:
                self.report["camera_validation"] = {"passed": False, "error": str(exc)}
                self.rc = 1
        if errors:
            self.rc = 1

    def settle_hard_objects(self):
        self.settle_bodies = [self.block] + self.distractor_bodies
        self.report["fruit_speeds_after_first_second_m_s"] = self.fruit_speeds()
        self.stable_checks = 0
        self.settle_steps = 0
        self.initial_speeds = self.report["fruit_speeds_after_first_second_m_s"]
        while self.stable_checks < 2 and self.settle_steps < 2 * self.PHYSICS_HZ:
            self.stable_checks = (
                self.stable_checks + 1
                if all((speed <= 0.02 for speed in self.initial_speeds))
                else 0
            )
            if self.stable_checks >= 2:
                break
            self.settle_steps += self.step(round(0.2 / self.PHYSICS_DT))
            self.initial_speeds = self.fruit_speeds()
        self.report["fruit_initial_speeds_m_s"] = self.initial_speeds
        self.report["fruit_settle_additional_wait_s"] = self.settle_steps * self.PHYSICS_DT
        self.report["fruit_settle_checks_passed"] = self.stable_checks
        print(
            "[FRUIT SETTLE]",
            {
                "extra_s": self.settle_steps * self.PHYSICS_DT,
                "speeds_m_s": self.initial_speeds,
                "checks": self.stable_checks,
            },
            flush=True,
        )
        if self.stable_checks < 2:
            raise RuntimeError("fruit not settled before task")
        self.fruit_initial_positions = [
            self.array(body.get_world_pose()[0]).copy() for body in self.distractor_bodies
        ]
