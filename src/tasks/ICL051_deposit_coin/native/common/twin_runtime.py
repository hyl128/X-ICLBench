"""Shared Isaac Sim / RoboDojo / cuRobo runtime for ICL044 / ICL051 / ICL055.

Features:
  - Uses read-only upstream shared_runtime (official_scene, hard_scene, gpu_identity,
    native_x5, native_curobo, synchronized_parquet, tiled_video_capture, render_sync)
  - Supports custom local USD asset injection via SceneManager.create_scene_object hook
  - Persistent 1-Kit-per-batch session with fast pose-only reset (Rigid + Geometry)
  - Synchronized 5-camera RGB (30 FPS, 640x480) + depth/joint/ee_pose/ee_delta/action/camera_pose parquet
  - Tuned fast non-contact motion & origin return speeds while preserving grasp/insertion precision
"""
from __future__ import annotations

import copy
import json
import math
import os
import site
import sys
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

os.environ.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION", "0.0.0")

TCP = np.array([0.151, 0.0, -0.000244], dtype=float)
OPEN_GRIP = 0.044
CLOSED_GRIP = -0.005
TABLETOP_Z = 0.765
SCHEMA_VERSION = "icl_twin_shared_synchronized_v1"
POSE_KEYS = ("default_pos", "default_ori", "xlim", "ylim", "zlim", "qpos")


def bootstrap_isaac_paths(robodojo_root: str | Path | None = None) -> Path:
    """Expose Isaac Sim 5.x core prim extensions and RoboDojo repo before TaskEnv imports."""
    import isaacsim

    for base in site.getsitepackages():
        for ext in Path(base).glob("isaacsim/exts/isaacsim.core.*"):
            pkg_root = ext / "isaacsim"
            if pkg_root.is_dir() and str(pkg_root) not in list(isaacsim.__path__):
                isaacsim.__path__.append(str(pkg_root))
    repo = Path(
        robodojo_root
        or os.environ.get("ROBODOJO_ROOT")
        or "${ROBODOJO_ROOT}"
    ).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo


@contextmanager
def local_asset_loading(asset_map: dict[str, str]):
    """Temporarily redirect SceneManager.create_scene_object for custom local USD assets."""
    if not asset_map:
        yield []
        return
    from env.scene_manager.scene_manager import SceneManager

    original = SceneManager.create_scene_object
    loaded: list[dict] = []

    def _create(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale):
        label = inst_cfg.get("label")
        if label in asset_map:
            asset_to_spawn = str(asset_map[label])
            inst_cfg["usd_path"] = asset_to_spawn
            loaded.append({"label": label, "path": asset_to_spawn, "prim_path": prim_path})
        return original(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale)

    SceneManager.create_scene_object = _create
    try:
        yield loaded
    finally:
        SceneManager.create_scene_object = original


def capture_due(step: int, frame_count: int, dt: float, fps: int = 30) -> bool:
    """Nearest physics tick to next 30 FPS capture deadline without duplicating t=0."""
    return step >= max(1, int(np.floor(frame_count / fps / dt + 0.5)))


def fatal_runtime_error(error: BaseException) -> bool:
    msg = str(error).lower()
    return any(
        tok in msg
        for tok in (
            "cuda error",
            "cuda out of memory",
            "illegal memory access",
            "device-side assert",
            "device lost",
            "failed to create any gpu",
            "gpu foundation",
            "fabric interface",
            "empty rgb",
            "empty frame",
            "no rgb",
            "tiled rgb",
        )
    )


class TwinModalities:
    """Synchronized 5-camera RGB + depth + joint/ee_pose/ee_delta/action/camera_pose recorder."""

    def __init__(self, episode):
        from shared_runtime.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES

        self.cameras = {**CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES}
        self.episode = episode
        self.depths: dict[str, np.ndarray] = {}
        self.writer = None
        self.paths: dict[str, str] = {}
        self.mounts: dict[str, tuple[int, np.ndarray]] = {}
        self.camera_videos: dict[str, dict] = {}
        self.closed = False

    def configure(self):
        from pxr import Usd, UsdGeom
        from shared_runtime.camera_profile import OFFICIAL_RESOLUTION, RECORDING_FPS
        from shared_runtime.multi_camera_capture import CAMERA_FILES
        from shared_runtime.synchronized_parquet import SynchronizedParquet

        ep = self.episode
        manager = ep.native_env.camera_manager
        for name in self.cameras:
            if name in CAMERA_FILES:
                idx = list(manager.camera_names[0]).index(name)
                cam = manager.cameras[0][idx]
                path = cam.prim_path
                resolution = tuple(map(int, cam.get_resolution()))
            else:
                path = "/World/" + name
                resolution = OFFICIAL_RESOLUTION
            sensor = UsdGeom.Camera(ep.stage.GetPrimAtPath(path))
            if not sensor or resolution != OFFICIAL_RESOLUTION:
                raise RuntimeError(f"Invalid shared camera: {name} ({path}, {resolution})")
            self.paths[name] = path
            if name in self.camera_videos:
                self.camera_videos[name].update(prim_path=path, resolution=list(resolution))
            for idx, arm in enumerate(ep.arms):
                root = getattr(arm, "root_path", None)
                if root and path.startswith(root + "/"):
                    anchor = ep.stage.GetPrimAtPath(root + "/link6")
                    anchor_world = np.array(
                        UsdGeom.Xformable(anchor).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                    ).T
                    cam_world = np.array(
                        UsdGeom.Xformable(sensor).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                    ).T
                    rel = np.linalg.inv(anchor_world) @ cam_world
                    self.mounts[name] = (idx, rel)
                    if name in self.camera_videos:
                        self.camera_videos[name]["link6_to_camera"] = rel.tolist()

        self.writer = SynchronizedParquet(
            ep.output_dir,
            {name: OFFICIAL_RESOLUTION for name in self.cameras},
            {
                side: [arm.names[i] for i in arm.arm + arm.grip]
                for side, arm in zip(("left", "right"), ep.arms)
            },
            fps=RECORDING_FPS,
            tcp_offset_m=TCP.tolist(),
            chunk_frames=4,
        )
        self.writer.metadata["ee_point"] = "native link6 world pose + rotation @ exact TCP XYZ"
        self.writer.metadata["camera_pose"] = (
            "measured native link6 pose @ fixed USD camera mount for wrists; USD world pose for fixed cameras"
        )

    def record_depth(self, name: str, depth):
        from shared_runtime.camera_profile import OFFICIAL_RESOLUTION

        if name not in self.cameras or name in self.depths:
            raise RuntimeError(f"Unexpected or duplicate camera depth: {name}")
        self.depths[name] = np.asarray(depth).copy()
        w, h = OFFICIAL_RESOLUTION
        return {
            "file": "depth.parquet",
            "frame": self.writer.frames,
            "width": w,
            "height": h,
            "dtype": "uint16_le",
            "scale_m": 0.001,
            "meaning": "distance_to_image_plane",
        }

    def record_frame(self, index: int, depth_metadata):
        from pxr import Usd, UsdGeom

        ep = self.episode
        if index != self.writer.frames:
            raise RuntimeError(f"Video/Parquet frame mismatch: {index} vs {self.writer.frames}")
        robots = {}
        wrist_poses = {}
        for side, arm in zip(("left", "right"), ep.arms):
            q = arm.robot.get_joint_positions()
            p, r = arm.pose()
            wrist = np.eye(4)
            wrist[:3, :3] = r
            wrist[:3, 3] = p
            wrist_poses[len(wrist_poses)] = wrist
            robots[side] = {
                "joint": q[arm.arm],
                "fingers": q[arm.grip],
                "ee_pose": np.r_[p + r @ TCP, np.roll(Rotation.from_matrix(r).as_quat(), 1)],
                "target": arm.commanded[arm.arm + arm.grip],
            }
        matrices = {
            name: np.array(
                UsdGeom.Xformable(ep.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            ).T
            for name, path in self.paths.items()
        }
        for name, (arm_idx, rel) in self.mounts.items():
            matrices[name] = wrist_poses[arm_idx] @ rel
        timestamp = ep.step_count * ep.physics_dt
        self.writer.append(timestamp, robots, self.depths, matrices)
        self.depths.clear()
        row = {
            "frame_idx": index,
            "frame": index,
            "step": ep.step_count,
            "timestamp": timestamp,
            "time_s": timestamp,
            "depth": depth_metadata,
        }
        ep.video_index.write(json.dumps(row) + "\n")
        frame = ep.snapshot()
        frame.update(timestamp=timestamp, frame_idx=index, step=ep.step_count)
        ep.stability_samples.append(frame)
        ep.trajectory.write(json.dumps(frame) + "\n")
        ep.frame_count = self.writer.frames

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.depths.clear()
        if self.writer is not None:
            self.episode.result["parquet_validation"] = self.writer.close(
                self.writer.frames, self.camera_videos
            )
            self.episode.result["dataset_schema_version"] = SCHEMA_VERSION


def _collect_typed_objects(layout: dict, key: str) -> dict[str, tuple[str, dict]]:
    out = {}
    for cat, items in layout.get(key, {}).items():
        for item in items:
            lbl = item.get("label")
            if lbl:
                out[lbl] = (cat, item)
    return out


def reset_scene_poses(env, previous_layout: dict, incoming_layout: dict, live_objects: dict, seed: int) -> dict:
    """Fast in-place physics reset for both Rigid and Geometry objects (no stage rebuild)."""
    t0 = time.monotonic()
    manager = env.scene_manager
    env.update_seed([seed])
    env.robot_manager.reset()
    seen = set()
    for robot in env.robot_manager.robot_key:
        if id(robot) in seen:
            continue
        seen.add(id(robot))
        pos = robot.data.default_joint_pos.clone()
        vel = robot.data.default_joint_vel.clone()
        vel.zero_()
        robot.write_joint_state_to_sim(pos, vel)
        robot.set_joint_position_target(pos)
        robot.set_joint_velocity_target(vel)
        robot.reset()

    updated_labels = []
    for key in ("Rigid", "Geometry"):
        targets = _collect_typed_objects(incoming_layout, key)
        if not targets:
            continue
        current = _collect_typed_objects(manager.config["env0"], key)
        records = {x.get("label"): x for x in manager.layout_manager.get_layout_records(0, key)}
        for label, (_, source) in targets.items():
            if label == "camera_stand" or label not in live_objects:
                continue
            obj = live_objects[label]
            for target_dict in (current.get(label, (None, None))[1], records.get(label), getattr(obj, "instance_config", None)):
                if target_dict is not None and hasattr(target_dict, "__setitem__"):
                    for pk in POSE_KEYS:
                        if pk in source:
                            target_dict[pk] = copy.deepcopy(source[pk])
            obj.default_pos = list(source["default_pos"])
            obj.default_ori = list(source["default_ori"])
            obj.set_local_pose(translation=obj.default_pos, orientation=obj.default_ori)
            if hasattr(obj, "_apply_default_velocities"):
                obj._apply_default_velocities()
            updated_labels.append(label)

    saved = copy.deepcopy(manager.config["env0"])
    for key in ("Rigid", "Geometry"):
        if key in incoming_layout:
            saved[key] = copy.deepcopy(incoming_layout[key])
    manager.layout_manager.set_saved_layout(0, saved)
    if hasattr(env, "reward_manager") and env.reward_manager is not None:
        env.reward_manager.reset()
    env.success = [True] * env.num_envs
    env.end_flag = [False] * env.num_envs
    for buf_name in ("episode_length_buf", "reset_buf", "reset_terminated", "reset_time_outs"):
        buf = getattr(env.sim, buf_name, None)
        if hasattr(buf, "zero_"):
            buf.zero_()
    return {
        "mode": "pose_only",
        "scene_rebuilt": False,
        "cameras_rebuilt": False,
        "objects": sorted(updated_labels),
        "seconds": round(time.monotonic() - t0, 4),
    }


class TwinSession:
    """One persistent Isaac Sim app + official env + cuRobo planner for an entire batch."""

    def __init__(self):
        self.app = None
        self.env = None
        self.cfg = None
        self.visuals = None
        self.episode = None
        self.layout = None
        self.broken = False

    def close(self):
        if self.env is not None:
            try:
                close_persistent_cameras(self.env)
                self.env.close()
            except Exception:
                pass
            self.env = None
        if self.app is not None:
            try:
                self.app.close(wait_for_replicator=False)
            except Exception:
                pass
            self.app = None


def launch_kit_app(repo: Path, render_gpu: int, gpu_selection: dict | None = None):
    from shared_runtime.official_launch import launch_official_app

    sdk = Path(
        os.environ.get("ROBODOJO_ISAACLAB_ROOT", "${ROBODOJO_ISAACLAB_ROOT}")
    )
    sdk_opts = {"isaaclab_root": sdk} if (sdk / "apps/isaaclab.python.headless.rendering.kit").is_file() else {}
    phys_gpu = gpu_selection["physical_gpu"] if gpu_selection else render_gpu
    app = launch_official_app(
        repo,
        phys_gpu,
        isolate_cuda=bool(gpu_selection),
        gpu_selection=gpu_selection,
        **sdk_opts,
    )
    for _ in range(8):
        app.update()
    try:
        from ibench._compat import ensure_robodojo_utils
        repo = Path(os.environ.get("ROBODOJO_ROOT", "${ROBODOJO_ROOT}"))
        ensure_robodojo_utils(repo)
    except Exception:
        pass
    return app


def step_sim(ep, recorder):
    from env.robot_manager.control_manager import MetaControl

    ep.native_env.step([MetaControl(copy.deepcopy(ep.pending_controls))])
    ep.native_env.sim_step(render=False)
    ep.step_count += 1
    if recorder is not None and capture_due(ep.step_count, recorder.frame_count, ep.physics_dt):
        recorder.capture(force=True)


def execute_joint_path(ep, recorder, arm, path, seconds: float, grip: float, settle_steps: int = 16):
    from shared_runtime.curobo_planning import resample_path

    dt = float(ep.physics_dt)
    dense = resample_path(path, max(2, int(math.ceil(seconds / dt))))
    for q in dense:
        arm.command(q, grip)
        step_sim(ep, recorder)
    for _ in range(max(1, int(math.ceil(settle_steps / (240.0 * dt))))):
        arm.command(dense[-1], grip)
        step_sim(ep, recorder)


def move_arm_pose(
    ep,
    recorder,
    arm,
    tcp_pos: np.ndarray,
    rot_mat: np.ndarray,
    phase: str,
    seconds: float,
    grip: float,
    *,
    carried: str | None = None,
    settle_steps: int = 14,
    pos_tol_m: float = 0.015,
    ang_tol_deg: float = 10.0,
):
    """Plan via NativeCuroboBackend and execute TCP pose smoothly."""
    link6_pos = np.asarray(tcp_pos, dtype=float) - np.asarray(rot_mat, dtype=float) @ TCP
    current = arm.robot.get_joint_positions()[arm.arm].copy()
    path = ep.curobo_backend.plan_pose(arm.index, current, link6_pos, rot_mat, phase, carried)
    execute_joint_path(ep, recorder, arm, path, seconds, grip, settle_steps=settle_steps)
    actual_p, actual_r = arm.pose()
    err_m = float(np.linalg.norm(actual_p - link6_pos))
    err_deg = float(np.degrees(Rotation.from_matrix(rot_mat @ actual_r.T).magnitude()))
    if err_m > pos_tol_m or err_deg > ang_tol_deg:
        raise RuntimeError(
            f"arm {arm.index} phase={phase}: tracking error {err_m:.4f}m / {err_deg:.2f}deg"
        )
    return path


def move_arm_joints(
    ep,
    recorder,
    arm,
    goal_q: np.ndarray,
    phase: str = "return_origin",
    seconds: float = 0.9,
    grip: float = OPEN_GRIP,
    settle_steps: int = 20,
    tol_rad: float = 0.06,
):
    """Fast joint-space return to origin (or joint waypoint) via cuRobo."""
    current = arm.robot.get_joint_positions()[arm.arm].copy()
    goal_q = np.asarray(goal_q, dtype=float)
    path = ep.curobo_backend.plan_joints(arm.index, current, goal_q, phase)
    execute_joint_path(ep, recorder, arm, path, seconds, grip, settle_steps=settle_steps)
    err = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - goal_q)))
    if err > tol_rad:
        raise RuntimeError(f"arm {arm.index} phase={phase}: joint error {err:.4f} rad > {tol_rad}")
    return path


def hold_arm(ep, recorder, arm, grip: float, seconds: float = 0.30):
    q = arm.commanded[arm.arm].copy()
    steps = max(1, int(round(seconds / ep.physics_dt)))
    for _ in range(steps):
        arm.command(q, grip)
        step_sim(ep, recorder)


def check_arms_at_origin(ep, origin_joints: list[np.ndarray], tol_rad: float = 0.08) -> bool:
    for arm, q0 in zip(ep.arms, origin_joints):
        q = arm.robot.get_joint_positions()[arm.arm]
        if float(np.max(np.abs(q - q0))) > tol_rad:
            return False
    return True


def validate_episode_modalities(directory: Path, report: dict) -> dict:
    """Validate 5-camera MP4s, modalities.json, video_frames.jsonl, and all 6 Parquet tables."""
    import subprocess
    import pyarrow.parquet as pq
    from shared_runtime.camera_profile import RECORDING_FPS
    from shared_runtime.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES

    directory = Path(directory)
    cameras = {**CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES}
    frames = int(report["video_frames"])
    if frames <= 0:
        raise ValueError("video_frames must be positive")
    timeline = [json.loads(line) for line in (directory / "video_frames.jsonl").open()]
    if len(timeline) != frames or [r.get("frame_idx") for r in timeline] != list(range(frames)):
        raise ValueError("video_frames.jsonl frame_idx mismatch")
    times = np.asarray([row["timestamp"] for row in timeline], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Non-increasing timestamps in video_frames.jsonl")

    for cam_name, fname in cameras.items():
        mp4 = directory / fname
        if not mp4.is_file() or mp4.stat().st_size == 0:
            raise ValueError(f"Missing or empty video: {mp4}")
        nb = subprocess.check_output(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames", "-of", "default=nokey=1:noprint_wrappers=1", str(mp4)],
            text=True,
        ).strip()
        if int(nb) != frames:
            raise ValueError(f"{fname}: mp4 frames {nb} != {frames}")

    meta = json.loads((directory / "modalities.json").read_text())
    if int(meta.get("frames", -1)) != frames or int(meta.get("fps", -1)) != RECORDING_FPS:
        raise ValueError("modalities.json frame/fps mismatch")
    if set(meta.get("cameras", {})) != set(cameras):
        raise ValueError("modalities.json camera set incomplete")

    for name in ("joint", "ee_pose", "ee_delta", "action"):
        tbl = pq.read_table(directory / f"{name}.parquet")
        if tbl.num_rows != frames or tbl["frame_idx"].to_pylist() != list(range(frames)):
            raise ValueError(f"{name}.parquet row/frame_idx mismatch")
        if not np.allclose(tbl["timestamp"].to_numpy(), times, atol=1e-9):
            raise ValueError(f"{name}.parquet timestamp mismatch")
        for col in tbl.columns:
            if col.null_count or not np.isfinite(col.to_numpy()).all():
                raise ValueError(f"{name}.parquet contains null or non-finite values")

    for name in ("camera_pose", "depth"):
        tbl = pq.read_table(directory / f"{name}.parquet", columns=["frame_idx", "cam_name"])
        if tbl.num_rows != frames * len(cameras):
            raise ValueError(f"{name}.parquet row count {tbl.num_rows} != {frames * len(cameras)}")

    return {"ok": True, "frames": frames, "cameras": sorted(cameras)}

def close_persistent_cameras(env):
    owner = getattr(env, "_twin_third_person_owner", None)
    if owner is not None:
        from shared_runtime.tiled_video_capture import RGBVideoRecorder
        RGBVideoRecorder._cleanup_third_person(owner)
        env._twin_third_person_owner = None


def persistent_recorder_type():
    from types import SimpleNamespace
    from shared_runtime.tiled_video_capture import RGBVideoRecorder

    class PersistentTwinRecorder(RGBVideoRecorder):
        def _setup_third_person_cameras(self):
            cached = getattr(self._task_env, "_twin_third_person_owner", None)
            if cached is not None:
                self._third_person = cached._third_person
            else:
                super()._setup_third_person_cameras()
                self._task_env._twin_third_person_owner = SimpleNamespace(_third_person=self._third_person)
            self._keep_camera_products = True

        def _cleanup_third_person(self):
            if not getattr(self, "_keep_camera_products", False):
                super()._cleanup_third_person()

    return PersistentTwinRecorder


def collect_scene_objects(env) -> tuple[dict, dict, dict]:
    """Return (rigid_objs, geom_objs, all_objs) indexed cleanly by layout label (no duplicates)."""
    sm = env.scene_manager
    lm = sm.layout_manager
    prim_to_label = {}
    for ltype in ("Rigid", "Geometry", "Dynamic", "Articulation"):
        try:
            for rec in lm.get_layout_records(0, ltype) or []:
                pp = rec.get("prim_path")
                lbl = rec.get("label")
                if pp and lbl:
                    prim_to_label[str(pp)] = str(lbl)
        except Exception:
            pass

    rigid_objs, geom_objs, all_objs = {}, {}, {}
    for otype, bucket in (("rigid", rigid_objs), ("geometry", geom_objs)):
        for key, obj in sm.get_objects(env_ids=[0], object_type=otype).items():
            pp = str(getattr(obj, "prim_path", None) or getattr(obj, "_prim_path", None) or getattr(obj, "usd_prim_path", "") or "")
            ic = getattr(obj, "instance_config", None)
            ic_lbl = ic.get("label") if hasattr(ic, "get") else None
            lbl = prim_to_label.get(pp) or getattr(obj, "label", None) or ic_lbl or key
            bucket[str(lbl)] = obj
            all_objs[str(lbl)] = obj
    return rigid_objs, geom_objs, all_objs
