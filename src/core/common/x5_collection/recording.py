import json

import numpy as np
from scipy.spatial.transform import Rotation


def save(path, value):
    path.write_text(json.dumps(jsonable(value), indent=2) + "\n")


def read(path):
    return json.loads(path.read_text())


def jsonable(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy().tolist()
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


class FrameWriter:
    """Preserve link6, six-axis EE deltas and frame-aligned object poses."""

    def __init__(self, episode):
        self.ep = episode
        self.output = episode.args.output_dir
        self.depths = {}
        self.writers = {}
        self.previous = {}
        self.frames = 0

        self.index = (self.output / "video_frames.jsonl").open("w")
        self.trace = (self.output / "trajectory.jsonl").open("w")

    def write(self, kind, rows):
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pylist(rows)
        if kind not in self.writers:
            self.writers[kind] = pq.ParquetWriter(
                self.output / (kind + ".parquet"), table.schema, compression="zstd"
            )
        self.writers[kind].write_table(table)

    def record_depth(self, name, depth):

        depth = np.asarray(depth, dtype=float).squeeze()
        if depth.shape != (480, 640):
            raise RuntimeError(f"{name}: invalid depth shape {depth.shape}")
        from core.common.lerobot_storage import encode_depth_uint16_mm

        encoded = encode_depth_uint16_mm(depth)
        if not encoded.any():
            raise RuntimeError(f"{name}: empty depth")
        self.depths[name] = {
            "frame_idx": self.frames,
            "cam_name": name,
            "width": 640,
            "height": 480,
            "depth_width": 640,
            "depth_height": 480,
            "depth_data": encoded.tobytes(),
            "depth_dtype": "uint16_le",
            "depth_scale_m": 0.001,
            "aligned_depth_to_color": True,
        }
        return {
            "frame": self.frames,
            "width": 640,
            "height": 480,
            "dtype": "uint16_le",
            "scale_m": 0.001,
        }

    def record_frame(self, index, depth_metadata=None):

        if index != self.frames or len(self.depths) != 5:
            raise RuntimeError("Unsynchronized RGB/depth")
        stamp = {"frame_idx": index, "timestamp": self.ep.step_count * self.ep.physics_dt}
        joint, pose, delta, action = (dict(stamp) for _ in range(4))
        robots = []
        for arm_name, arm in zip(("left", "right"), self.ep.arms):
            q = arm.robot.get_joint_positions()
            p, r = arm.pose()
            quat = Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]]
            ee = np.r_[p, quat]
            old = self.previous.get(arm_name)
            diff = (
                np.r_[p - old[0], Rotation.from_matrix(r @ old[1].T).as_rotvec()] if old else np.zeros(6)
            )
            for j, v in enumerate(q):
                joint[f"{arm_name}_joint_{j}"] = float(v)
            for j, v in enumerate(ee):
                pose[f"{arm_name}_ee_pose_{j}"] = float(v)
            for j, v in enumerate(diff):
                delta[f"{arm_name}_ee_delta_{j}"] = float(v)
            for j, v in enumerate(arm.commanded):
                action[f"{arm_name}_joint_target_{j}"] = float(v)
            self.previous[arm_name] = (p.copy(), r.copy())
            robots.append(
                {
                    "arm": arm_name,
                    "positions": q.tolist(),
                    "ee_pose_world_xyz_wxyz": ee.tolist(),
                    "phase": arm.phase,
                }
            )
        for kind, row in [("joint", joint), ("ee_pose", pose), ("ee_delta", delta), ("action", action)]:
            self.write(kind, [row])
        self.write("depth", list(self.depths.values()))
        from pxr import UsdGeom

        camera_rows = []
        cache = UsdGeom.XformCache()
        if not hasattr(self, "camera_prims"):
            self.camera_prims = [
                p
                for p in self.ep.stage.Traverse()
                if p.IsA(UsdGeom.Camera) and p.GetName() in self.camera_videos
            ]
        for prim in self.camera_prims:
            transform = cache.GetLocalToWorldTransform(prim)
            q = transform.ExtractRotationQuat()
            camera_rows.append(
                dict(
                    stamp,
                    cam_name=prim.GetName(),
                    position_world_m=list(transform.ExtractTranslation()),
                    quaternion_wxyz=[q.GetReal(), *list(q.GetImaginary())],
                )
            )
        if len(camera_rows) != 5:
            raise RuntimeError("Five measured camera poses required")
        self.write("camera_pose", camera_rows)
        self.depths.clear()
        record = dict(
            **stamp,
            step=self.ep.step_count,
            robots=robots,
            objects={n: self.ep.object_pose(n) for n in self.ep.native_objects},
        )
        self.trace.write(json.dumps(jsonable(record)) + "\n")
        self.index.write(json.dumps(dict(**stamp, step=self.ep.step_count, depth=depth_metadata)) + "\n")
        self.frames += 1

    def close(self):
        for w in self.writers.values():
            w.close()
        self.index.close()
        self.trace.close()
        (self.output / "writers_closed.json").write_text(
            json.dumps({"closed": True, "frames": self.frames})
        )


def verify_recording(output, result):
    import imageio.v2 as imageio
    import pyarrow.parquet as pq

    expected = int(result["frames"])
    if expected < 60:
        raise RuntimeError("Episode too short")
    cameras = result["camera_videos"]
    if len(cameras) != 5:
        raise RuntimeError("Five cameras required")
    for name, spec in cameras.items():
        with imageio.get_reader(output / spec["file"]) as reader:
            count = reader.count_frames()
            meta = reader.get_meta_data()
            shape = reader.get_data(0).shape
        if count != expected or shape[:2] != (480, 640) or abs(meta["fps"] - 30) > 0.01:
            raise RuntimeError(f"Invalid video {name}: {count} frames {shape}")
        spec["decoded_frames"] = count
    rows = [json.loads(line) for line in (output / "video_frames.jsonl").read_text().splitlines()]
    if len(rows) != expected or [r["frame_idx"] for r in rows] != list(range(expected)):
        raise RuntimeError("Invalid RGB frame index")
    time = np.array([r["timestamp"] for r in rows])
    if not np.all(np.diff(time) > 0) or not np.all(np.diff([r["step"] for r in rows]) > 0):
        raise RuntimeError("Nonincreasing timestamps")
    for kind in ("joint", "ee_pose", "ee_delta", "action"):
        table = pq.read_table(output / (kind + ".parquet"))
        if table.num_rows != expected or table["frame_idx"].to_pylist() != list(range(expected)):
            raise RuntimeError("Invalid " + kind + " frame index")
        if not np.allclose(table["timestamp"].to_numpy(), time, atol=1e-9):
            raise RuntimeError(kind + " time mismatch")
        for column in table.column_names:
            if not np.isfinite(table[column].to_numpy()).all():
                raise RuntimeError("Nonfinite " + kind)
    depth = pq.read_table(
        output / "depth.parquet",
        columns=["frame_idx", "cam_name", "width", "height", "depth_dtype", "depth_scale_m"],
    )
    if depth.num_rows != expected * 5:
        raise RuntimeError("Invalid depth row count")
    names = depth["cam_name"].to_pylist()
    indices = depth["frame_idx"].to_pylist()
    for name in cameras:
        if [i for i, n in zip(indices, names) if n == name] != list(range(expected)):
            raise RuntimeError(name + " depth misalignment")
    poses = pq.read_table(output / "camera_pose.parquet", columns=["frame_idx", "cam_name"])
    if poses.num_rows != expected * 5 or sorted(
        zip(poses["frame_idx"].to_pylist(), poses["cam_name"].to_pylist())
    ) != sorted(zip(indices, names)):
        raise RuntimeError("Camera pose index mismatch")
    # Inspect a raw encoded depth frame, not only metadata.
    first = pq.ParquetFile(output / "depth.parquet").read_row_group(0).to_pylist()
    if len(first) != 5 or any(len(r["depth_data"]) != 640 * 480 * 2 for r in first):
        raise RuntimeError("Invalid depth bytes")
    trace = [json.loads(line) for line in (output / "trajectory.jsonl").read_text().splitlines()]
    if [(r["step"], r["frame_idx"], r["timestamp"]) for r in trace] != [
        (r["step"], r["frame_idx"], r["timestamp"]) for r in rows
    ]:
        raise RuntimeError("Trajectory and RGB physics steps differ")
    return expected, depth.num_rows, trace
