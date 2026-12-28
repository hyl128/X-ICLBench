"""Native dual X5 expert for ICL050. Both variants use the same physical actions."""

import copy
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np

from core.common.glyphs.task import GlyphTask
from core.common.x5_collection.recording import read, save, verify_recording
from core.common.x5_collection.task import parse_args, run

ROOT = Path(__file__).resolve().parents[1]


def configure_assets(repo, models, layout):
    """Use the existing portable task USDs without changing the RoboDojo checkout."""
    from tempfile import TemporaryDirectory

    root = Path(os.environ.get("ROBODOJO_ASSET_ROOT", repo / "Assets")).resolve()
    for path in models.rglob("*"):
        if not path.is_file() or path.suffix not in {".usd", ".usdz", ".jpg", ".png"}:
            continue
        with path.open("rb") as stream:
            if stream.read(48).startswith(b"version https://git-lfs.github.com"):
                raise ValueError(f"Run git lfs pull for {path.name} and its textures")
    # The worker lives for one attempt. Keep only the object tree private.
    cache = Path(os.environ["XICLBENCH_CACHE_ROOT"])
    cache.mkdir(parents=True, exist_ok=True)
    overlay = TemporaryDirectory(dir=cache, prefix="icl050_")
    target = Path(overlay.name)
    for folder in ("Room", "Robots", "Background", "Material", "Sensor", "Eval_Layout"):
        (target / folder).symlink_to(root / folder, target_is_directory=True)
    objects = target / "Object/RoboDojo"
    geometry = objects / "Geometry"
    geometry.mkdir(parents=True)
    for part in ("Rigid", "shaders", "Geometry/cube_cushion"):
        (objects / part).symlink_to(models / part, target_is_directory=True)
    stand = root / "Object/RoboDojo/Geometry/camera_stand"
    (geometry / "camera_stand").symlink_to(stand, target_is_directory=True)
    for kind in ("Rigid", "Geometry"):
        for category, instances in layout[kind].items():
            for instance in instances:
                item = objects / kind / category / f"{instance['category_idx']:05d}"
                for filename in ("metadata.json", "object.usd"):
                    if not (item / filename).is_file():
                        raise FileNotFoundError(item / filename)
    os.environ.update(ROBODOJO_ASSET_ROOT=str(target), ASSETS_PATH=str(target))
    return overlay


def sample_layout(base, seed, config):
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = random.Random(seed)
    for attempt in range(config["max_attempts"]):
        layout = copy.deepcopy(base)
        points = []
        angles = []
        records = []
        for obj in layout["Rigid"]["number"]:
            digit = int(obj["category_idx"]) % 10
            x_range = config["left_x_m"] if digit in config["left_digits"] else config["right_x_m"]
            x = rng.uniform(*x_range)
            y = rng.uniform(*config["y_m"])
            angle = rng.uniform(*config["yaw_deg"])
            if any(math.hypot(x - p[0], y - p[1]) < config["min_separation_m"] for p in points):
                break
            points.append((x, y))
            angles.append(angle)
            obj["default_pos"][:2] = [x, y]
            half = math.radians(angle) / 2
            obj["default_ori"] = [math.cos(half), 0.0, 0.0, math.sin(half)]
            records.append(
                {
                    "label": obj["label"],
                    "digit": digit,
                    "position": obj["default_pos"][:],
                    "yaw_deg": angle,
                }
            )
        else:
            if max(p[1] for p in points) - min(p[1] for p in points) < config["min_y_span_m"]:
                continue
            if max(abs(a) for a in angles) < config["min_peak_yaw_deg"]:
                continue
            metadata = {
                "profile": "icl050_clean_random_xy_yaw_v1",
                "seed": seed,
                "sampling_attempts": attempt + 1,
                "digits": records,
                "randomization": ["initial_digit_xy", "initial_digit_yaw"],
                "constraints": {
                    "left_x_m": config["left_x_m"],
                    "right_x_m": config["right_x_m"],
                    "y_m": config["y_m"],
                    "yaw_deg": config["yaw_deg"],
                    "min_center_separation_m": config["min_separation_m"],
                    "min_y_span_m": config["min_y_span_m"],
                },
                "reachability": "conservative per-arm envelope; cuRobo route preflight and PhysX execution required",
                "assets_materials_cameras_unchanged": True,
            }
            return layout, metadata
    raise RuntimeError("Could not sample a collision-separated layout")


def placements_pass(rows, limits):
    low, high = limits["height_m"]
    return len(rows) == 4 and all(
        v["xy_error_m"] < limits["max_xy_error_m"]
        and min(v["axis_x_cos"], v["axis_y_cos"]) > limits["min_axis_cos"]
        and low < v["height_m"] < high
        and v["speed"] < limits["max_speed_m_s"]
        for v in rows
    )


def verify(output, result, limits):
    expected, depth_rows, trace = verify_recording(output, result)
    trials = result.get("grasp_trials", [])
    if (
        {t["object"] for t in trials} != set(result["initial_objects"])
        or len(trials) != 4
        or any(not t["lift"] >= limits["min_lift_m"] for t in trials)
    ):
        raise RuntimeError("Four physical grasp lifts required")
    layout = json.loads((output / "layout.json").read_text())
    digits = sorted(layout["Rigid"]["number"], key=lambda o: o["category_idx"] % 10, reverse=True)
    final_errors = []
    for digit, pad in zip(digits, layout["Geometry"]["cube_cushion"]):
        p = np.asarray(trace[-1]["objects"][digit["label"]]["position"])
        error = float(np.linalg.norm(p[:2] - np.asarray(pad["default_pos"])[:2]))
        if error >= limits["max_xy_error_m"]:
            raise RuntimeError("Recorded final object missed pad " + digit["label"])
        final_errors.append(error)
    initial = list(result["initial_objects"].values())
    initial_xy = np.asarray([v["position"][:2] for v in initial])
    y_span = float(np.ptp(initial_xy[:, 1]))
    min_separation = min(
        float(np.linalg.norm(a - b)) for i, a in enumerate(initial_xy) for b in initial_xy[i + 1 :]
    )
    yaws = [
        float(np.degrees(2 * np.arctan2(v["quaternion_wxyz"][3], v["quaternion_wxyz"][0])))
        for v in initial
    ]
    if (
        y_span < limits["min_y_span_m"]
        or min_separation < limits["min_separation_m"]
        or max(abs(v) for v in yaws) < limits["min_peak_yaw_deg"]
    ):
        raise RuntimeError("Actual initial physics layout failed random scatter criteria")
    return {
        "passed": True,
        "frames": expected,
        "cameras": 5,
        "depth_rows": depth_rows,
        "rgb_depth_state_frame_alignment": True,
        "physics_success": True,
        "recorded_final_xy_errors_m": final_errors,
        "physical_grasp_lifts_m": [t["lift"] for t in trials],
        "initial_y_span_m": y_span,
        "initial_min_center_separation_m": min_separation,
        "initial_yaws_deg": yaws,
    }


class ArrangeLargestNumber(GlyphTask):
    """Manage a single episode with RoboDojo's registered arrange_largest_number TaskEnv."""

    root = ROOT

    def configure_variant(self):
        args = self.args
        seed = args.seed
        if args.hard:
            self.plan = read(ROOT / self.variant["layouts"])[args.hard_episode_index]
            if self.plan["slot"] != args.hard_episode_index:
                raise ValueError("Hard slot index mismatch")
            seed = self.plan["layout_seed"]
            self.result.update(
                hard_episode_index=args.hard_episode_index, hard_batch_seed=args.hard_batch_seed
            )
        layout, metadata = sample_layout(
            read(ROOT / self.scene["base_layout"]), seed, self.config["randomization"]
        )
        if args.layout_file:
            supplied = read(args.layout_file)
            if args.hard and supplied != layout:
                raise ValueError("Hard replay requires the layout paired with this slot")
            layout = supplied
            metadata = {"profile": "explicit_replay", "seed": seed}
        if (
            sorted([v["category_idx"] % 10 for v in layout["Rigid"]["number"]], reverse=True)
            != self.scene["digits"]
        ):
            raise ValueError("Unexpected digits in layout")
        if args.hard:
            expected = self.plan["layout_sha256"]
            if hashlib.sha256(json.dumps(layout, indent=2).encode()).hexdigest() != expected:
                raise ValueError("Hard layout differs from the validated reference")
        self.layout = layout
        out = args.output_dir
        save(out / "layout_sampling.json", metadata)
        save(out / "layout.json", layout)
        self.result.update(
            layout_sampling=metadata,
            layout_sha256=hashlib.sha256((out / "layout.json").read_bytes()).hexdigest(),
        )

    def plan_transfer(self, arm, name, start, source, r, relative, canonical, dest, vertices):
        m = self.motion
        pth = [start]
        goals = [
            ("lift_preflight", source + np.array([0.0, 0.0, m["lift_m"]]) - r @ relative, r),
            (
                "transfer_preflight",
                np.array([dest[0], dest[1], m["transfer_z_m"]]) - canonical @ relative,
                canonical,
            ),
            (
                "place_above_preflight",
                dest + np.array([0.0, 0.0, 0.025]) - canonical @ relative,
                canonical,
            ),
            ("place_preflight", dest - canonical @ relative, canonical),
        ]
        for phase, goal, rotation in goals:
            pth = self.curobo_backend.plan_pose(arm.index, pth[-1], goal, rotation, phase, name)

    def evaluate(self):
        limits = self.limits
        result = self.result
        ordered = self.ordered
        rows = []
        for i, name in enumerate(ordered):
            p, r = self.pose(self.native_objects[name])
            m, _ = self.pose(self.geometry[f"mat_{i}"])
            vel = np.asarray(self.native_objects[name].get_linear_velocity()).reshape(-1)
            rows.append(
                {
                    "label": name,
                    "digit": int(self.native_objects[name].instance_config["category_idx"]) % 10,
                    "xy_error_m": float(np.linalg.norm(p[:2] - m[:2])),
                    "axis_x_cos": float(r[0, 0]),
                    "axis_y_cos": float(r[1, 1]),
                    "height_m": float(p[2]),
                    "speed": float(np.linalg.norm(vel)),
                }
            )
        joint_error = max(
            float(np.max(np.abs(a.robot.get_joint_positions()[a.arm] - home)))
            for a, home in zip(self.arms, self.parking)
        )
        grippers_open = all(
            float(np.mean(a.robot.get_joint_positions()[a.grip])) > limits["min_open_m"]
            for a in self.arms
        )
        self.native_env.run_reward()
        rm = self.native_env.reward_manager
        checks = rm.check_list[0][-1]
        official = all(
            rm.call_func_parser(c, 0) > 0.999
            if isinstance(c, tuple)
            else any(rm.call_func_parser(x, 0) > 0.999 for x in c)
            for c in checks
        )
        strict = placements_pass(rows, limits)
        result["validation"] = {
            "digits": rows,
            "largest_number": "".join(str(r["digit"]) for r in rows),
            "joint_return_error_rad": joint_error,
            "grippers_open": grippers_open,
            "official_reward_passed": official,
            "strict_passed": bool(
                strict and joint_error < limits["max_home_error_rad"] and grippers_open
            ),
        }
        return bool(official and strict and joint_error < limits["max_home_error_rad"] and grippers_open)

    def run_expert(self):
        for i, name in enumerate(self.ordered):
            self.move_digit(name, f"mat_{i}")

    def collect(self, app):
        self.create_environment(app)
        self.result["initial_objects"] = {n: self.object_pose(n) for n in self.native_objects}
        self.ordered = sorted(
            self.native_objects,
            key=lambda n: int(self.native_objects[n].instance_config["category_idx"]) % 10,
            reverse=True,
        )
        self.run_expert()
        for _ in range(self.limits["verify_samples"]):
            self.hold(self.limits["verify_interval_s"])
            if not self.evaluate():
                raise RuntimeError("Official reward or measured placement check failed")
        self.result.update(
            physics_steps=self.step_count,
            frames=self.writer.frames,
            final_objects={n: self.object_pose(n) for n in self.native_objects},
        )


if __name__ == "__main__":
    raise SystemExit(run(ArrangeLargestNumber, parse_args(), configure_assets, verify))
