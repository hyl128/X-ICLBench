"""Solve one equation with native X5 contact and arithmetic verification."""

import copy
import hashlib
import json
import os
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from core.common.glyphs.task import GlyphTask
from core.common.x5_collection.recording import read, save, verify_recording
from core.common.x5_collection.task import parse_args as worker_args
from core.common.x5_collection.task import run
from tasks.ICL061_solve_equation.x5.equation_solver import solve
from tasks.ICL061_solve_equation.x5.equation_support import apply_support

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    return worker_args(argv, indexed=True)


def configure_assets(repo, models, layout):
    """Make a worker-private USD tree, leaving the original archives intact."""
    base = Path(os.environ.get("ROBODOJO_ASSET_ROOT", repo / "Assets")).resolve()
    cache = Path(os.environ["XICLBENCH_CACHE_ROOT"])
    cache.mkdir(parents=True, exist_ok=True)
    overlay = TemporaryDirectory(dir=cache, prefix="icl061_")
    root = Path(overlay.name)
    for folder in ("Room", "Robots", "Background", "Material", "Sensor", "Eval_Layout"):
        (root / folder).symlink_to(base / folder, target_is_directory=True)
    for kind in ("Rigid", "Geometry"):
        for category, instances in layout[kind].items():
            for item in instances:
                relative = Path("Object/RoboDojo") / kind / category / f"{item['category_idx']:05d}"
                dest = root / relative
                if dest.exists():
                    continue
                dest.mkdir(parents=True)
                source = base / relative
                for name in ("metadata.json", "description.json", "object.usd", "object.usdz"):
                    if (source / name).is_file():
                        (dest / name).symlink_to(source / name)
                if not (dest / "metadata.json").is_file() or not any(
                    (dest / n).is_file() for n in ("object.usd", "object.usdz")
                ):
                    raise FileNotFoundError(source)
    os.environ.update(ROBODOJO_ASSET_ROOT=str(root), ASSETS_PATH=str(root))
    return overlay


def load_slot(bank, index):
    row = bank["slots"][index]
    if row["slot"] != index:
        raise ValueError("Equation slot mismatch")
    layout = {}
    for kind in ("Rigid", "Geometry"):
        layout[kind] = {}
        for category, entries in row[kind].items():
            layout[kind][category] = [
                dict(
                    copy.deepcopy(bank["templates"][key]),
                    label=label,
                    default_pos=position,
                    default_ori=rotation,
                )
                for key, label, position, rotation in entries
            ]
    layout.update(bank["world"])
    if hashlib.sha256(json.dumps(layout, indent=2).encode()).hexdigest() != row["layout_sha256"]:
        raise ValueError("Equation layout checksum mismatch")
    return layout, {k: row[k] for k in ("slot", "equation", "layout_seed", "layout_sha256")}


def stability(history, limits):
    if not history:
        return {"passed": False, "samples": 0}
    history = [h for h in history if h[0] >= history[-1][0] - limits["window_s"]]
    if len(history) < 2:
        return {"passed": False, "samples": len(history)}
    stamps, positions, matrices = map(np.asarray, zip(*history))
    if not np.all(np.diff(stamps) > 0):
        raise ValueError("Nonincreasing pose timestamps")
    rotations = Rotation.from_matrix(matrices)
    span = float(stamps[-1] - stamps[0])
    excursion = float(np.linalg.norm(positions - positions[-1], axis=1).max())
    angle = float(np.degrees((rotations[-1] * rotations.inv()).magnitude()).max())
    speed = float(np.linalg.norm(np.diff(positions, axis=0) / np.diff(stamps)[:, None], axis=1).max())
    passed = (
        span >= limits["min_span_s"] - 1e-9
        and excursion < limits["max_excursion_m"]
        and angle < limits["max_angle_deg"]
        and speed < limits["max_speed_m_s"]
    )
    return {
        "passed": passed,
        "samples": len(history),
        "span_s": span,
        "max_position_excursion_m": excursion,
        "max_orientation_excursion_deg": angle,
        "pose_derived_max_speed_m_s": speed,
    }


def placement(p, r, pad, limits):
    error = float(np.linalg.norm(p[:2] - pad[:2]))
    low, high = limits["height_m"]
    passed = (
        error < limits["max_xy_error_m"]
        and min(r[0, 0], r[1, 1]) > limits["min_axis_cos"]
        and low < p[2] < high
    )
    return {
        "passed": bool(passed),
        "xy_error_m": error,
        "axis_x_cos": float(r[0, 0]),
        "axis_y_cos": float(r[1, 1]),
        "height_m": float(p[2]),
    }


def verify(output, result, limits):
    frames, depth, trace = verify_recording(output, result)
    layout = read(output / "layout.json")
    solution = solve(layout)
    selected = result["selected_label"]
    trials = result.get("grasp_trials", [])
    if (
        solution["candidate_labels"] != [selected]
        or len(trials) != 1
        or trials[0]["object"] != selected
        or not trials[0]["lift"] >= limits["min_lift_m"]
    ):
        raise RuntimeError("Expected one physical lift of the unique solution")
    pad = next(x for x in layout["Geometry"]["cube_cushion"] if x["label"] == solution["missing_mat"])
    history = []
    for row in trace:
        if row["timestamp"] < trace[-1]["timestamp"] - limits["window_s"]:
            continue
        state = row["objects"][selected]
        history.append(
            (
                row["timestamp"],
                np.asarray(state["position"]),
                Rotation.from_quat(np.roll(state["quaternion_wxyz"], -1)).as_matrix(),
            )
        )
    report = stability(history, limits)
    final = placement(*history[-1][1:], np.asarray(pad["default_pos"]), limits)
    if not report["passed"] or not final["passed"]:
        raise RuntimeError("Recorded placement or stability failed")
    for name, initial in result["initial_objects"].items():
        if name == selected:
            continue
        if (
            not np.linalg.norm(np.asarray(trace[-1]["objects"][name]["position"]) - initial["position"])
            < limits["max_drift_m"]
        ):
            raise RuntimeError("Unselected object moved: " + name)
    return {
        "passed": True,
        "frames": frames,
        "cameras": 5,
        "depth_rows": depth,
        "rgb_depth_state_frame_alignment": True,
        "physics_success": True,
        "recorded_final_xy_errors_m": [final["xy_error_m"]],
        "physical_grasp_lifts_m": [trials[0]["lift"]],
        "pose_stability": report,
        "selected_label": selected,
    }


class SolveEquation(GlyphTask):
    root = ROOT

    def configure_variant(self):
        args = self.args
        config = self.config["randomization"]
        slot = args.hard_episode_index if args.hard else args.layout_index
        layout, meta = load_slot(read(ROOT / config["layouts"]), slot)
        meta["profile"] = config["profile"]
        if args.hard:
            self.plan = read(ROOT / self.variant["layouts"])[slot]
            if self.plan["slot"] != slot or self.plan["layout_seed"] != meta["layout_seed"]:
                raise ValueError("Hard slot and equation mismatch")
            self.result.update(hard_episode_index=slot, hard_batch_seed=args.hard_batch_seed)
        if args.layout_file and read(args.layout_file) != layout:
            raise ValueError("Replay requires the paired equation slot")
        self.layout = layout
        solution = solve(layout)
        if len(solution["candidate_labels"]) != 1:
            raise ValueError("Ambiguous equation")
        self.result.update(
            equation_solution=solution,
            mode="operator" if solution["missing_slot"] == 1 else "number",
            layout_sampling=meta,
            layout_sha256=meta["layout_sha256"],
        )
        save(args.output_dir / "layout_sampling.json", meta)
        (args.output_dir / "layout.json").write_text(json.dumps(layout, indent=2))

    def arm_class(self):
        if not self.args.hard:
            return super().arm_class()
        from tasks.ICL061_solve_equation.x5.motion import EquationHardArm

        return EquationHardArm

    def prepare_support(self):
        self.result["equation_support"] = apply_support(self.stage, self.geometry, self.args.output_dir)
        self.pose_history = deque(maxlen=96)

    def after_capture(self):
        selected = self.result.get("selected_label")
        if selected in self.native_objects:
            p, r = self.pose(self.native_objects[selected])
            self.pose_history.append((self.step_count * self.physics_dt, p.copy(), r.copy()))

    def plan_transfer(self, arm, name, start, source, r, relative, canonical, dest, vertices):
        m = self.motion
        result = self.result
        lift_path = self.curobo_backend.plan_pose(
            arm.index,
            start,
            source + np.array([0.0, 0.0, m["lift_m"]]) - r @ relative,
            r,
            "lift_preflight",
            name,
        )
        # A fixed 0.87m object height makes centre-pad transfers fail
        # for X5. Keep the native world/self-collision constraints and
        # select a complete cuRobo route at a lower clear height.
        proxies = result["native_collision_proxies"][str(arm.index)].values()
        rigid_tops = [
            v["world_high_m"][2]
            for v in proxies
            if v["object"] in self.native_objects and v["object"] != name
        ]
        clearance_floor = (
            max(rigid_tops, default=float(dest[2])) - float(vertices[:, 2].min()) + m["clearance_m"]
        )
        for height in m["transfer_heights_m"]:
            if height < clearance_floor:
                continue
            try:
                path = lift_path
                goals = [
                    (
                        "transfer_preflight",
                        np.array([dest[0], dest[1], height]) - canonical @ relative,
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
                    path = self.curobo_backend.plan_pose(
                        arm.index, path[-1], goal, rotation, phase, name
                    )
                # Also establish an empty-hand vertical escape before
                # committing to this grasp and transfer combination.
                release_pose = dest - canonical @ relative
                retreat_height = None
                for distance in m["retreat_distances_m"]:
                    try:
                        self.curobo_backend.plan_pose(
                            arm.index,
                            path[-1],
                            release_pose + np.array([0.0, 0.0, distance]),
                            canonical,
                            "retreat_preflight",
                            None,
                        )
                        retreat_height = distance
                        break
                    except RuntimeError as exc:
                        result.setdefault("retreat_candidate_failures", []).append(str(exc))
                if retreat_height is None:
                    raise RuntimeError("No cuRobo retreat from " + name)

                result["transfer_strategy"] = {
                    "object": name,
                    "arm": arm.index,
                    "object_height_m": height,
                    "clearance_floor_m": clearance_floor,
                    "nominal_retreat_m": retreat_height,
                    "all_stages_curobo_preflight": True,
                }
                return
            except RuntimeError as exc:
                result.setdefault("transfer_candidate_failures", []).append(
                    {"height_m": height, "error": str(exc)}
                )

        raise RuntimeError("No clear transfer height for " + name)

    def transfer_height(self, current):
        return self.result["transfer_strategy"]["object_height_m"]

    def retreat_goal(self, arm, name, ep, er):
        result = self.result
        retreat_goal = None
        for distance in self.motion["retreat_distances_m"]:
            goal = ep + np.array([0.0, 0.0, distance])
            try:
                q = arm.robot.get_joint_positions()[arm.arm].copy()
                self.curobo_backend.plan_pose(arm.index, q, goal, er, "retreat_" + name, None)
                retreat_goal = goal
                result["transfer_strategy"]["executed_retreat_m"] = distance
                break
            except RuntimeError as exc:
                result.setdefault("retreat_candidate_failures", []).append(str(exc))
        if retreat_goal is None:
            raise RuntimeError("No measured cuRobo retreat from " + name)

        return retreat_goal

    def evaluate(self):
        result = self.result
        limits = self.limits
        name = result["selected_label"]
        obj = self.native_objects[name]
        pad, _ = self.pose(self.geometry[result["equation_solution"]["missing_mat"]])
        digit = placement(*self.pose(obj), pad, limits)
        digit.update(label=name, speed=float(np.linalg.norm(obj.get_linear_velocity())))
        joint_error = max(
            float(np.max(np.abs(a.robot.get_joint_positions()[a.arm] - home)))
            for a, home in zip(self.arms, self.parking)
        )
        opened = all(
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
        report = stability(self.pose_history, limits)
        drift = {
            n: float(
                np.linalg.norm(self.pose(o)[0] - np.asarray(result["initial_objects"][n]["position"]))
            )
            for n, o in self.native_objects.items()
            if n != name
        }
        unchanged = all(d < limits["max_drift_m"] for d in drift.values())
        strict = (
            digit["passed"]
            and report["passed"]
            and joint_error < limits["max_home_error_rad"]
            and opened
        )
        result["validation"] = {
            "digits": [digit],
            "unselected_drift_m": drift,
            "unselected_unchanged": unchanged,
            "joint_return_error_rad": joint_error,
            "grippers_open": opened,
            "official_reward_passed": official,
            "strict_passed": strict,
            "pose_stability": report,
            "physx_instantaneous_speed_passed": digit["speed"] < limits["max_speed_m_s"],
        }
        return bool(official and strict and unchanged)

    def run_expert(self):
        solution = self.result["equation_solution"]
        selected = solution["candidate_labels"][0]
        parser = self.native_env.reward_manager.func_parser
        official = self.native_env.find_missing_list(
            parser.get_label_by_prefix(prefix="mat"), parser.get_label_by_prefix(prefix="t")
        )[0]
        self.result.update(selected_label=selected, official_equation_solution=official)
        if selected not in official["missing_list"]:
            raise RuntimeError("Arithmetic solution disagrees with RoboDojo")
        self.move_digit(selected, solution["missing_mat"])

    def collect(self, app):
        from pxr import Usd

        self.models = Path(os.environ["ROBODOJO_ASSET_ROOT"]) / "Object/RoboDojo"
        for archive in sorted(self.models.glob("*/*/*/object.usdz")):
            target = archive.with_suffix(".usd")
            if not target.exists():
                stage = Usd.Stage.Open(str(archive))
                if not stage.Flatten().Export(str(target)):
                    raise RuntimeError("Cannot flatten " + str(archive))
        self.create_environment(app)
        self.result["initial_objects"] = {n: self.object_pose(n) for n in self.native_objects}
        self.run_expert()
        consecutive = 0
        self.result["settling_checks"] = []
        for sample in range(self.limits["max_checks"]):
            self.hold(self.limits["verify_interval_s"])
            passed = self.evaluate()
            consecutive = consecutive + 1 if passed else 0
            self.result["settling_checks"].append(
                {
                    "sample": sample,
                    "step": self.step_count,
                    "passed": passed,
                    "consecutive": consecutive,
                    "validation": copy.deepcopy(self.result["validation"]),
                }
            )
            if consecutive >= self.limits["verify_samples"]:
                break
        else:
            raise RuntimeError("Official or strict success check failed after settling")
        self.result.update(
            physics_steps=self.step_count,
            frames=self.writer.frames,
            final_objects={n: self.object_pose(n) for n in self.native_objects},
        )


if __name__ == "__main__":
    raise SystemExit(run(SolveEquation, parse_args(), configure_assets, verify))
