"""Push the backs of three blocks into line using a physical 25 cm ruler."""

import copy
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from core.common.x5_collection.recording import read, save
from core.common.x5_collection.task import X5Task, run
from core.common.x5_collection.task import parse_args as worker_args
from tasks.ICL049_align_blocks.x5.validation import (
    CUBES,
    alignment,
    line_fit,
    valid_contacts,
    verify,
)

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    return worker_args(argv, indexed=True)


def configure_assets(repo, models, layout):
    """Share the committed ruler and cube with Franka without editing the asset root."""
    base = Path(os.environ.get("ROBODOJO_ASSET_ROOT", repo / "Assets")).resolve()
    for group, items in layout["Rigid"].items():
        for i in {item["category_idx"] for item in items}:
            directory = models / "Rigid" / group / f"{i:05d}"
            with (directory / "object.usd").open("rb") as stream:
                if stream.read(48).startswith(b"version https://git-lfs.github.com"):
                    raise ValueError("Run git lfs pull for the ruler and cube")
            if not (directory / "metadata.json").is_file():
                raise FileNotFoundError(directory / "metadata.json")
    cache = Path(os.environ["XICLBENCH_CACHE_ROOT"])
    cache.mkdir(parents=True, exist_ok=True)
    overlay = TemporaryDirectory(dir=cache, prefix="icl049_")
    root = Path(overlay.name)
    for folder in ("Room", "Robots", "Background", "Material", "Sensor", "Eval_Layout"):
        (root / folder).symlink_to(base / folder, target_is_directory=True)
    objects = root / "Object/RoboDojo"
    objects.mkdir(parents=True)
    (objects / "Rigid").symlink_to(models / "Rigid", target_is_directory=True)
    (objects / "Geometry").symlink_to(base / "Object/RoboDojo/Geometry", target_is_directory=True)
    os.environ.update(ROBODOJO_ASSET_ROOT=str(root), ASSETS_PATH=str(root))
    return overlay


def restore_layout(base, source):
    layout = copy.deepcopy(base)
    for instances in layout["Rigid"].values():
        for item in instances:
            pose = source["poses"][item["label"]]
            item.update(default_pos=pose["position"], default_ori=pose["quaternion_wxyz"])
    if hashlib.sha256(json.dumps(layout, indent=2).encode()).hexdigest() != source["layout_sha256"]:
        raise ValueError("Ruler layout checksum mismatch")
    return layout


class AlignBlocks(X5Task):
    root = ROOT

    def __init__(self, args, result):
        super().__init__(args, result)
        self.contact_subscription = None
        self.contacts = dict.fromkeys(CUBES, 0)
        self.direct_robot_cube_contacts = []
        self.max_cube_lift = dict.fromkeys(CUBES, 0.0)

    def configure_variant(self):
        args = self.args
        slot = args.hard_episode_index if args.hard else args.layout_index
        config = self.config["randomization"]
        self.source = read(ROOT / config["layouts"])[slot]
        if self.source["slot"] != slot:
            raise ValueError("Layout slot mismatch")
        self.layout = restore_layout(read(ROOT / self.scene["base_layout"]), self.source)
        if args.layout_file and read(args.layout_file) != self.layout:
            raise ValueError("Replay requires the paired ruler layout")
        if args.hard:
            self.plan = read(ROOT / self.variant["layouts"])[slot]
            if self.plan["slot"] != slot or self.plan["layout_seed"] != self.source["layout_seed"]:
                raise ValueError("Hard plan slot mismatch")
            self.result.update(hard_episode_index=slot, hard_batch_seed=args.hard_batch_seed)
        meta = {k: v for k, v in self.source.items() if k != "poses"}
        meta["profile"] = config["profile"]
        self.result.update(layout_sampling=meta, layout_sha256=meta["layout_sha256"])
        save(args.output_dir / "layout_sampling.json", meta)
        (args.output_dir / "layout.json").write_text(json.dumps(self.layout, indent=2))

    def create_scene(self, app):
        # Install reports while RoboDojo creates the actors, before simulation starts.
        from unittest.mock import patch

        import carb
        from env.scene_manager.objects.rigid import RigidObject
        from pxr import PhysxSchema

        original = RigidObject.__init__

        def reported_init(obj, *values, **options):
            original(obj, *values, **options)
            api = PhysxSchema.PhysxContactReportAPI.Apply(obj.stage.GetPrimAtPath(obj.prim_path))
            api.CreateThresholdAttr().Set(0.0)

        with patch.object(RigidObject, "__init__", reported_init):
            scene = super().create_scene(app)
        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)
        self.result["contact_reporting"] = {
            "cpu_contact_processing": True,
            "report_threshold": 0.0,
            "solver_parameters_changed": False,
        }
        return scene

    def prepare_support(self):
        self.appearance()

    def arm_class(self):
        from tasks.ICL049_align_blocks.x5.motion import PushArm

        return PushArm

    def create_planner(self):
        from tasks.ICL049_align_blocks.x5.motion import PushPlanner

        self.track_contacts()
        return PushPlanner(self)

    def appearance(self):
        result = self.result
        from pxr import Gf, Sdf, UsdShade

        for name, obj in self.native_objects.items():
            color = obj.instance_config.get("visual", {}).get(
                "color", (0.58, 0.34, 0.13) if name == "target" else (0.65, 0.012, 0.025)
            )
            mat = UsdShade.Material.Define(self.stage, "/World/ICL049Materials/" + name)
            shader = UsdShade.Shader.Define(self.stage, str(mat.GetPath()) + "/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(self.scene["roughness"])
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(self.stage.GetPrimAtPath(obj.prim_path)).Bind(
                mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )
        result["task_appearance"] = {"tool": "wood color", "blocks": "red", "physics_changed": False}

    def track_contacts(self):
        result = self.result
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools, PhysxSchema

        for obj in self.native_objects.values():
            api = PhysxSchema.PhysxContactReportAPI.Apply(self.stage.GetPrimAtPath(obj.prim_path))
            api.CreateThresholdAttr().Set(0.0)
        paths = {n: o.prim_path for n, o in self.native_objects.items()}
        result["robot_tool_contact_reports"] = 0
        result["contact_actor_samples"] = []

        def label(actor):
            path = str(PhysicsSchemaTools.intToSdfPath(actor))
            for n, root in paths.items():
                if path == root or path.startswith(root + "/"):
                    return n
            return path

        def callback(headers, data):
            for header in headers:
                names = [label(header.actor0), label(header.actor1)]
                if (
                    names not in result["contact_actor_samples"]
                    and len(result["contact_actor_samples"]) < 20
                ):
                    result["contact_actor_samples"].append(names)
                if "target" in names and any("/robot" in n for n in names):
                    result["robot_tool_contact_reports"] += 1
                for cube in self.contacts:
                    if set(names) == {"target", cube}:
                        self.contacts[cube] += 1
                    if (
                        cube in names
                        and any("/robot" in n for n in names)
                        and len(self.direct_robot_cube_contacts) < 20
                    ):
                        self.direct_robot_cube_contacts.append(
                            {"step": self.step_count, "actors": names}
                        )

        self.contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(
            callback
        )

    def after_physics(self):
        if hasattr(self, "initial"):
            for name in self.contacts:
                lift = float(
                    self.pose(self.native_objects[name])[0][2] - self.initial[name]["position"][2]
                )
                self.max_cube_lift[name] = max(self.max_cube_lift[name], lift)
                if lift >= self.limits["max_cube_lift_m"]:
                    raise RuntimeError(f"{name}: lifted during pushing by {lift}m")

    def run_expert(self):
        m = self.motion
        limits = self.limits
        result = self.result
        times = m["seconds"]
        index = m["arm_index"]

        # Two open fingertips push the rear face symmetrically. The actual
        # triangular ruler is not a stable top-down pinch object.
        from core.common.x5_grasp_geometry import load_x5_gripper

        arm = self.arms[index]
        obj = self.native_objects["target"]
        source, tool_r = self.pose(obj)
        tangent = tool_r[:, 0].copy()
        tangent[2] = 0
        tangent /= np.linalg.norm(tangent)
        normal = np.array([-tangent[1], tangent[0], 0.0])
        yaw = np.arctan2(tangent[1], tangent[0])
        r = (
            Rotation.from_euler("z", yaw + np.pi / 2).as_matrix()
            @ Rotation.from_euler("y", 90, degrees=True).as_matrix()
        )
        geometry = load_x5_gripper(Path(os.environ["ROBODOJO_ASSET_ROOT"]) / "Robots/x5/X5A.urdf")
        finger_vertices = np.concatenate(
            [v.reshape(-1, 3) @ r.T for v in geometry.meshes(m["open_m"]).values()]
        )
        ee_z = self.scene["table_z_m"] + m["clearance_m"] - float(finger_vertices[:, 2].min())
        start = source + tangent * m["tangent_offset_m"] + normal * m["normal_offset_m"]
        start[2] = ee_z
        approach = start + np.array([0.0, 0.0, m["approach_m"]])
        distance = float(self.source["push_distance_m"])
        command_distance = distance + m["overtravel_m"]
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        path = self.curobo_backend.plan_pose(index, q, approach, r, "approach_preflight")
        path = self.curobo_backend.plan_pose(index, path[-1], start, r, "push_engage_preflight")
        count = int(np.ceil(command_distance / m["segment_m"]))
        for i in range(1, count + 1):
            goal = start + normal * min(command_distance, i * m["segment_m"])
            path = self.curobo_backend.plan_pose(index, path[-1], goal, r, "push_preflight", None)
        result["nominal_preflight"] = {
            "passed": True,
            "distance_m": command_distance,
            "planner": "native cuRobo",
        }
        result["tool_interaction"] = {
            "mode": "symmetric rear two-finger pushing",
            "grip_m": m["open_m"],
            "finger_table_clearance_m": m["clearance_m"],
            "ee_height_m": ee_z,
            "tool_half_length_m": self.scene["tool_length_m"] / 2,
        }
        arm.move_to(approach, r, "approach_tool", seconds=times["approach"])
        arm.move_to(start, r, "push_engage_tool", seconds=times["engage"])
        result["push_guards"] = []
        for i in range(1, count + 1):
            goal = start + normal * min(command_distance, i * m["segment_m"])
            arm.move_to(goal, r, f"push_tool_{i:03d}", seconds=times["segment"])
            actual, rotation = self.pose(obj)
            progress = float((actual - source) @ normal)
            sideways = float((actual - source) @ tangent)
            tool_yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
            yaw_error = float(np.degrees(np.arctan2(np.sin(tool_yaw - yaw), np.cos(tool_yaw - yaw))))
            lag = float(min(command_distance, i * m["segment_m"]) - progress)
            result["push_guards"].append(
                {
                    "segment": i,
                    "tool_progress_m": progress,
                    "tool_lag_m": lag,
                    "lateral_drift_m": sideways,
                    "yaw_error_deg": yaw_error,
                    "contacts": dict(self.contacts),
                }
            )
            if abs(sideways) > limits["max_drift_m"] or abs(yaw_error) > limits["max_yaw_error_deg"]:
                raise RuntimeError("Ruler yaw/lateral drift during rear pushing")
            if lag > limits["max_lag_m"]:
                raise RuntimeError("Fingertips failed to engage ruler")
            if abs(actual[2] - source[2]) > limits["max_tool_z_change_m"]:
                raise RuntimeError("Tool left tabletop")
        result["tool_push_distance_m"] = float((self.pose(obj)[0] - source) @ normal)
        self.hold(times["hold"])
        ep, er = arm.pose()
        retreat = None
        for height in m["retreat_distances_m"]:
            try:
                self.curobo_backend.plan_pose(
                    index,
                    arm.robot.get_joint_positions()[arm.arm].copy(),
                    ep + np.array([0.0, 0.0, height]),
                    er,
                    "retreat_tool",
                )
                retreat = ep + np.array([0.0, 0.0, height])
                break
            except RuntimeError as exc:
                result.setdefault("retreat_candidates", []).append(str(exc))
        if retreat is None:
            raise RuntimeError("No cuRobo retreat from pushed ruler")
        arm.move_to(retreat, er, "retreat_tool", seconds=times["retreat"])
        arm.return_home()

    def evaluate(self):
        limits = self.limits
        poses = [self.pose(self.native_objects[n]) for n in CUBES]
        positions, rotations = zip(*poses)
        error, angles = alignment(positions, rotations)
        moved = [
            float(np.linalg.norm(p[:2] - self.initial[n]["position"][:2]))
            for n, p in zip(CUBES, positions)
        ]
        speeds = [float(np.linalg.norm(self.native_objects[n].get_linear_velocity())) for n in CUBES]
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
        report = {
            "official_reward_passed": official,
            "max_line_error_m": error,
            "axis_errors_deg": angles,
            "cube_displacement_m": moved,
            "cube_speeds_m_s": speeds,
            "max_cube_lift_m": self.max_cube_lift,
            "tool_cube_physx_contact_reports": self.contacts,
            "direct_robot_cube_contacts": self.direct_robot_cube_contacts,
            "joint_return_error_rad": joint_error,
            "grippers_open": opened,
            "robot_tool_contact_reports": self.result["robot_tool_contact_reports"],
        }
        strict = (
            error < limits["max_line_error_m"]
            and max(angles) < limits["max_axis_error_deg"]
            and min(moved) > limits["min_displacement_m"]
            and max(speeds) < limits["max_speed_m_s"]
            and joint_error < limits["max_home_error_rad"]
            and opened
            and max(self.max_cube_lift.values()) < limits["max_cube_lift_m"]
            and valid_contacts(report)
            and self.result["tool_push_distance_m"] > limits["min_push_m"]
        )
        report["strict_passed"] = bool(strict)
        self.result["validation"] = report
        return bool(official and strict)

    def collect(self, app):
        self.create_environment(app)
        self.initial = {n: self.object_pose(n) for n in self.native_objects}
        self.result["initial_objects"] = self.initial
        error, _ = line_fit([self.initial[n]["position"] for n in CUBES])
        if error < self.limits["min_initial_error_m"]:
            raise RuntimeError("Already aligned at reset")
        self.run_expert()
        for _ in range(self.limits["verify_samples"]):
            self.hold(self.limits["verify_interval_s"])
            if not self.evaluate():
                raise RuntimeError("Official or measured alignment check failed")
        self.result.update(
            physics_steps=self.step_count,
            frames=self.writer.frames,
            final_objects={n: self.object_pose(n) for n in self.native_objects},
        )

    def close(self):
        self.contact_subscription = None
        super().close()


if __name__ == "__main__":
    raise SystemExit(run(AlignBlocks, parse_args(), configure_assets, verify))
