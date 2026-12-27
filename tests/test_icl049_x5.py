"""ICL049 paired layouts, ruler-only contacts and independent trajectory checks."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from collection_pipeline import launcher
from collection_pipeline.resource_paths import configure
from core.common.task_config import TaskConfig
from tasks.ICL049_align_blocks.x5.task import (
    ROOT,
    AlignBlocks,
    configure_assets,
    parse_args,
    restore_layout,
)
from tasks.ICL049_align_blocks.x5.validation import (
    CUBES,
    alignment,
    check_trajectory,
    line_fit,
    valid_contacts,
)


class AlignBlocksTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = TaskConfig.load(ROOT).files
        cls.base = json.loads((ROOT / cls.config["scene"]["base_layout"]).read_text())
        cls.slots = json.loads((ROOT / cls.config["randomization"]["layouts"]).read_text())
        cls.plans = json.loads((ROOT / cls.config["hard"]["layouts"]).read_text())
        cls.limits = cls.config["success"]

    def test_paired_layouts_and_motion_corridor(self):
        with patch.dict(os.environ):
            configure(ROOT.name)
            from core.common.hard_scene import HardSceneConfig
            from core.common.x5_collection.hard import restore_distractors

            catalog = json.loads(Path(os.environ["ROBODOJO_CLUTTER_CATALOG"]).read_text())
            hard = self.config["hard"]

            def restore(plan):
                return restore_distractors(plan, catalog, hard, [-0.7, -0.6, 0.7, 0.5], 0.765)

            self.assertEqual(len(self.slots), 75)
            self.assertEqual(len(self.plans), 75)
            for i, (row, plan) in enumerate(zip(self.slots, self.plans)):
                self.assertEqual(
                    (row["slot"], plan["slot"], plan["layout_seed"]), (i, i, row["layout_seed"])
                )
                layout = restore_layout(self.base, row)
                cubes = layout["Rigid"]["cube"]
                self.assertEqual([c["label"] for c in cubes], list(CUBES))
                self.assertGreaterEqual(
                    line_fit([c["default_pos"] for c in cubes])[0], self.limits["min_initial_error_m"]
                )
                self.assertEqual(layout["Rigid"]["triangular_prism"][0]["category_idx"], 1)
                self.assertGreater(row["push_distance_m"], self.limits["min_push_m"])
                self.assertEqual(len(restore(plan)), 12)
                HardSceneConfig(table_styles=(plan["style"],))
            bad = copy.deepcopy(self.plans[0])
            bad["sweep_bounds_xy"] = [-0.7, -0.6, 0.7, 0.5]
            with self.assertRaisesRegex(ValueError, "sweep"):
                restore(bad)

    def test_retry_replay_and_wrong_slot(self):
        with patch.dict(os.environ), tempfile.TemporaryDirectory() as tmp:
            cfg = launcher.task_configs()[ROOT.name]
            self.assertEqual(cfg["entry"], cfg["hard_entry"])
            for split, seed in [("clean", 49001), ("hard", 1149001), ("clean", 149004)]:
                args = parse_args(
                    launcher.native_arguments(ROOT.name, split, 0, seed, 1, 491117, Path(tmp))
                )
                task = AlignBlocks(args, {})
                task.configure_variant()
                self.assertEqual(task.layout, restore_layout(self.base, self.slots[1]))
                args.layout_file = Path(tmp) / "layout.json"
                task.configure_variant()
                args.layout_file.write_text(json.dumps(self.base))
                with self.assertRaisesRegex(ValueError, "paired"):
                    task.configure_variant()
        corrupt = copy.deepcopy(self.slots[0])
        corrupt["poses"]["cube0"]["position"][0] += 0.02
        with self.assertRaisesRegex(ValueError, "checksum"):
            restore_layout(self.base, corrupt)

    def test_only_ruler_is_a_contact_exception(self):
        from tasks.ICL049_align_blocks.x5.motion import PushPlanner

        planner = PushPlanner.__new__(PushPlanner)
        for phase in ("approach_tool", "push_tool_001", "push_preflight", "retreat_tool"):
            self.assertTrue(planner.exclude_obstacle("target", None, phase))
            for name in (*CUBES, "hard/plate", "other_arm/link6"):
                self.assertFalse(planner.exclude_obstacle(name, None, phase))
        self.assertFalse(planner.exclude_obstacle("target", None, "return_to_origin"))

    def test_contacts_require_two_separate_interfaces(self):
        report = {
            "tool_cube_physx_contact_reports": dict.fromkeys(CUBES, 5),
            "robot_tool_contact_reports": 2,
            "direct_robot_cube_contacts": [],
        }
        self.assertTrue(valid_contacts(report))
        for change in [
            {"robot_tool_contact_reports": 0},
            {"direct_robot_cube_contacts": [{"step": 1}]},
            {"tool_cube_physx_contact_reports": {"cube0": 1, "cube1": 0, "cube2": 1}},
            {"tool_cube_physx_contact_reports": {"cube0": 1, "cube1": 1}},
        ]:
            self.assertFalse(valid_contacts({**report, **change}))

    def test_axis_alignment_respects_square_symmetry(self):
        points = np.array([[-0.06, 0, 0], [0, 0, 0], [0.06, 0, 0]])
        rotations = Rotation.from_euler("z", [0, 90, 170], degrees=True).as_matrix()
        error, angles = alignment(points, rotations)
        self.assertAlmostEqual(error, 0)
        np.testing.assert_allclose(angles, [0, 0, 10], atol=1e-5)

    def test_trajectory_rejects_lift_drift_and_bad_orientation(self):
        def poses(ys):
            return {
                name: {"position": [x, y, 0.782], "quaternion_wxyz": [1, 0, 0, 0]}
                for name, x, y in zip(CUBES, [-0.06, 0, 0.06], ys)
            }

        result = {
            "initial_objects": poses([-0.14, -0.07, -0.14]),
            "tool_push_distance_m": 0.16,
            "validation": {
                "official_reward_passed": True,
                "strict_passed": True,
                "robot_tool_contact_reports": 1,
                "tool_cube_physx_contact_reports": dict.fromkeys(CUBES, 5),
                "direct_robot_cube_contacts": [],
            },
        }
        trace = [{"timestamp": i / 30, "objects": poses([0, 0, 0])} for i in range(61)]
        self.assertAlmostEqual(check_trajectory(trace, result, self.limits)["max_line_error_m"], 0)
        for index, field, value in [
            (14, "position", [0, 0, 0.791]),
            (20, "position", [0, 0.002, 0.782]),
            (-1, "quaternion_wxyz", [0.98, 0, 0, 0.2]),
            (-1, "position", [0, 0.02, 0.782]),
        ]:
            bad = copy.deepcopy(trace)
            bad[index]["objects"]["cube1"][field] = value
            with self.assertRaises(RuntimeError):
                check_trajectory(bad, result, self.limits)
        with self.assertRaisesRegex(RuntimeError, "Already aligned"):
            check_trajectory(
                trace, {**result, "initial_objects": poses([-0.14, -0.14, -0.14])}, self.limits
            )

    def test_asset_overlay_uses_shared_rigid_models(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, ROBODOJO_ASSET_ROOT=tmp, XICLBENCH_CACHE_ROOT=tmp),
        ):
            root = Path(tmp)
            models = root / "models"
            for category in ("cube/00000", "triangular_prism/00001"):
                directory = models / "Rigid" / category
                directory.mkdir(parents=True)
                (directory / "object.usd").write_text("#usda 1.0")
                (directory / "metadata.json").write_text("{}")
            with configure_assets(root, models, self.base) as overlay:
                objects = Path(overlay) / "Object/RoboDojo"
                self.assertEqual((objects / "Rigid").resolve(), models / "Rigid")
                self.assertEqual((objects / "Geometry").resolve(), root / "Object/RoboDojo/Geometry")
            self.assertFalse(Path(overlay).exists())
            self.assertTrue(models.is_dir())
