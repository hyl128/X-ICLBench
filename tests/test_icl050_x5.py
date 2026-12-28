"""ICL050 configuration, deterministic layouts and measured-state limits without Isaac Sim."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from collection_pipeline import launcher
from collection_pipeline.resource_paths import configure
from core.common.task_config import TaskConfig
from tasks.ICL050_arrange_largest_number.x5.task import (
    ROOT,
    ArrangeLargestNumber,
    parse_args,
    placements_pass,
    sample_layout,
)


class DigitTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = TaskConfig.load(ROOT).files
        cls.base = json.loads((ROOT / cls.config["scene"]["base_layout"]).read_text())
        cls.plans = json.loads((ROOT / cls.config["hard"]["layouts"]).read_text())

    def test_launcher_arguments_and_replay(self):
        config = launcher.task_configs()[ROOT.name]
        self.assertEqual(config["entry"], config["hard_entry"])
        with patch.dict(os.environ), tempfile.TemporaryDirectory() as tmp:
            for split in ("clean", "hard"):
                with self.subTest(split=split):
                    out = Path(tmp) / split
                    out.mkdir()
                    args = parse_args(
                        launcher.native_arguments(ROOT.name, split, 0, 5001, 0, 501117, out)
                    )
                    self.assertEqual(args.hard, split == "hard")
                    task = ArrangeLargestNumber(args, {})
                    task.configure_variant()
                    self.assertEqual(task.layout, json.loads((out / "layout.json").read_text()))
                    self.assertEqual(task.layout["Geometry"], self.base["Geometry"])
                    args.layout_file = out / "layout.json"
                    replay = ArrangeLargestNumber(args, {})
                    replay.configure_variant()
                    self.assertEqual(replay.layout, task.layout)
                    if args.hard:
                        args.hard_episode_index = 1
                        with self.assertRaises(ValueError):
                            ArrangeLargestNumber(args, {}).configure_variant()

    def test_scatter_reproduces_accepted_seeds(self):
        c = self.config["randomization"]
        seeds = [p["layout_seed"] for p in self.plans]
        self.assertEqual(len(set(seeds)), 75)
        original = copy.deepcopy(self.base)
        for seed in seeds:
            layout, meta = sample_layout(self.base, seed, c)
            self.assertEqual(layout, sample_layout(self.base, seed, c)[0])
            xy = np.asarray([r["position"][:2] for r in meta["digits"]])
            for row in meta["digits"]:
                self.assertEqual(row["position"][0] < 0, row["digit"] in (8, 7))
            self.assertGreaterEqual(np.ptp(xy[:, 1]), c["min_y_span_m"])
            self.assertGreaterEqual(
                min(np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[i + 1 :]),
                c["min_separation_m"],
            )
        self.assertEqual(self.base, original)

    def test_hard_slot_geometry_and_partition(self):
        with patch.dict(os.environ):
            configure(ROOT.name)
            from core.common.hard_scene import HardSceneConfig
            from core.common.x5_collection.hard import restore_distractors

            catalog = json.loads(
                (ROOT.parents[1] / "assets/shared/distractors/unified/catalog.json").read_text()
            )

            def restore(plan):
                return restore_distractors(
                    plan, catalog, self.config["hard"], [-0.7, -0.6, 0.7, 0.5], 0.76
                )

            for i, plan in enumerate(self.plans):
                self.assertEqual(plan["slot"], i)
                self.assertEqual(len(restore(plan)), 12)
                HardSceneConfig(table_styles=(plan["style"],))
            bad = copy.deepcopy(self.plans[0])
            bad["distractors"][1]["xy"] = bad["distractors"][0]["xy"]
            with self.assertRaises(ValueError):
                restore(bad)

    def test_strict_placement_boundaries(self):
        limits = self.config["success"]
        valid = {
            "xy_error_m": 0.0179,
            "axis_x_cos": 1.0,
            "axis_y_cos": 1.0,
            "height_m": 0.78,
            "speed": 0.0,
        }
        self.assertTrue(placements_pass([valid] * 4, limits))
        self.assertFalse(placements_pass([valid] * 3, limits))
        for key, value in [
            ("xy_error_m", 0.018),
            ("axis_y_cos", 0.85),
            ("height_m", 0.8),
            ("speed", 0.005),
        ]:
            with self.subTest(key=key):
                self.assertFalse(placements_pass([valid] * 3 + [{**valid, key: value}], limits))

    def test_contact_exemptions_are_phase_specific(self):
        from types import SimpleNamespace

        from core.common.glyphs.motion import DigitPlanner

        planner = DigitPlanner.__new__(DigitPlanner)
        planner.env = SimpleNamespace(active="digit_0", active_pad_name="mat_0")
        self.assertTrue(planner.exclude_obstacle("digit_0", None, "grasp_preflight"))
        self.assertTrue(planner.exclude_obstacle("mat_0", "digit_0", "place_preflight"))
        self.assertFalse(planner.exclude_obstacle("mat_0", "digit_0", "transfer_preflight"))
        self.assertFalse(planner.exclude_obstacle("hard/plate", "digit_0", "place_preflight"))
        self.assertFalse(planner.exclude_obstacle("digit_1", None, "grasp_preflight"))

    def test_route_preflight_checks_every_segment_and_digit_two_offset(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        args = parse_args(
            ["--robodojo-root", ".", "--render-gpu", "0", "--seed", "5001", "--output-dir", "."]
        )
        task = ArrangeLargestNumber(args, {})
        task.native_objects = {"digit_0": SimpleNamespace(instance_config={"category_idx": 2})}
        task.curobo_backend = Mock()
        plan = task.curobo_backend.plan_pose
        plan.return_value = np.zeros((2, 6))
        robot = Mock()
        robot.get_joint_positions.return_value = np.zeros(8)
        arm = SimpleNamespace(index=1, robot=robot, arm=list(range(6)))
        origin = np.array([0.18, -0.25, 0.77])
        target = np.array([0.10, 0.01, 0.78])
        rotation, _, grasp = task.plan_grasp(arm, "digit_0", origin, np.eye(3), target)
        np.testing.assert_allclose(grasp + rotation @ task.motion["tcp_m"], origin + [0, -0.016, 0.002])
        self.assertEqual(
            [call.args[4] for call in plan.call_args_list],
            [
                "approach_preflight",
                "grasp_preflight",
                "lift_preflight",
                "transfer_preflight",
                "place_above_preflight",
                "place_preflight",
            ],
        )
        plan.side_effect = RuntimeError("unreachable")
        with self.assertRaisesRegex(RuntimeError, "No cuRobo grasp route"):
            task.plan_grasp(arm, "digit_0", origin, np.eye(3), target)
        self.assertEqual(len(task.result["grasp_candidate_failures"]), 4)

    def test_asset_overlay_includes_the_native_camera_stand(self):
        from tasks.ICL050_arrange_largest_number.x5.task import configure_assets

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"XICLBENCH_CACHE_ROOT": tmp, "ROBODOJO_ASSET_ROOT": tmp}),
        ):
            stand = Path(tmp) / "Object/RoboDojo/Geometry/camera_stand/00000"
            stand.mkdir(parents=True)
            for name in ("metadata.json", "object.usd"):
                (stand / name).touch()
            models = Path(tmp) / "models"
            for kind, category, index in [
                ("Geometry", "cube_cushion", 1),
                *(("Rigid", "number", v) for v in (0, 2, 7, 8)),
            ]:
                folder = models / kind / category / f"{index:05d}"
                folder.mkdir(parents=True)
                for name in ("metadata.json", "object.usd"):
                    (folder / name).touch()
            with configure_assets(Path(tmp), models, self.base) as overlay:
                self.assertEqual(
                    (Path(overlay) / "Object/RoboDojo/Geometry/camera_stand/00000").resolve(), stand
                )
