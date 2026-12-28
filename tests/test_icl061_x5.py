"""Offline checks for paired X5 equation layouts, route guards and measured success."""

import copy
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from collection_pipeline import launcher
from collection_pipeline.resource_paths import configure
from core.common.task_config import TaskConfig
from tasks.ICL061_solve_equation.x5.equation_solver import calculate, solve
from tasks.ICL061_solve_equation.x5.task import (
    ROOT,
    SolveEquation,
    load_slot,
    parse_args,
    placement,
    stability,
)


class EquationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = TaskConfig.load(ROOT).files
        cls.bank = json.loads((ROOT / cls.config["randomization"]["layouts"]).read_text())
        cls.plans = json.loads((ROOT / cls.config["hard"]["layouts"]).read_text())
        cls.limits = cls.config["success"]

    def test_all_equations_and_clutter_partitions(self):
        with patch.dict(os.environ):
            configure(ROOT.name)
            from core.common.hard_scene import HardSceneConfig
            from core.common.x5_collection.hard import restore_distractors

            catalog = json.loads(Path(os.environ["ROBODOJO_CLUTTER_CATALOG"]).read_text())
            self.assertEqual(len(self.plans), 75)
            self.assertEqual(len(self.bank["slots"]), 75)
            slots = Counter()
            for index, plan in enumerate(self.plans):
                layout, meta = load_slot(self.bank, index)
                solution = solve(layout)
                self.assertEqual(len(solution["candidate_labels"]), 1)
                slots[solution["missing_slot"]] += 1
                self.assertEqual((plan["slot"], plan["layout_seed"]), (index, meta["layout_seed"]))
                items = restore_distractors(
                    plan, catalog, self.config["hard"], [-0.7, -0.6, 0.7, 0.5], 0.765
                )
                self.assertEqual(len(items), 12)
                self.assert_board_clear(layout, items)
                HardSceneConfig(table_styles=(plan["style"],))
            self.assertEqual(slots, {0: 7, 1: 15, 2: 9, 4: 44})

    def assert_board_clear(self, layout, items):
        """Recheck the original exclusion boxes for every stored clutter pose."""
        pads = layout["Geometry"]["cube_cushion"]
        half_width = ((len(pads) - 1) * 0.085 + 0.10) / 2
        regions = [[-half_width - 0.025, -0.185, half_width + 0.025, 0.065]]
        tokens = [token for group in layout["Rigid"].values() for token in group]
        for obj in tokens + pads:
            x, y, _ = obj["default_pos"]
            radius = 0.085 if obj["label"].startswith("mat") else 0.065
            regions.append([x - radius, y - radius, x + radius, y + radius])
        boxes = np.asarray(regions)
        for item in items:
            xy = np.asarray(item["position_xyz_m"][:2])
            distances = np.linalg.norm(xy - np.clip(xy, boxes[:, :2], boxes[:, 2:]), axis=1)
            self.assertGreater(
                distances.min(), item["footprint_radius_m"] + self.config["hard"]["clearance_m"]
            )

    def test_operator_and_number(self):
        self.assertEqual(solve(load_slot(self.bank, 0)[0])["candidate_labels"], ["multiplication"])
        self.assertEqual(solve(load_slot(self.bank, 1)[0])["candidate_labels"], ["num_5"])
        self.assertEqual(solve(load_slot(self.bank, 2)[0])["candidate_labels"], ["num_6"])
        self.assertIsNone(calculate(1, "minus", 2))
        self.assertIsNone(calculate(7, "division", 2))
        self.assertIsNone(calculate(4, "division", 0))
        self.assertEqual(calculate(8, "division", 4), 2)

    def test_corrupt_layout_or_missing_candidate(self):
        bad = copy.deepcopy(self.bank)
        bad["slots"][0]["Rigid"]["number"][0][2][0] += 0.01
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_slot(bad, 0)
        layout, _ = load_slot(self.bank, 0)
        layout["Rigid"].pop("multiplication")
        with self.assertRaisesRegex(ValueError, "No available"):
            solve(layout)

    def test_retry_and_split_keep_slot(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            config = launcher.task_configs()[ROOT.name]
            self.assertEqual(config["entry"], config["hard_entry"])
            for split, seed in [("clean", 61013), ("clean", 161016), ("hard", 1161001)]:
                args = parse_args(
                    launcher.native_arguments(ROOT.name, split, 0, seed, 1, 611117, Path(tmp))
                )
                ep = SolveEquation(args, {})
                ep.configure_variant()
                self.assertEqual(ep.layout, load_slot(self.bank, 1)[0])
                self.assertEqual(ep.result["mode"], "number")
                args.layout_file = Path(tmp) / "layout.json"
                ep.configure_variant()
                args.layout_file.write_text("{}")
                with self.assertRaisesRegex(ValueError, "paired"):
                    ep.configure_variant()

    def test_clearance_height_and_escape_fallback(self):
        args = parse_args(
            ["--robodojo-root", ".", "--render-gpu", "0", "--seed", "42", "--output-dir", "."]
        )
        task = SolveEquation(
            args,
            {"native_collision_proxies": {"0": {"pad": {"object": "t2", "world_high_m": [0, 0, 0.79]}}}},
        )
        task.native_objects = {"t2": object()}
        task.curobo_backend = Mock()

        def plan(index, q, goal, r, phase, carried):
            if phase == "transfer_preflight" and goal[2] > 0.86:
                raise RuntimeError("height")
            if phase == "retreat_preflight" and goal[2] > 0.86:
                raise RuntimeError("escape")
            return np.zeros((2, 6))

        task.curobo_backend.plan_pose.side_effect = plan
        task.plan_transfer(
            SimpleNamespace(index=0),
            "num_5",
            np.zeros(6),
            np.zeros(3),
            np.eye(3),
            np.zeros(3),
            np.eye(3),
            np.array([0, 0, 0.78]),
            np.array([[0, 0, -0.008]]),
        )
        info = task.result["transfer_strategy"]
        self.assertEqual(info["object_height_m"], 0.85)
        self.assertEqual(info["nominal_retreat_m"], 0.075)
        self.assertAlmostEqual(info["clearance_floor_m"], 0.818)

    def test_motion_timing_and_fk(self):
        from tasks.ICL061_solve_equation.x5.motion import (
            endpoint_error,
            execution_steps,
        )

        path = np.array([[0] * 6, [0.15] * 6])
        self.assertGreaterEqual(execution_steps(path, 0.01, 0.01), 20)
        self.assertEqual(execution_steps(path, 1.0, 0.01), 100)
        with self.assertRaises(ValueError):
            execution_steps(np.zeros((3, 5)), 1, 0.01)
        fk = Mock()
        fk.fk.return_value = np.eye(4)
        pe, re = endpoint_error(
            fk, path, [0, 0, 0.02], Rotation.from_euler("z", 9, degrees=True).as_matrix()
        )
        self.assertAlmostEqual(pe, 0.02)
        self.assertAlmostEqual(re, 9)

    def test_continuous_stability_and_placement(self):
        origin = np.array([0.0, 0.0, 0.78])
        history = [(i / 30, origin, np.eye(3)) for i in range(65)]
        self.assertTrue(stability(history, self.limits)["passed"])
        self.assertFalse(stability(history[:60], self.limits)["passed"])
        for p, r in [
            (origin + [0.0003, 0, 0], np.eye(3)),
            (origin, Rotation.from_euler("z", 1, degrees=True).as_matrix()),
        ]:
            moved = history.copy()
            moved[30] = (1.0, p, r)
            self.assertFalse(stability(moved, self.limits)["passed"])
        self.assertTrue(placement(origin, np.eye(3), origin, self.limits)["passed"])
        for p, r in [
            (origin + [0.018, 0, 0], np.eye(3)),
            (origin, np.diag([-1, -1, 1])),
            (origin + [0, 0, 0.04], np.eye(3)),
        ]:
            self.assertFalse(placement(p, r, origin, self.limits)["passed"])
