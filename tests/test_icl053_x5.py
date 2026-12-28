"""CPU behavior and packaging regressions for the retained ICL053 X5 experts."""

import contextlib
import io
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from tasks.ICL053_put_object_cabinet.native.common.environment import parser
from tasks.ICL053_put_object_cabinet.native.common.pose import CabinetPose
from core.common.task_config import TaskConfig
from tasks.ICL053_put_object_cabinet.native.tools.icl053_expert import (
    CleanPutObjectCabinet,
    HardPutObjectCabinet,
)

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "src/tasks/ICL053_put_object_cabinet"


class CabinetCollectionTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(
            os.environ,
            {
                "ROBODOJO_ROOT": os.environ.get(
                    "ROBODOJO_ROOT", str(ROOT / "third_party/RoboDojo")
                ),
            },
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def episode(self, cls, split="clean", slot=0, output=None):
        value = parser()
        args = value.parse_args(
            [
                "--split",
                split,
                "--layout-episode",
                str(slot),
                "--out",
                str(output or "/tmp/icl053-unused-preflight-output"),
                "--config",
                str(TASK / f"assets/layouts/{split}/episode_{slot:03d}.yml"),
                "--prepare-only",
            ]
        )
        args.episode_id = slot + (split == "clean")
        return cls(args, value)

    def test_all_150_cases_prepare_without_importing_the_simulator(self):
        with contextlib.redirect_stdout(io.StringIO()):
            for split, cls in [("clean", CleanPutObjectCabinet), ("hard", HardPutObjectCabinet)]:
                for slot in range(75):
                    with self.subTest(split=split, slot=slot):
                        episode = self.episode(cls, split, slot)
                        episode.prepare()
                        self.assertEqual(episode.ROB["type"], "x5")
                        self.assertEqual(episode.CABINET_APPEARANCE["style"], "coffee_white_contrast")
                        self.assertEqual(episode.CABINET_APPEARANCE["kind"], "two_tone")
                        self.assertEqual(episode.SC["appearance"]["defaults"]["cabinet_color"], "coffee_white_contrast")
                        self.assertIn("appearance.defaults.cabinet_color=coffee_white_contrast", episode.SC["_source"]["overrides"])
                        self.assertEqual(episode.a.set, [])
                        self.assertEqual(
                            episode.DRAWER_LEVEL, episode.SC["objects"]["cabinet"]["drawer_level"]
                        )
                        self.assertTrue(Path(episode.CAB["usd"]).is_file())

    def test_preflight_never_creates_an_episode_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "episode"
            episode = self.episode(CleanPutObjectCabinet, output=output)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(episode.run(), 0)
            self.assertFalse(output.exists())
            self.assertIsNone(episode.app)

    def test_episode_instances_do_not_share_target_or_report_state(self):
        a = self.episode(CleanPutObjectCabinet, slot=0)
        b = self.episode(CleanPutObjectCabinet, slot=1)
        a.prepare()
        b.prepare()
        previous = b.CAB["pos_xy"][:]
        a.CAB["pos_xy"][0] += 100
        a.report["private_event"] = True
        self.assertEqual(b.CAB["pos_xy"], previous)
        self.assertNotIn("private_event", b.report)

    def test_arm_assignment_respects_distance_and_original_tie_rule(self):
        episode = self.episode(CleanPutObjectCabinet)
        episode.arms = {"left": object(), "right": object()}
        episode.bases = {"left": np.array([-0.4, 0, 0]), "right": np.array([0.4, 0, 0])}
        episode.TIE_TOL_M, episode.TIE_RULE = 0.01, "right"
        self.assertEqual(episode.nearest([-0.2, 0.1, 1]), "left")
        self.assertEqual(episode.nearest([0.2, 0.1, 1]), "right")
        self.assertEqual(episode.nearest([0, 0.1, 1]), "right")

    def test_clean_opening_keeps_the_retained_contact_and_retreat_order(self):
        episode = self.episode(CleanPutObjectCabinet)
        episode.prepare()
        calls = []
        episode.cabinet_pose = CabinetPose([0.1, 0.05], 0.8, 90, 0.22, 0.16)
        episode.raw_center = np.array([0.1, 0.2, 0.3])
        episode.handle_rot = np.eye(3)
        handle = np.array([0.1, 0.05, 1.0])
        episode.handle = lambda: handle.copy()
        episode.opening = lambda: 0.09
        episode.measured_tcp = lambda: handle.copy()
        episode.move = lambda position, rotation, phase, **kw: calls.append(
            (phase, np.asarray(position).copy())
        )
        episode.grip = lambda value, phase: calls.append((phase, value))
        episode.prepare_dynamic_return = lambda: calls.append(("prepare_return", None))
        episode.snapshot = lambda phase: calls.append((phase, None))
        episode.mark = lambda phase: calls.append((phase, None))
        episode.report = {"open_guard": {}}
        episode.open_drawer()
        self.assertEqual(
            [row[0] for row in calls],
            [
                "handle_approach",
                "handle_grasp",
                "handle_close",
                "pull_0.09",
                "handle_release",
                "clear_back_single",
                "prepare_return",
                "retreated_and_staged_at_side",
                "open_drawer",
            ],
        )
        np.testing.assert_allclose(calls[0][1], handle + episode.cabinet_pose.outward * 0.06)
        np.testing.assert_allclose(
            calls[5][1],
            handle + episode.cabinet_pose.outward * episode.MOTION["post_open_retreat_m"],
        )
        self.assertTrue(episode.guard_open)

    def test_clean_success_rejects_open_drawer_and_moving_object(self):
        episode = self.episode(CleanPutObjectCabinet)
        episode.prepare()
        episode.arms = {
            "left": SimpleNamespace(data=SimpleNamespace(joint_pos=np.array([[0.044, 0.044]])))
        }
        episode.gi = [0, 1]
        episode.inside_drawer = lambda obj: True
        episode.mark = Mock()
        obj = SimpleNamespace(get_linear_velocity=lambda: np.zeros(3))
        episode.opening = lambda: 0.004
        episode.verify_task(obj)
        self.assertTrue(episode.report["independent_task_success"])
        episode.opening = lambda: 0.006
        with self.assertRaisesRegex(RuntimeError, "final task check failed"):
            episode.verify_task(obj)
        episode.opening = lambda: 0.0
        obj.get_linear_velocity = lambda: np.array([0.03, 0, 0])
        with self.assertRaisesRegex(RuntimeError, "final task check failed"):
            episode.verify_task(obj)

    def test_hard_success_also_rejects_displaced_distractors(self):
        episode = self.episode(HardPutObjectCabinet, "hard")
        with contextlib.redirect_stdout(io.StringIO()):
            episode.prepare()
        episode.arms = {
            "left": SimpleNamespace(data=SimpleNamespace(joint_pos=np.array([[0.044, 0.044]])))
        }
        episode.gi = [0, 1]
        episode.opening = lambda: 0.0
        episode.inside_drawer = lambda obj: True
        episode.mark = Mock()
        obj = SimpleNamespace(get_linear_velocity=lambda: np.zeros(3))
        episode.distractor_bodies = [
            SimpleNamespace(get_world_pose=lambda: (np.array([0.03, 0, 0]), None))
        ]
        episode.fruit_initial_positions = [np.zeros(3)]
        with self.assertRaisesRegex(RuntimeError, "final task check failed"):
            episode.verify_task(obj)

    def test_zero_process_code_cannot_accept_failed_or_unclosed_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            episode = self.episode(CleanPutObjectCabinet, output=Path(folder))
            episode.report = {
                "independent_task_success": True,
                "camera_validation": {"passed": True},
                "data_validation": {"passed": False},
            }
            episode.rc = 0
            episode.write_result()
            self.assertFalse(json.loads((Path(folder) / "result.json").read_text())["success"])
            episode.report["data_validation"]["passed"] = True
            episode.report["camera_file_writer_errors"] = ["disk full"]
            episode.rc = 0
            episode.write_result()
            self.assertFalse(episode.report["success"])
            self.assertFalse(episode.report["writers_closed"])

    def test_hard_uses_the_successful_sources_bounded_measured_backoff_policy(self):
        episode = self.episode(HardPutObjectCabinet, "hard")
        with contextlib.redirect_stdout(io.StringIO()):
            episode.prepare()
        self.assertTrue(episode.SC["adaptive_backoff_orientation"])
        self.assertEqual(
            episode.SC["backoff_tracking"], {"joint_tolerance_rad": 0.15, "link_tolerance_m": 0.005}
        )
        episode.ai = list(range(6))
        episode.left = SimpleNamespace(
            data=SimpleNamespace(joint_pos=np.zeros((1, 8))), set_joint_position_target=Mock()
        )
        episode.target = np.zeros((1, 8))
        episode.carried = False
        episode.pose = lambda position, rotation: [0, 0, 0, 1, 0, 0, 0]
        episode.planner = SimpleNamespace(motion_planner=SimpleNamespace(update_world=Mock()))
        episode.Scene = SimpleNamespace(create=lambda model: model)
        episode.proxy = SimpleNamespace(model=lambda label: {})
        episode.sample_actions = lambda trajectory, label: np.asarray(trajectory)
        episode.check_retreat_trajectory = Mock()
        episode.measured_tcp = lambda: np.zeros(3)
        episode.torch = SimpleNamespace(tensor=lambda value, **kwargs: value, float32=object())
        episode.step = Mock(return_value=8)
        episode.Rbase, episode.BASE = np.eye(3), np.zeros(3)
        episode.PLANNER_DT, episode.RECORDING_FPS, episode.ACTION_STEPS = 1 / 60, 30, 8
        episode.opening = lambda: 0.115
        episode.report = {"moves": []}
        measured = {"error_m": 0.003413, "joint_error_rad": 0.116587, "settle_seconds": 0.4}
        episode.wait_for_tracking = lambda expected, goal: measured.copy()
        plan = {"status": "Success", "position": [np.zeros(6).tolist()]}
        with tempfile.TemporaryDirectory() as folder:
            episode.a.out = Path(folder)
            with contextlib.redirect_stdout(io.StringIO()):
                episode.move(np.zeros(3), np.eye(3), "clear_back_return_04", prepared_plan=plan)
            self.assertEqual(
                episode.report["moves"][-1]["backoff_acceptance"]["policy"],
                "bounded_measured_backoff",
            )
            # The source policy still checks measured clearance and bounded
            # endpoint errors; it does not turn every tracking error into success.
            self.assertGreaterEqual(episode.check_retreat_trajectory.call_count, 3)
            measured["error_m"] = 0.006
            with (
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(RuntimeError, "clearance waypoint tracking failed"),
            ):
                episode.move(np.zeros(3), np.eye(3), "clear_back_return_04", prepared_plan=plan)
            measured["error_m"], measured["joint_error_rad"] = 0.003, 0.16
            with (
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(RuntimeError, "clearance waypoint tracking failed"),
            ):
                episode.move(np.zeros(3), np.eye(3), "clear_back_return_04", prepared_plan=plan)

    def test_seven_configuration_files_and_both_robot_registrations_coexist(self):
        config = TaskConfig.load(TASK)
        self.assertEqual(len(config.files), 7)
        self.assertEqual(config.files["clean"]["case_count"], 75)
        self.assertEqual(config.files["hard"]["case_count"], 75)
        self.assertTrue((TASK / "configs/franka_collection.json").is_file())
        self.assertTrue((TASK / "native/tools/icl053_task_env.py").is_file())

    def test_layout_geometry_and_numeric_parameters_match_source_receipts(self):
        def numbers(value):
            if isinstance(value, dict):
                return {key: numbers(item) for key, item in value.items() if key != "_source"}
            if isinstance(value, list):
                return [numbers(item) for item in value]
            return None if isinstance(value, str) else value

        rows = json.loads((TASK / "configs/source_layouts.json").read_text())["layouts"]
        self.assertEqual(len(rows), 150)
        for row in rows:
            with self.subTest(split=row["split"], slot=row["slot"]):
                path = TASK / row["config"]
                content = path.read_bytes()
                self.assertEqual(hashlib.sha256(content).hexdigest(), row["portable_config_sha256"])
                values = numbers(yaml.safe_load(content))
                digest = hashlib.sha256(
                    json.dumps(values, sort_keys=True, allow_nan=False).encode()
                ).hexdigest()
                self.assertEqual(digest, row["physical_numeric_parameters_sha256"])


if __name__ == "__main__":
    unittest.main()
