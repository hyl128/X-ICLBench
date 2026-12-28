"""Lifecycle and portable CLI for cabinet manipulation experts.

Simulation, collision and recording components populate instance-owned state.
Task subclasses implement the action phases and the final success predicate.
The module can be imported and preflighted without loading Isaac Sim.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

from collection_pipeline.resource_paths import configure, repository_root
from core.common.task_config import TaskConfig
from . import configuration
from .pose import CabinetPose


class RetreatComplete(Exception):
    """The retained controller's optional retreat diagnostic completion."""


class CabinetEpisode(ABC):
    """Own one independent scene, its expert and its recording lifecycle."""

    def __init__(self, args, parser):
        self.a, self.p = args, parser
        self.task_root = repository_root() / "src/tasks" / self.task_id
        self.bundle = TaskConfig.load(self.task_root)
        self.runtime_root = Path(os.environ["ROBODOJO_ROOT"])
        self.HERE = self.task_root / "assets/x5"
        # Old module globals become explicit, instance-local dependencies.
        self.json, self.math, self.np = json, math, np
        self.os, self.Path, self.sys = os, Path, sys
        self.subprocess, self.traceback = subprocess, traceback
        self.CabinetPose, self.RetreatComplete = CabinetPose, RetreatComplete
        for name in (
            "save_used",
            "resolve_table",
            "resolve_cabinet",
            "head_camera",
            "light_preset",
            "table_top_z",
        ):
            setattr(self, name, getattr(configuration, name))
        self.rc, self.app = 1, None
        self.report = {}

    def load_from_args(self, args):
        # Keep historical layout files immutable and record the public visual
        # preset as an explicit effective-input override for both splits.
        effective_args = argparse.Namespace(**vars(args))
        effective_args.set = list(args.set)
        preset = self.bundle.files["scene"].get("cabinet_color")
        selected = args.cabinet_color if args.cabinet_color is not None else preset
        if selected is not None:
            effective_args.set.append(f"appearance.defaults.cabinet_color={selected}")
        values = configuration.load_from_args(effective_args)

        def resolve(value):
            if isinstance(value, dict):
                return {key: resolve(item) for key, item in value.items()}
            if isinstance(value, list):
                return [resolve(item) for item in value]
            if isinstance(value, str) and value.startswith("${TASK_ASSETS}/"):
                return str(self.HERE / value.removeprefix("${TASK_ASSETS}/"))
            return value

        return resolve(values)

    def prepare(self):
        self.configure_scene()
        self.report = {
            "task": self.task_id,
            "source_task": "T04",
            "robot": "x5",
            "split": self.a.split,
            "layout_episode": self.a.layout_episode,
            "instruction": self.bundle.files["scene"]["instruction"],
            "scene_config": self.SC["_source"],
            "test_kind": "open_place_close_flow_v1",
            "robot_task_success": False,
            "independent_task_success": False,
            "accepted": False,
            "seed": self.a.seed,
        }
        sources = [self.task_root / "native/tools/icl053_expert.py"] + list(
            Path(__file__).parent.glob("*.py")
        )
        self.report["collector_source_sha256"] = {
            str(path.relative_to(repository_root())): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources
        }
        self.report["input_config_sha256"] = hashlib.sha256(self.a.config.read_bytes()).hexdigest()
        for branch in ("objects", "hard_randomization"):
            self.check_assets(self.SC.get(branch, {}))
        for geometry in ("geometry_v1", "geometry_v2"):
            path = self.HERE / "out" / geometry / "geometry.json"
            if not path.is_file():
                raise FileNotFoundError(path)

    def check_assets(self, values):
        if isinstance(values, dict):
            for key, value in values.items():
                if key == "usd" and isinstance(value, str) and Path(value).is_absolute():
                    if not Path(value).is_file():
                        raise FileNotFoundError(value)
                self.check_assets(value)
        elif isinstance(values, list):
            for value in values:
                self.check_assets(value)

    def launch(self):
        if self.a.out.exists() and any(self.a.out.iterdir()):
            raise FileExistsError("Refusing to overwrite a nonempty episode: " + str(self.a.out))
        free = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(self.a.gpu),
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        if float(free.strip()) < self.bundle.files["motion"]["minimum_free_vram_mib"]:
            raise RuntimeError("Insufficient free GPU memory for this collector")
        if (self.a.out / "result.json").exists() or any(self.a.out.glob("*.parquet")):
            raise FileExistsError("Refusing to overwrite an existing episode")
        self.a.out.mkdir(parents=True, exist_ok=True)
        configuration.save_used(self.SC, self.a.out)
        temporary = self.a.out / "tmp"
        temporary.mkdir()
        os.environ["TMPDIR"] = str(temporary)
        import tempfile

        tempfile.tempdir = str(temporary)
        os.environ.setdefault("ROBODOJO_KIT_PORTABLE_ROOT", str(self.a.out / "kit"))
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        from core.common.official_launch import launch_official_app

        self.app = launch_official_app(
            self.runtime_root,
            self.a.gpu,
            isolate_cuda=True,
            graphics_gpu=self.a.graphics_gpu,
            extra_kit_args=f"--/log/file={self.a.out / 'kit.log'}",
        )

    @abstractmethod
    def run_expert(self):
        """Open, grasp, place and close using task-owned action phases."""

    @abstractmethod
    def evaluate(self):
        """Measure the final task outcome independently of file generation."""

    def run(self):
        self.prepare()
        if self.a.prepare_only:
            print(
                json.dumps(
                    {
                        "task": self.task_id,
                        "split": self.a.split,
                        "layout_episode": self.a.layout_episode,
                        "class": type(self).__name__,
                        "config": str(self.a.config),
                        "robot": self.ROB["type"],
                        "fps": self.CAM["fps"],
                        "ready": True,
                        "scope": "configuration and packaged asset preflight",
                    },
                    indent=2,
                )
            )
            return 0
        # launch() owns a new output directory; initialization errors still close
        # any writers created before the error and report a failing process code.
        self.launch()
        try:
            from tasks.ICL053_put_object_cabinet.native.tools.icl053_task_env import create_task

            self.native_env = create_task(self)
            self.initialize_scene()
            self.start_recording()
            self.create_planner()
            from .planning import CabinetCuroboBackend

            self.curobo_backend = CabinetCuroboBackend(self)
            self.report["planner_backend"] = "core.common.curobo_planning.CuroboPlanningBackend"
            self.native_env.run_expert()
            self.rc = 0 if self.native_env.evaluate() else 1
        except Exception:
            self.report["error"] = traceback.format_exc()
            print(self.report["error"], file=sys.stderr, flush=True)
            self.rc = 1
        finally:
            try:
                self.close_native_writers()
            except Exception:
                self.report["close_error"] = traceback.format_exc()
                self.rc = 1
            self.write_result()
        return self.rc

    def write_result(self):
        closed = not any(
            self.report.get(name)
            for name in ("camera_file_writer_errors", "trace_error", "close_error")
        )
        passed = (
            self.rc == 0
            and closed
            and self.report.get("independent_task_success") is True
            and self.report.get("camera_validation", {}).get("passed") is True
            and self.report.get("data_validation", {}).get("passed") is True
        )
        self.rc = 0 if passed else 1
        self.report.update(
            success=passed,
            accepted=passed,
            expert_data_eligible=passed,
            writers_closed=closed,
            exit_code=self.rc,
            failure_reasons=(
                [] if passed else [self.report.get("error", "Task or recording validation failed")]
            ),
        )
        (self.a.out / "result.json").write_text(json.dumps(self.report, indent=2) + "\n")
        (self.a.out / "writers_closed.json").write_text(
            json.dumps(
                {
                    "all_managed_writers_closed": closed,
                    "exit_code": self.rc,
                },
                indent=2,
            )
            + "\n"
        )


def parser():
    value = argparse.ArgumentParser(description="ICL053 X5 open, insert and close expert")
    value.add_argument("--gpu", "--render-gpu", type=int, default=0)
    value.add_argument("--out", "--output-dir", type=Path, required=True)
    value.add_argument("--run-isaac", action="store_true")
    value.add_argument("--split", choices=("clean", "hard"), default="clean")
    value.add_argument(
        "--layout-episode", type=int, default=0, help="Zero-based frozen layout slot, 0..74"
    )
    value.add_argument("--layout-file", type=Path)
    value.add_argument("--hard", action="store_true")
    value.add_argument("--hard-episode-index", type=int, default=0)
    value.add_argument("--hard-batch-seed", type=int, default=42)
    value.add_argument("--episode-id", type=int)
    value.add_argument("--seed", type=int, default=42)
    value.add_argument("--robodojo-root", type=Path)
    value.add_argument("--graphics-gpu", type=int)
    value.add_argument("--prepare-only", "--preflight", action="store_true")
    value.add_argument("--block-yaw-deg", type=float)
    value.add_argument("--place-local-y")
    value.add_argument("--task", choices=("T04",), default="T04")
    value.add_argument("--table-style")
    value.add_argument("--table-seed", type=int)
    value.add_argument("--cabinet-color")
    value.add_argument("--drawer", type=int, choices=(1, 2, 3))
    value.add_argument("--corridor-check", choices=("warn", "enforce"), default="warn")
    value.add_argument("--hard-proposal", type=Path)
    value.add_argument("--hard-case", type=int, default=1)
    value.add_argument("--motion-time-scale", type=float)
    value.add_argument("--motion-variant", type=int, choices=(0, 1, 2), default=0)
    configuration.add_config_args(value)
    return value


def cli(clean_type, hard_type, argv=None):
    value = parser()
    args = value.parse_args(argv)
    if args.hard:
        args.split = "hard"
        args.layout_episode = args.hard_episode_index
    if args.layout_file is not None:
        args.config = args.layout_file
        import re

        match = re.fullmatch(r"episode_(\d{3})", args.layout_file.stem)
        if match:
            slot = int(match.group(1))
            if args.hard and slot != args.hard_episode_index:
                value.error("Hard layout file and episode index disagree")
            args.layout_episode = slot
    if not 0 <= args.layout_episode < 75 or args.gpu < 0:
        value.error("layout-episode must be 0..74 and gpu must be nonnegative")
    if args.robodojo_root:
        os.environ["ROBODOJO_ROOT"] = str(args.robodojo_root.resolve())
    configure("ICL053_put_object_cabinet")
    sys.path.insert(0, os.environ["ROBODOJO_ROOT"])
    task = repository_root() / "src/tasks/ICL053_put_object_cabinet"
    if args.config is None:
        args.config = (
            task / "assets/layouts" / args.split / f"episode_{args.layout_episode:03d}.yml"
        )
    if args.episode_id is None:
        args.episode_id = args.layout_episode + (args.split == "clean")
    kind = hard_type if args.split == "hard" else clean_type
    episode = kind(args, value)
    result = episode.run()
    if episode.app is not None:
        # The isolated native workers use the source collector's fast exit
        # after every managed writer has closed and the result is durable.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(result)
    return result
