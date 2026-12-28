"""Shared task environment contract from the X-ICLBench collection architecture.

Task implementations own action order and success checks.  This class owns the
lifecycle hooks shared by the collection launcher, simulation, and recorder.
The default hooks are deliberately lightweight so configuration and dry-run
checks work without importing a simulator.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any


class TaskEnv:
    """Base lifecycle for a task-specific simulation environment."""

    def __init__(self, *, task_root: str | Path | None = None, mode: str = 'clean', **_: Any):
        self.task_root = Path(task_root).resolve() if task_root else None
        if mode not in {'clean', 'hard'}:
            raise ValueError(f'Unsupported collection mode: {mode}')
        self.mode = mode
        self.session_open = False

    def configure_variant(self, mode: str | None = None, **_: Any) -> dict[str, Any]:
        if mode is not None:
            if mode not in {'clean', 'hard'}:
                raise ValueError(f'Unsupported collection mode: {mode}')
            self.mode = mode
        return {'mode': self.mode}

    def load_assets(self, **_: Any) -> None:
        return None

    def create_environment(self, **_: Any) -> None:
        self.session_open = True

    def initialize_session(self, **kwargs: Any) -> None:
        self.configure_variant(kwargs.pop('mode', None))
        self.load_assets(**kwargs)
        self.create_environment(**kwargs)

    def plan_trajectory(self, **_: Any) -> Any:
        raise NotImplementedError('The task class must provide plan_trajectory')

    def run_expert(self, **_: Any) -> Any:
        return self.plan_trajectory()

    def record_data(self, **_: Any) -> None:
        return None

    def evaluate(self, **_: Any) -> bool:
        raise NotImplementedError('The task class must provide evaluate')

    def finish_episode(self, **_: Any) -> None:
        return None

    def close_session(self) -> None:
        self.session_open = False

    def close(self) -> None:
        self.close_session()
