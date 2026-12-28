"""Public task entry and task contract for ICL034_organize_box_compartments."""
from pathlib import Path
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'src/collection_pipeline').is_dir())
sys.path.insert(0, str(ROOT / 'src'))
from core.task_env import TaskEnv
from collection_tools.collect import main as _collect


class Task(TaskEnv):
    """Task-owned action and success interface used by the shared pipeline."""

    task_name = 'ICL034_organize_box_compartments'

    def plan_trajectory(self, **kwargs):
        # The native collector supplies the simulator-specific trajectory.
        return {'task': self.task_name, 'mode': self.mode, 'parameters': kwargs}

    def evaluate(self, result=None, **_):
        return bool(isinstance(result, dict) and result.get('success') is True)


def collect(argv=None):
    return _collect(argv)


if __name__ == '__main__':
    raise SystemExit(collect())
