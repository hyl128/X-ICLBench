"""Public task entry and task contract for ICL017."""
from pathlib import Path
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'src/collection_pipeline').is_dir())
sys.path.insert(0, str(ROOT / 'src'))
from core.task_env import TaskEnv
from collection_pipeline.launcher import main as _collect


class Task(TaskEnv):
    task_name = 'ICL017_clamp_pick_place'

    def plan_trajectory(self, **kwargs):
        return {'task': self.task_name, 'mode': self.mode, 'parameters': kwargs}

    def evaluate(self, result=None, **_):
        return bool(isinstance(result, dict) and result.get('success') is True)


def collect(argv=None):
    return _collect(argv, task=Task.task_name)


if __name__ == '__main__':
    raise SystemExit(collect())
