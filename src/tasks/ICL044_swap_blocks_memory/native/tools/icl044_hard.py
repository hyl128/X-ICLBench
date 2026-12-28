"""Hard-75 batch plan preparation CLI for ICL044_swap_blocks_memory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.hard_adapter import prepare_hard_batch

TASK_ID = "ICL044_swap_blocks_memory"
DEFAULT_POOL = Path(__file__).resolve().parents[1] / "assets" / "hard_clutter_pool.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--batch-seed", "--hard-batch-seed", dest="batch_seed", type=int, default=44000)
    p.add_argument("--seed", type=int, default=44000)
    p.add_argument("--hard-episode-index", type=int, default=0)
    p.add_argument("--count", type=int, default=75)
    p.add_argument("--clutter-pool", type=Path, default=DEFAULT_POOL)
    a = p.parse_args()
    plan = prepare_hard_batch(
        a.output_dir,
        TASK_ID,
        a.batch_seed,
        a.seed,
        a.clutter_pool,
        episode_index=a.hard_episode_index,
        count=a.count,
    )
    print(json.dumps({
        "task_id": TASK_ID,
        "output_dir": str(a.output_dir),
        "split_counts": plan["split_counts"],
        "lighting_counts": plan["expected_lighting_counts"],
        "plan_sha256": plan["plan_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
