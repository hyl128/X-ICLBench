"""Shared Hard-75 batch planning & validation adapter for ICL044 / ICL051 / ICL055.

Strictly reuses read-only upstream shared_runtime policies:
  - 75 slots: train 0..49 (50 eps) / eval 50..74 (25 eps)
  - 6 table styles (direct material color/weave, no tablecloth USD)
  - RGB lighting quotas: 37 native + 13 red + 13 green + 12 blue
  - Unified distractor catalog (80 assets), 15 per task split pool, 9..11 per episode
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from shared_runtime.clutter_selection import (
    CURATED_CATALOG,
    build_task_clutter_pool,
    clutter_config_for_episode,
    episode_split,
)
from shared_runtime.hard_lighting import (
    build_hard_lighting_schedule,
    hard_lighting_assignment,
)


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def ensure_clutter_pool(
    pool_path: Path,
    task_id: str,
    *,
    train_ids: list[str] | None = None,
    eval_ids: list[str] | None = None,
    exclude_ids: tuple[str, ...] = (),
    pool_size: int = 15,
    seed: int = 0,
    overwrite: bool = False,
) -> dict:
    pool_path = Path(pool_path)
    if pool_path.is_file() and not overwrite:
        return json.loads(pool_path.read_text())
    pool = build_task_clutter_pool(
        task_id,
        train_ids=train_ids,
        eval_ids=eval_ids,
        exclude_ids=exclude_ids,
        pool_size=pool_size,
        seed=seed,
        catalog_path=CURATED_CATALOG,
    )
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    pool_path.write_text(json.dumps(pool, indent=2) + "\n")
    return pool


def build_hard_batch_plan(
    task_id: str,
    batch_seed: int,
    layout_seed: int,
    clutter_pool_path: Path,
    *,
    episode_index: int = 0,
    count: int | None = None,
) -> dict:
    total = 75
    if count is None:
        count = total - episode_index
    if not (0 <= episode_index < total) or not (1 <= count <= total - episode_index):
        raise ValueError(f"Invalid slot range: start={episode_index}, count={count}")
    slots = list(range(episode_index, episode_index + count))
    lighting = build_hard_lighting_schedule(batch_seed)
    pool = json.loads(Path(clutter_pool_path).read_text())
    split_counts = dict(Counter(episode_split(s) for s in slots))
    expected_lighting = dict(
        Counter(lighting["assignments"][s]["color_name"] for s in slots)
    )
    plan = {
        "schema_version": 1,
        "task_id": task_id,
        "batch_seed": int(batch_seed),
        "layout_seed": int(layout_seed),
        "requested_slots": slots,
        "split_counts": split_counts,
        "expected_lighting_counts": expected_lighting,
        "lighting": lighting,
        "clutter_pool": pool,
        "train_config": asdict(clutter_config_for_episode(clutter_pool_path, 0, catalog_path=os.environ.get("ROBODOJO_CLUTTER_CATALOG", str(Path(__file__).resolve().parents[4] / "assets/shared/distractors/unified/catalog.json")), max_placement_attempts=2000)),
        "eval_config": asdict(clutter_config_for_episode(clutter_pool_path, 50, catalog_path=os.environ.get("ROBODOJO_CLUTTER_CATALOG", str(Path(__file__).resolve().parents[4] / "assets/shared/distractors/unified/catalog.json")), max_placement_attempts=2000)),
    }
    plan["plan_sha256"] = _digest(plan)
    return plan


def prepare_hard_batch(
    output_dir: Path,
    task_id: str,
    batch_seed: int,
    layout_seed: int,
    clutter_pool_path: Path,
    *,
    episode_index: int = 0,
    count: int | None = None,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen_pool = output_dir / "clutter_pool.json"
    pool_text = Path(clutter_pool_path).read_text()
    if frozen_pool.exists():
        if frozen_pool.read_text() != pool_text:
            raise ValueError("Frozen clutter_pool.json differs in output_dir")
    else:
        frozen_pool.write_text(pool_text)
    plan = build_hard_batch_plan(
        task_id,
        batch_seed,
        layout_seed,
        frozen_pool,
        episode_index=episode_index,
        count=count,
    )
    plan_path = output_dir / "hard_batch_plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != json.loads(json.dumps(plan)):
            raise ValueError("Frozen hard_batch_plan.json differs; use a new batch dir")
    else:
        plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def episode_hard_spec(clutter_pool_path: Path, slot: int, batch_seed: int) -> dict:
    return {
        "slot": slot,
        "split": episode_split(slot),
        "lighting": hard_lighting_assignment(slot, batch_seed),
        "config": clutter_config_for_episode(clutter_pool_path, slot, catalog_path=os.environ.get("ROBODOJO_CLUTTER_CATALOG", str(Path(__file__).resolve().parents[4] / "assets/shared/distractors/unified/catalog.json")), max_placement_attempts=2000),
    }
