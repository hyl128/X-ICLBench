"""Unified read-only batch validator & DATASET_INDEX generator for ICL044 / ICL051 / ICL055."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from common.twin_runtime import validate_episode_modalities
from shared_runtime.clutter_selection import episode_split


def validate_batch(batch_dir: Path, *, hard: bool = False, expected_count: int | None = None) -> dict:
    batch_dir = Path(batch_dir).resolve()
    br = json.loads((batch_dir / "batch_result.json").read_text())
    accepted = br.get("accepted", [])
    checked = []
    lighting_counts: Counter = Counter()
    split_counts: Counter = Counter()
    errors = []

    for entry in accepted:
        ep_dir = Path(entry["directory"])
        try:
            res = json.loads((ep_dir / "result.json").read_text())
            if not res.get("success"):
                raise ValueError(f"success is False: {res.get('failure_reasons')}")
            mod = validate_episode_modalities(ep_dir, res)
            rec = {
                "directory": str(ep_dir),
                "seed": res["seed"],
                "slot": entry.get("slot"),
                "frames": mod["frames"],
                "success": True,
            }
            if hard:
                hs = json.loads((ep_dir / "hard_scene.json").read_text())
                if hs.get("status") != "applied":
                    raise ValueError(f"hard_scene status={hs.get('status')}")
                color = hs["lighting_generalization"]["color_name"]
                slot = int(entry["slot"])
                sp = episode_split(slot)
                lighting_counts[color] += 1
                split_counts[sp] += 1
                rec.update(lighting_color=color, dataset_split=sp)
            checked.append(rec)
        except Exception as exc:
            errors.append({"directory": str(ep_dir), "error": str(exc)})

    quota_ok = True
    if hard and expected_count == 75:
        if dict(split_counts) != {"train": 50, "eval": 25}:
            quota_ok = False
            errors.append({"quota": "split_counts", "actual": dict(split_counts)})
        if dict(lighting_counts) != {"native": 37, "red": 13, "green": 13, "blue": 12}:
            quota_ok = False
            errors.append({"quota": "lighting_counts", "actual": dict(lighting_counts)})

    count_ok = expected_count is None or len(checked) == expected_count
    ok = len(errors) == 0 and count_ok and quota_ok

    summary = {
        "batch_dir": str(batch_dir),
        "task": br.get("task"),
        "hard": hard,
        "valid_episodes": len(checked),
        "expected_count": expected_count,
        "split_counts": dict(split_counts),
        "lighting_counts": dict(lighting_counts),
        "ok": ok,
        "errors": errors,
    }
    (batch_dir / "BATCH_VALIDATION.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (batch_dir / "DATASET_INDEX.jsonl").open("w") as f:
        for rec in checked:
            f.write(json.dumps(rec) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch_dir", type=Path)
    p.add_argument("--hard", action="store_true")
    p.add_argument("--expected-count", type=int, default=None)
    a = p.parse_args()
    out = validate_batch(a.batch_dir, hard=a.hard, expected_count=a.expected_count)
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
