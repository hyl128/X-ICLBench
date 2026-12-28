#!/usr/bin/env python3
"""Create a non-destructive hardlink delivery view matching the unified episode_XXX schema."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

CORE_FILES = [
    "result.json",
    "layout.json",
    "trajectory.jsonl",
    "joint.parquet",
    "ee_pose.parquet",
    "ee_delta.parquet",
    "video.mp4",
    "video_left_wrist.mp4",
    "video_right_wrist.mp4",
    "video_left_front.mp4",
    "video_right_front.mp4",
    "video_frames.jsonl",
    "depth.parquet",
]

HARD_META_FILES = [
    "hard_scene.json",
    "hard_scene_overrides.usda",
    "distractor_catalog.json",
]


def _link_file(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _hard_extra_refs(ep_dir: Path) -> list[str]:
    refs: list[str] = []
    hs_path = ep_dir / "hard_scene.json"
    if hs_path.is_file():
        hs = json.loads(hs_path.read_text())
        tex = (hs.get("table") or {}).get("texture_file")
        if isinstance(tex, str) and tex and (ep_dir / tex).is_file():
            refs.append(tex)
    usda_path = ep_dir / "hard_scene_overrides.usda"
    if usda_path.is_file():
        text = usda_path.read_text(errors="ignore")
        for m in re.findall(r"@([^@]+)@", text):
            p = Path(m)
            cand = p if p.is_absolute() else (ep_dir / p)
            try:
                rel = cand.resolve().relative_to(ep_dir.resolve())
                if cand.is_file() and str(rel) not in refs and str(rel) not in HARD_META_FILES:
                    refs.append(str(rel))
            except ValueError:
                pass
    return sorted(set(refs))


def build_view(src_dir: Path, dst_dir: Path, *, hard: bool) -> dict:
    ep_dirs = sorted(d for d in src_dir.glob("episode_*") if d.is_dir())
    dst_dir.mkdir(parents=True, exist_ok=True)
    summary = {"src": str(src_dir), "dst": str(dst_dir), "hard": hard, "episodes": 0, "missing": {}}
    for ep in ep_dirs:
        out_ep = dst_dir / ep.name
        out_ep.mkdir(parents=True, exist_ok=True)
        # Remove stale files in delivery view not in expected list
        required = list(CORE_FILES)
        if hard:
            required.extend(HARD_META_FILES)
            required.extend(_hard_extra_refs(ep))
        missing = [f for f in required if not (ep / f).is_file()]
        if missing:
            summary["missing"][ep.name] = missing
        for existing in list(out_ep.iterdir()):
            if existing.name not in required:
                if existing.is_dir():
                    shutil.rmtree(existing)
                else:
                    existing.unlink()
        for f in required:
            src_f = ep / f
            if src_f.is_file():
                dst_f = out_ep / f
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                _link_file(src_f, dst_f)
        summary["episodes"] += 1
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--hard", action="store_true")
    args = p.parse_args()
    res = build_view(args.src.resolve(), args.dst.resolve(), hard=args.hard)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if res["missing"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
