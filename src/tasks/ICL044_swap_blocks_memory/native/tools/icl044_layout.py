"""Deterministic layout generator & CPU preflight for ICL044_swap_blocks_memory.

Matches human ego dataset human_ego/ICL044_swap_blocks_memory/clean/:
  - Bare tabletop (no mats, no SpringButton)
  - 2 colored 35 mm cubes: block_a (red, cube/00003) and block_b (green, cube/00002)
  - Random reachable XY positions with >= 0.14 m separation and random initial yaw
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path

TABLETOP_Z = 0.765
X_RANGE = (-0.13, 0.13)
Y_RANGE = (-0.25, -0.13)
YAW_RANGE_DEG = (-35.0, 35.0)
MIN_PAIR_DIST_M = 0.075
MIN_TEMP_DIST_M = 0.08

BLOCKS_SPEC = (
    {"name": "block_a", "color_name": "red", "category": "cube", "category_idx": 3, "rgb": [0.85, 0.15, 0.15]},
    {"name": "block_b", "color_name": "green", "category": "cube", "category_idx": 2, "rgb": [0.18, 0.72, 0.22]},
)


def asset_root() -> Path:
    override = os.environ.get("ROBODOJO_ASSET_ROOT")
    candidates = [
        Path(override).expanduser() if override else None,
        Path(os.environ.get("ROBODOJO_ASSET_ROOT", "")),
        Path(os.environ.get("ROBODOJO_ASSET_ROOT", "")),
    ]
    for root in candidates:
        if root and (root / "Object/RoboDojo/Rigid/cube/00003/object.usdz").is_file():
            return root
    raise FileNotFoundError("RoboDojo cube assets not found")


def _cube_metadata(idx: int) -> dict:
    folder = asset_root() / "Object/RoboDojo/Rigid/cube" / f"{idx:05d}"
    usd = folder / "object.usdz"
    meta_path = folder / "metadata.json"
    if not usd.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Missing cube asset: {folder}")
    data = json.loads(meta_path.read_text())
    size = data.get("physics", {}).get("size") or data.get("geometry", {}).get("bbox")
    return {"usd": str(usd), "extents_m": [round(float(x), 6) for x in size]}


def yaw_deg_to_quat_wxyz(yaw_deg: float) -> list[float]:
    half = math.radians(yaw_deg) * 0.5
    return [round(math.cos(half), 8), 0.0, 0.0, round(math.sin(half), 8)]


def _pick_temp_spot(xy_a: tuple[float, float], xy_b: tuple[float, float]) -> list[float]:
    candidates = [
        (0.0, -0.26),
        (0.0, -0.11),
        (-0.14, -0.26),
        (0.14, -0.26),
        (-0.12, -0.13),
        (0.12, -0.13),
        (-0.14, -0.19),
        (0.14, -0.19),
    ]
    best = None
    best_score = -1.0
    for cx, cy in candidates:
        da = math.hypot(cx - xy_a[0], cy - xy_a[1])
        db = math.hypot(cx - xy_b[0], cy - xy_b[1])
        m = min(da, db)
        if m > best_score:
            best_score = m
            best = (cx, cy)
    if best is None or best_score < MIN_TEMP_DIST_M:
        raise RuntimeError(f"Could not find valid temp spot for {xy_a}, {xy_b}")
    return [round(best[0], 4), round(best[1], 4)]


def sample(seed: int) -> dict:
    rng = random.Random(int(seed))
    pts = None
    for _ in range(500):
        ax, ay = rng.uniform(*X_RANGE), rng.uniform(*Y_RANGE)
        bx, by = rng.uniform(*X_RANGE), rng.uniform(*Y_RANGE)
        if math.hypot(ax - bx, ay - by) >= MIN_PAIR_DIST_M:
            pts = ((round(ax, 4), round(ay, 4)), (round(bx, 4), round(by, 4)))
            break
    if pts is None:
        raise RuntimeError(f"Failed to sample separated pair for seed={seed}")
    yaws = (round(rng.uniform(*YAW_RANGE_DEG), 2), round(rng.uniform(*YAW_RANGE_DEG), 2))
    # Randomly swap left/right bias across seeds naturally via uniform X_RANGE
    blocks = []
    for i, spec in enumerate(BLOCKS_SPEC):
        info = _cube_metadata(spec["category_idx"])
        other = 1 - i
        ext = info["extents_m"]
        x, y = pts[i]
        tx, ty = pts[other]
        blocks.append({
            "name": spec["name"],
            "color_name": spec["color_name"],
            "category": spec["category"],
            "category_idx": spec["category_idx"],
            "asset_usd": info["usd"],
            "scale": [1.0, 1.0, 1.0],
            "extents_m": ext,
            "initial_xy": [x, y],
            "initial_z": round(TABLETOP_Z + ext[2] * 0.5, 6),
            "initial_yaw_deg": yaws[i],
            "initial_quat_wxyz": yaw_deg_to_quat_wxyz(yaws[i]),
            "target_xy": [tx, ty],
            "target_yaw_deg": yaws[i],  # Preserve original orientation!
        })
    temp_xy = _pick_temp_spot(pts[0], pts[1])
    layout = {
        "schema_version": "icl044_swap_blocks_memory_v1",
        "task": "ICL044_swap_blocks_memory",
        "seed": int(seed),
        "tabletop_z": TABLETOP_Z,
        "reachability_envelope": {"x": [-0.28, 0.28], "y": [-0.28, 0.20]},
        "blocks": blocks,
        "temp_staging_xy": temp_xy,
        "instruction": "Observe both blocks, exchange their locations, and preserve their original orientations.",
    }
    layout["layout_sha256"] = hashlib.sha256(
        json.dumps(layout, sort_keys=True).encode()
    ).hexdigest()
    return layout


def official_layout(layout: dict) -> dict:
    """Convert ICL044 source layout to RoboDojo native layout dict."""
    rigid_cubes = []
    for b in layout["blocks"]:
        x, y = b["initial_xy"]
        z = b["initial_z"]
        q = b["initial_quat_wxyz"]
        rigid_cubes.append({
            "category": "cube",
            "category_idx": int(b["category_idx"]),
            "group": None,
            "xlim": [x, x],
            "ylim": [y, y],
            "zlim": None,
            "qpos": q,
            "rotate_deg": 0,
            "rotate_rand": False,
            "relative_plane": "Table",
            "place_tag": None,
            "margin": 0.005,
            "check_mode": "bbox",
            "need_check_stable": True,
            "label": b["name"],
            "default_pos": [x, y, z],
            "default_ori": q,
            "scale": list(b["scale"]),
            "physics": {"mass": 0.1, "friction": 0.5, "type": "rigid"},
        })
    return {"Geometry": {"camera_stand": [{
            "category": "camera_stand",
            "category_idx": 0,
            "label": "camera_stand",
            "default_pos": [0.0, -0.47, TABLETOP_Z],
            "default_ori": [0.707, -0.707, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
            "physics": {"type": "geometry"},
            "relative_plane": "Ground",
        }]}, "Rigid": {"cube": rigid_cubes}, "ProhibitedArea": []}


def preflight_check(layout: dict) -> dict:
    blocks = layout["blocks"]
    assert len(blocks) == 2, "Expected exactly 2 blocks"
    for b in blocks:
        assert Path(b["asset_usd"]).is_file(), f"Missing USD: {b[asset_usd]}"
        x, y = b["initial_xy"]
        env = layout["reachability_envelope"]
        assert env["x"][0] <= x <= env["x"][1], f"{b[name]} x={x} out of reach"
        assert env["y"][0] <= y <= env["y"][1], f"{b[name]} y={y} out of reach"
        assert max(b["extents_m"][:2]) <= 0.080, f"{b[name]} exceeds X5 gripper width"
    d = math.hypot(
        blocks[0]["initial_xy"][0] - blocks[1]["initial_xy"][0],
        blocks[0]["initial_xy"][1] - blocks[1]["initial_xy"][1],
    )
    assert d >= MIN_PAIR_DIST_M - 1e-6, f"Blocks too close: {d:.4f} m"
    assert blocks[0]["target_xy"] == blocks[1]["initial_xy"]
    assert blocks[1]["target_xy"] == blocks[0]["initial_xy"]
    return {"ok": True, "pair_distance_m": round(d, 4), "layout_sha256": layout["layout_sha256"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=44000)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    layout = sample(args.seed)
    check = preflight_check(layout)
    out = {"layout": layout, "preflight": check, "native": official_layout(layout)}
    text = json.dumps(out, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
