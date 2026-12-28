"""Deterministic layout generator & CPU preflight for ICL055_play_stacking_toy.

Uses custom 5-column multi-peg Montessori USDs (1/2/3/4/5 pegs) in assets/usd/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from tools.build_montessori_assets import (
    BASE_H,
    BASE_L,
    BASE_W,
    COLUMN_XS,
    PEG_HEIGHT_ABOVE,
    PIECE_SPECS,
    PIECE_THICKNESS,
    SHAPE_ORDER,
)

TABLETOP_Z = 0.765
TASK_ROOT = Path(__file__).resolve().parents[1]
USD_DIR = TASK_ROOT / "assets" / "usd"

BASE_X_RANGE = (-0.025, 0.025)
BASE_Y_RANGE = (-0.175, -0.135)
BASE_YAW_RANGE_DEG = (-12.0, 12.0)

PIECE_X_RANGE = (-0.23, 0.23)
PIECE_Y_RANGE = (-0.26, -0.04)
PIECE_YAW_RANGE_DEG = (-35.0, 35.0)
MIN_PIECE_SEP_M = 0.072


def yaw_deg_to_quat_wxyz(yaw_deg: float) -> list[float]:
    half = math.radians(yaw_deg) * 0.5
    return [round(math.cos(half), 8), 0.0, 0.0, round(math.sin(half), 8)]


def _point_clear_of_base(px: float, py: float, bx: float, by: float, base_yaw_deg: float, pad: float = 0.045) -> bool:
    rad = math.radians(-base_yaw_deg)
    dx, dy = px - bx, py - by
    lx = math.cos(rad) * dx - math.sin(rad) * dy
    ly = math.sin(rad) * dx + math.cos(rad) * dy
    return abs(lx) > (BASE_L * 0.5 + pad) or abs(ly) > (BASE_W * 0.5 + pad)


def sample(seed: int) -> dict:
    manifest = json.loads((USD_DIR / "montessori_manifest.json").read_text())
    rng = random.Random(int(seed))
    bx = round(rng.uniform(*BASE_X_RANGE), 4)
    by = round(rng.uniform(*BASE_Y_RANGE), 4)
    byaw = round(rng.uniform(*BASE_YAW_RANGE_DEG), 2)
    brad = math.radians(byaw)

    placed_xy: list[tuple[float, float]] = []
    pieces = []
    for idx, shape in enumerate(SHAPE_ORDER):
        xy = None
        for _ in range(800):
            if shape in ("circle", "rect"):
                px = round(rng.uniform(-0.23, 0.06), 4)
            elif shape in ("square", "pentagon"):
                px = round(rng.uniform(-0.06, 0.23), 4)
            else:
                px = round(rng.uniform(-0.20, 0.20), 4)
            py = round(rng.uniform(*PIECE_Y_RANGE), 4)
            if not _point_clear_of_base(px, py, bx, by, byaw, pad=0.048):
                continue
            # Avoid center-back vertical-grasp dead zone (|x|<0.11 & y>-0.10)
            if abs(px) < 0.11 and py > -0.10:
                continue
            # Keep each piece inside its target column's arm reach
            if py > -0.07:
                continue
            if any(math.hypot(px - ox, py - oy) < MIN_PIECE_SEP_M for ox, oy in placed_xy):
                continue
            xy = (px, py)
            break
        if xy is None:
            raise RuntimeError(f"Failed to sample collision-free pose for {shape} (seed={seed})")
        placed_xy.append(xy)
        pyaw = round(rng.uniform(*PIECE_YAW_RANGE_DEG), 2)
        cx = COLUMN_XS[idx]
        tx = round(bx + math.cos(brad) * cx, 5)
        ty = round(by + math.sin(brad) * cx, 5)
        pinfo = manifest["pieces"][shape]
        pieces.append({
            "name": f"piece_{shape}",
            "shape": shape,
            "col_idx": idx,
            "num_holes": pinfo["num_holes"],
            "symmetry_deg": PIECE_SPECS[shape]["symmetry_deg"],
            "asset_usd": pinfo["usd"],
            "extents_m": pinfo["extents_m"],
            "initial_xy": [xy[0], xy[1]],
            "initial_z": round(TABLETOP_Z + PIECE_THICKNESS * 0.5, 6),
            "initial_yaw_deg": pyaw,
            "initial_quat_wxyz": yaw_deg_to_quat_wxyz(pyaw),
            "target_xy": [tx, ty],
            "target_z": round(TABLETOP_Z + BASE_H + PIECE_THICKNESS * 0.5, 6),
            "target_yaw_deg": byaw,
        })

    layout = {
        "schema_version": "icl055_montessori_5col_v1",
        "task": "ICL055_play_stacking_toy",
        "seed": int(seed),
        "tabletop_z": TABLETOP_Z,
        "base": {
            "name": "montessori_base",
            "asset_usd": manifest["base"]["usd"],
            "extents_m": manifest["base"]["extents_m"],
            "slab_height_m": BASE_H,
            "peg_top_z_world": round(TABLETOP_Z + BASE_H + PEG_HEIGHT_ABOVE, 6),
            "initial_xy": [bx, by],
            "initial_z": TABLETOP_Z,
            "initial_yaw_deg": byaw,
            "initial_quat_wxyz": yaw_deg_to_quat_wxyz(byaw),
        },
        "pieces": pieces,
        "reachability_envelope": {"x": [-0.28, 0.28], "y": [-0.28, 0.20]},
        "instruction": "Place each stacking toy piece onto the matching pillar in the correct order until the toy stack is complete.",
    }
    layout["layout_sha256"] = hashlib.sha256(
        json.dumps(layout, sort_keys=True).encode()
    ).hexdigest()
    return layout


def local_asset_map(layout: dict) -> dict[str, str]:
    mapping = {layout["base"]["name"]: layout["base"]["asset_usd"]}
    for p in layout["pieces"]:
        mapping[p["name"]] = p["asset_usd"]
    return mapping


def official_layout(layout: dict) -> dict:
    """Build RoboDojo native layout using placeholder categories redirected by local_asset_loading."""
    b = layout["base"]
    bx, by = b["initial_xy"]
    bz = b["initial_z"]
    bq = b["initial_quat_wxyz"]
    geom = {
        "stack_base": [{
            "category": "stack_base",
            "category_idx": 0,
            "group": None,
            "xlim": [bx, bx],
            "ylim": [by, by],
            "zlim": None,
            "qpos": bq,
            "rotate_deg": 0,
            "rotate_rand": False,
            "relative_plane": "Table",
            "place_tag": None,
            "margin": 0.005,
            "check_mode": "bbox",
            "need_check_stable": True,
            "label": b["name"],
            "default_pos": [bx, by, bz],
            "default_ori": bq,
            "scale": [1.0, 1.0, 1.0],
        }]
    }
    rigid_blocks = []
    for i, p in enumerate(layout["pieces"]):
        px, py = p["initial_xy"]
        pz = p["initial_z"]
        pq = p["initial_quat_wxyz"]
        rigid_blocks.append({
            "category": "stackingblocks",
            "category_idx": i % 4,
            "group": None,
            "xlim": [px, px],
            "ylim": [py, py],
            "zlim": None,
            "qpos": pq,
            "rotate_deg": 0,
            "rotate_rand": False,
            "relative_plane": "Table",
            "place_tag": None,
            "margin": 0.005,
            "check_mode": "bbox",
            "need_check_stable": True,
            "label": p["name"],
            "default_pos": [px, py, pz],
            "default_ori": pq,
            "scale": [1.0, 1.0, 1.0],
            "physics": {"mass": 0.045, "friction": 0.30, "type": "rigid"},
        })
    geom["camera_stand"] = [{
            "category": "camera_stand",
            "category_idx": 0,
            "label": "camera_stand",
            "default_pos": [0.0, -0.47, TABLETOP_Z],
            "default_ori": [0.707, -0.707, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
            "physics": {"type": "geometry"},
            "relative_plane": "Ground",
        }]
    return {"Geometry": geom, "Rigid": {"stackingblocks": rigid_blocks}, "ProhibitedArea": []}


def preflight_check(layout: dict) -> dict:
    b = layout["base"]
    assert Path(b["asset_usd"]).is_file(), f"Missing base USD: {b['asset_usd']}"
    env = layout["reachability_envelope"]
    for p in layout["pieces"]:
        assert Path(p["asset_usd"]).is_file(), f"Missing piece USD: {p['asset_usd']}"
        for label, xy in (("init", p["initial_xy"]), ("target", p["target_xy"])):
            assert env["x"][0] <= xy[0] <= env["x"][1], f"{p['name']} {label} x={xy[0]} out of reach"
            assert env["y"][0] <= xy[1] <= env["y"][1], f"{p['name']} {label} y={xy[1]} out of reach"
        assert min(p["extents_m"][:2]) <= 0.060, f"{p['name']} too wide for X5"
        assert p["extents_m"][2] >= 0.010, f"{p['name']} too thin for X5"
    return {"ok": True, "piece_count": len(layout["pieces"]), "layout_sha256": layout["layout_sha256"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=55000)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    lay = sample(a.seed)
    chk = preflight_check(lay)
    out = {"layout": lay, "preflight": chk, "native": official_layout(lay)}
    txt = json.dumps(out, indent=2) + "\n"
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(txt)
    else:
        print(txt)


if __name__ == "__main__":
    main()
