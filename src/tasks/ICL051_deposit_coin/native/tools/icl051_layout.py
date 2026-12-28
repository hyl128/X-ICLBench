"""Deterministic layout generator & CPU preflight for ICL051_deposit_coin.

Directly reuses 100%-matching RoboDojo native assets:
  - Geometry/piggy_bank/00000
  - Geometry/vertical_coin_stand/00000
  - Rigid/coin/00000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

TABLETOP_Z = 0.765
STAND_HALF_H = 0.0086
COIN_RADIUS = 0.01425
# Piggy bank local functional coordinates (verified from metadata.json & USD mesh)
PIGGY_SLOT_LOCAL = [0.0, -0.004, 0.1112]
PIGGY_BOTTOM_LOCAL = [0.0, -0.009, 0.008]
PIGGY_CENTER_LOCAL = [0.0, -0.0094, 0.0575]
MIN_STAND_BANK_DIST_M = 0.17


def asset_root() -> Path:
    override = os.environ.get("ROBODOJO_ASSET_ROOT")
    for cand in (
        Path(override).expanduser() if override else None,
        Path(os.environ.get("ROBODOJO_ASSET_ROOT", "")),
        Path(os.environ.get("ROBODOJO_ASSET_ROOT", "")),
    ):
        if cand and (cand / "Object/RoboDojo/Geometry/piggy_bank/00000/object.usdz").is_file():
            return cand
    raise FileNotFoundError("RoboDojo deposit_coin assets not found")


def yaw_deg_to_quat_wxyz(yaw_deg: float) -> list[float]:
    half = math.radians(yaw_deg) * 0.5
    return [round(math.cos(half), 8), 0.0, 0.0, round(math.sin(half), 8)]


def upright_coin_quat_wxyz(stand_yaw_deg: float) -> list[float]:
    """Stand the flat-XY coin upright inside vertical_coin_stand's local X-aligned groove."""
    # R_z(stand_yaw) * R_x(90 deg): local X -> stand X, local Y -> +Z (up), local Z -> -stand Y
    r = Rotation.from_euler("z", stand_yaw_deg, degrees=True) * Rotation.from_euler("x", 90.0, degrees=True)
    qx, qy, qz, qw = r.as_quat()
    return [round(float(qw), 8), round(float(qx), 8), round(float(qy), 8), round(float(qz), 8)]


def sample(seed: int) -> dict:
    root = asset_root() / "Object/RoboDojo"
    rng = random.Random(int(seed))

    # Mirror left/right naturally while keeping stand + bank comfortably reachable by a single arm
    bank_on_right = rng.random() < 0.70  # slightly favor right side like human ego, also cover left
    pts = None
    for _ in range(500):
        if bank_on_right:
            bx = round(rng.uniform(0.10, 0.22), 4)
            sx = round(rng.uniform(-0.08, 0.02), 4)
        else:
            bx = round(rng.uniform(-0.22, -0.10), 4)
            sx = round(rng.uniform(-0.02, 0.08), 4)
        by = round(rng.uniform(-0.20, -0.11), 4)
        sy = round(rng.uniform(-0.24, -0.13), 4)
        if math.hypot(bx - sx, by - sy) >= MIN_STAND_BANK_DIST_M:
            pts = ((bx, by), (sx, sy))
            break
    if pts is None:
        raise RuntimeError(f"Failed to sample stand/bank pair for seed={seed}")

    (bx, by), (sx, sy) = pts
    bank_yaw = round(rng.uniform(-20.0, 20.0), 2)
    stand_yaw = round(rng.uniform(-30.0, 30.0), 2)

    brad = math.radians(bank_yaw)
    c, s = math.cos(brad), math.sin(brad)
    slot_world = [
        round(bx + c * PIGGY_SLOT_LOCAL[0] - s * PIGGY_SLOT_LOCAL[1], 5),
        round(by + s * PIGGY_SLOT_LOCAL[0] + c * PIGGY_SLOT_LOCAL[1], 5),
        round(TABLETOP_Z + PIGGY_SLOT_LOCAL[2], 5),
    ]
    coin_z = round(TABLETOP_Z + STAND_HALF_H + 0.0068 + COIN_RADIUS, 6)

    layout = {
        "schema_version": "icl051_deposit_coin_v1",
        "task": "ICL051_deposit_coin",
        "seed": int(seed),
        "tabletop_z": TABLETOP_Z,
        "piggy_bank": {
            "name": "piggy_bank",
            "asset_usd": str(root / "Geometry/piggy_bank/00000/object.usdz"),
            "initial_xy": [bx, by],
            "initial_z": TABLETOP_Z,
            "initial_yaw_deg": bank_yaw,
            "initial_quat_wxyz": yaw_deg_to_quat_wxyz(bank_yaw),
            "slot_world_xyz": slot_world,
            "slot_local_xyz": PIGGY_SLOT_LOCAL,
            "center_local_xyz": PIGGY_CENTER_LOCAL,
            "bottom_local_xyz": PIGGY_BOTTOM_LOCAL,
        },
        "coin_stand": {
            "name": "vertical_coin_stand",
            "asset_usd": str(root / "Geometry/vertical_coin_stand/00000/object.usdz"),
            "initial_xy": [sx, sy],
            "initial_z": round(TABLETOP_Z + STAND_HALF_H, 6),
            "initial_yaw_deg": stand_yaw,
            "initial_quat_wxyz": yaw_deg_to_quat_wxyz(stand_yaw),
        },
        "coin": {
            "name": "coin0",
            "asset_usd": str(root / "Rigid/coin/00000/object.usdz"),
            "extents_m": [0.0285, 0.0285, 0.0019],
            "initial_xyz": [sx, sy, coin_z],
            "initial_quat_wxyz": upright_coin_quat_wxyz(stand_yaw),
            "stand_yaw_deg": stand_yaw,
        },
        "reachability_envelope": {"x": [-0.28, 0.28], "y": [-0.28, 0.20]},
        "instruction": "Take the coin from the holder, orient it correctly, and insert it into the narrow slot of the piggy bank.",
    }
    layout["layout_sha256"] = hashlib.sha256(
        json.dumps(layout, sort_keys=True).encode()
    ).hexdigest()
    return layout


def official_layout(layout: dict) -> dict:
    pb = layout["piggy_bank"]
    st = layout["coin_stand"]
    cn = layout["coin"]
    return {
        "Geometry": {
            "camera_stand": [{
            "category": "camera_stand",
            "category_idx": 0,
            "label": "camera_stand",
            "default_pos": [0.0, -0.47, TABLETOP_Z],
            "default_ori": [0.707, -0.707, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
            "physics": {"type": "geometry"},
            "relative_plane": "Ground",
        }],
            "piggy_bank": [{
                "category": "piggy_bank",
                "category_idx": 0,
                "group": None,
                "xlim": [pb["initial_xy"][0], pb["initial_xy"][0]],
                "ylim": [pb["initial_xy"][1], pb["initial_xy"][1]],
                "zlim": None,
                "qpos": pb["initial_quat_wxyz"],
                "rotate_deg": 0,
                "rotate_rand": False,
                "relative_plane": "Table",
                "place_tag": None,
                "margin": 0.02,
                "check_mode": "bbox",
                "need_check_stable": True,
                "label": pb["name"],
                "default_pos": [pb["initial_xy"][0], pb["initial_xy"][1], pb["initial_z"]],
                "default_ori": pb["initial_quat_wxyz"],
                "scale": [1.0, 1.0, 1.0],
            }],
            "vertical_coin_stand": [{
                "category": "vertical_coin_stand",
                "category_idx": 0,
                "group": None,
                "xlim": [st["initial_xy"][0], st["initial_xy"][0]],
                "ylim": [st["initial_xy"][1], st["initial_xy"][1]],
                "zlim": None,
                "qpos": st["initial_quat_wxyz"],
                "rotate_deg": 0,
                "rotate_rand": False,
                "relative_plane": "Table",
                "place_tag": None,
                "margin": 0.01,
                "check_mode": "bbox",
                "need_check_stable": True,
                "label": st["name"],
                "default_pos": [st["initial_xy"][0], st["initial_xy"][1], st["initial_z"]],
                "default_ori": st["initial_quat_wxyz"],
                "scale": [1.0, 1.0, 1.0],
            }],
        },
        "Rigid": {
            "coin": [{
                "category": "coin",
                "category_idx": 0,
                "group": None,
                "xlim": [cn["initial_xyz"][0], cn["initial_xyz"][0]],
                "ylim": [cn["initial_xyz"][1], cn["initial_xyz"][1]],
                "zlim": None,
                "qpos": cn["initial_quat_wxyz"],
                "rotate_deg": 0,
                "rotate_rand": False,
                "relative_plane": "Table",
                "place_tag": None,
                "margin": 0.0,
                "check_mode": "point",
                "need_check_stable": False,
                "label": cn["name"],
                "default_pos": list(cn["initial_xyz"]),
                "default_ori": cn["initial_quat_wxyz"],
                "scale": [1.0, 1.0, 1.0],
                "physics": {"mass": 0.008, "friction": 0.5, "type": "rigid"},
            }],
        },
        "ProhibitedArea": [],
    }


def preflight_check(layout: dict) -> dict:
    for key in ("piggy_bank", "coin_stand", "coin"):
        assert Path(layout[key]["asset_usd"]).is_file(), f"Missing USD for {key}"
    env = layout["reachability_envelope"]
    for key, xy in (("piggy_bank", layout["piggy_bank"]["initial_xy"]), ("coin_stand", layout["coin_stand"]["initial_xy"])):
        assert env["x"][0] <= xy[0] <= env["x"][1], f"{key} x out of reach"
        assert env["y"][0] <= xy[1] <= env["y"][1], f"{key} y out of reach"
    d = math.hypot(
        layout["piggy_bank"]["initial_xy"][0] - layout["coin_stand"]["initial_xy"][0],
        layout["piggy_bank"]["initial_xy"][1] - layout["coin_stand"]["initial_xy"][1],
    )
    assert d >= MIN_STAND_BANK_DIST_M - 1e-6, f"Stand too close to bank: {d:.4f}m"
    return {"ok": True, "stand_bank_dist_m": round(d, 4), "layout_sha256": layout["layout_sha256"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=51000)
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
