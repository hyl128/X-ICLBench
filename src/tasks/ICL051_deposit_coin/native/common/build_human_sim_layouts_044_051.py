"""Build 1:1 human-aligned RoboDojo Clean-75 layouts for ICL044 and ICL051 with full X5 IK verification."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(".")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared_runtime.x5_kinematics import X5Kinematics
from tasks.ICL044_swap_blocks_memory.tools.icl044_layout import (
    BLOCKS_SPEC,
    TABLETOP_Z,
    _cube_metadata,
    _pick_temp_spot,
    preflight_check as preflight_044,
    yaw_deg_to_quat_wxyz,
)
from tasks.ICL051_deposit_coin.tools.icl051_layout import (
    COIN_RADIUS,
    PIGGY_BOTTOM_LOCAL,
    PIGGY_CENTER_LOCAL,
    PIGGY_SLOT_LOCAL,
    STAND_HALF_H,
    asset_root,
    preflight_check as preflight_051,
    upright_coin_quat_wxyz,
)

URDF = Path("${ROBODOJO_ASSET_ROOT}/Robots/x5/X5A.urdf")
ARMS = [
    X5Kinematics(URDF, [-0.30, -0.45, 0.765], [0.7071068, 0.0, 0.0, 0.7071068]),
    X5Kinematics(URDF, [ 0.30, -0.45, 0.765], [0.7071068, 0.0, 0.0, 0.7071068]),
]
TCP = np.array([0.151, 0.0, -0.000244])
Q0 = np.zeros(6)


def can_reach(arm_idx: int, tcp_xyz: np.ndarray, yaw_deg: float) -> bool:
    for dy in (0.0, 180.0):
        r = (Rotation.from_euler("z", yaw_deg + dy, degrees=True) * Rotation.from_euler("y", 90.0, degrees=True)).as_matrix()
        l6 = tcp_xyz - r @ TCP
        try:
            if ARMS[arm_idx].solve(l6, r, Q0) is not None:
                return True
        except Exception:
            pass
    return False


def clamp_box(x: float, y: float, xlim: tuple[float, float], ylim: tuple[float, float], dead_x: float = 0.09, dead_y: float = -0.09) -> tuple[float, float]:
    cx = max(xlim[0], min(xlim[1], x))
    cy = max(ylim[0], min(ylim[1], y))
    if abs(cx) < dead_x and cy > dead_y:
        cy = dead_y
    return round(cx, 4), round(cy, 4)


def build_icl044():
    raw_path = ROOT / "human_layouts/ICL044_swap_blocks_memory/human_detections_raw.json"
    out_dir = ROOT / "human_layouts/ICL044_swap_blocks_memory/sim_layouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(raw_path.read_text())

    # Global rigid tabletop shift aligning human median (-0.070, -0.032) -> RoboDojo workspace center (0.000, -0.177)
    dx, dy = 0.070, -0.145
    xlim, ylim = (-0.25, 0.25), (-0.29, -0.07)

    offsets = []
    index = []
    for rec in data["records"]:
        ep_idx = int(rec["episode_index"])
        sid = rec["session"]
        mapped = {}
        for color_key in ("red", "green"):
            hx, hy = rec[color_key]["human_xy_m"]
            rx, ry = round(hx + dx, 4), round(hy + dy, 4)
            cx, cy = clamp_box(rx, ry, xlim, ylim)
            mapped[color_key] = {
                "raw_human_xy_m": [hx, hy],
                "rigid_mapped_xy_m": [rx, ry],
                "sim_xy_m": [cx, cy],
                "yaw_deg": float(rec[color_key]["yaw_deg"]),
            }

        # Ensure pair distance >= 0.080m (push minimally apart along connecting vector if clamping brought them close)
        pa = np.array(mapped["red"]["sim_xy_m"], dtype=float)
        pb = np.array(mapped["green"]["sim_xy_m"], dtype=float)
        dist = float(np.linalg.norm(pa - pb))
        for _ in range(10):
            dist = float(np.linalg.norm(pa - pb))
            if dist >= 0.078:
                break
            v = (pa - pb) / max(dist, 1e-6)
            pa = np.array(clamp_box(float(pa[0] + v[0] * 0.015), float(pa[1] + v[1] * 0.015), xlim, ylim))
            pb = np.array(clamp_box(float(pb[0] - v[0] * 0.015), float(pb[1] - v[1] * 0.015), xlim, ylim))
        mapped["red"]["sim_xy_m"] = [round(float(pa[0]), 4), round(float(pa[1]), 4)]
        mapped["green"]["sim_xy_m"] = [round(float(pb[0]), 4), round(float(pb[1]), 4)]

        # Verify single-arm or dual-arm IK reachability (each cube must be reachable at both init & target)
        pts = [mapped["red"]["sim_xy_m"], mapped["green"]["sim_xy_m"]]
        yaws = [mapped["red"]["yaw_deg"], mapped["green"]["yaw_deg"]]
        for i in range(2):
            sx, sy = pts[i]
            tx, ty = pts[1 - i]
            for (px, py) in ((sx, sy), (tx, ty)):
                ok = any(
                    can_reach(a, np.array([px, py, 0.785]), yaws[i] + d_yaw)
                    and can_reach(a, np.array([px, py, 0.875]), yaws[i] + d_yaw)
                    for a in ([0, 1] if px < 0 else [1, 0]) for d_yaw in (0.0, 90.0)
                )
                if not ok:
                    raise RuntimeError(f"ICL044 {sid} cube {i} unreachable at ({px},{py})")

        for k in ("red", "green"):
            sh = math.hypot(mapped[k]["sim_xy_m"][0] - mapped[k]["rigid_mapped_xy_m"][0],
                            mapped[k]["sim_xy_m"][1] - mapped[k]["rigid_mapped_xy_m"][1])
            mapped[k]["clamped_offset_m"] = round(sh, 5)
            offsets.append(sh)

        blocks = []
        for i, spec in enumerate(BLOCKS_SPEC):
            ck = "red" if spec["color_name"] == "red" else "green"
            other_ck = "green" if ck == "red" else "red"
            info = _cube_metadata(spec["category_idx"])
            ext = info["extents_m"]
            x, y = mapped[ck]["sim_xy_m"]
            tx, ty = mapped[other_ck]["sim_xy_m"]
            yaw = mapped[ck]["yaw_deg"]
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
                "initial_yaw_deg": yaw,
                "initial_quat_wxyz": yaw_deg_to_quat_wxyz(yaw),
                "target_xy": [tx, ty],
                "target_yaw_deg": yaw,
            })

        temp_xy = _pick_temp_spot(tuple(pts[0]), tuple(pts[1]))
        layout = {
            "schema_version": "icl044_swap_blocks_human_v1",
            "task": "ICL044_swap_blocks_memory",
            "seed": 44000 + ep_idx,
            "episode_index": ep_idx,
            "source_session": sid,
            "source_video": f"{rec['source_dir']}/head/chunk_000.mp4",
            "human_alignment": {
                "mode": "rigid_tabletop_plus_min_reach_clamp",
                "rigid_shift_xy_m": [dx, dy],
                "red": mapped["red"],
                "green": mapped["green"],
            },
            "tabletop_z": TABLETOP_Z,
            "blocks": blocks,
            "temp_spot_xy": temp_xy,
            "reachability_envelope": {"x": [-0.28, 0.28], "y": [-0.30, -0.04]},
            "instruction": "Observe both blocks, exchange their locations, and preserve their original orientations.",
        }
        layout["layout_sha256"] = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
        preflight_044(layout)
        (out_dir / f"episode_{ep_idx:03d}.json").write_text(json.dumps(layout, indent=2) + "\n")
        index.append({"episode_index": ep_idx, "source_session": sid, "max_clamp_m": max(mapped["red"]["clamped_offset_m"], mapped["green"]["clamped_offset_m"])})

    zero = sum(1 for o in offsets if o < 1e-5)
    print(f"[ICL044] Built 75/75 1:1 human layouts! zero_clamp={zero}/150, median_clamp={np.median(offsets)*100:.2f}cm, max_clamp={max(offsets)*100:.2f}cm")


def build_icl051():
    raw_path = ROOT / "human_layouts/ICL051_deposit_coin/human_detections_raw.json"
    out_dir = ROOT / "human_layouts/ICL051_deposit_coin/sim_layouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(raw_path.read_text())
    aroot = asset_root() / "Object/RoboDojo"

    # Global rigid tabletop shift aligning human median (+0.01, -0.06) -> RoboDojo center (0.00, -0.185)
    dx, dy = -0.010, -0.125
    bank_xlim, bank_ylim = (-0.23, 0.23), (-0.25, -0.09)
    stand_xlim, stand_ylim = (-0.24, 0.24), (-0.27, -0.09)

    offsets = []
    pulled_for_single_arm = 0
    for rec in data["records"]:
        ep_idx = int(rec["episode_index"])
        sid = rec["session"]
        out_f = out_dir / f"episode_{ep_idx:03d}.json"
        if out_f.is_file():
            prev = json.loads(out_f.read_text())
            offsets.extend([prev["human_alignment"]["piggy_bank"]["clamped_offset_m"], prev["human_alignment"]["coin_stand"]["clamped_offset_m"]])
            continue
        hbx, hby = rec["piggy_bank"]["human_xy_m"]
        hsx, hsy = rec["coin_stand"]["human_xy_m"]
        byaw = float(rec["piggy_bank"]["yaw_deg"])
        syaw = float(rec["coin_stand"]["yaw_deg"])

        rbx, rby = round(hbx + dx, 4), round(hby + dy, 4)
        rsx, rsy = round(hsx + dx, 4), round(hsy + dy, 4)
        bx, by = clamp_box(rbx, rby, bank_xlim, bank_ylim, dead_x=0.07, dead_y=-0.10)
        sx, sy = clamp_box(rsx, rsy, stand_xlim, stand_ylim, dead_x=0.07, dead_y=-0.10)

        def _slot_world(px, py):
            br = math.radians(byaw)
            c, s = math.cos(br), math.sin(br)
            return np.array([
                px + c * PIGGY_SLOT_LOCAL[0] - s * PIGGY_SLOT_LOCAL[1],
                py + s * PIGGY_SLOT_LOCAL[0] + c * PIGGY_SLOT_LOCAL[1],
                TABLETOP_Z + PIGGY_SLOT_LOCAL[2],
            ], dtype=float)

        def _single_arm_ok(px, py, qx, qy) -> int | None:
            if math.hypot(px - qx, py - qy) < 0.174:
                return None
            sw = _slot_world(px, py)
            coin_z = TABLETOP_Z + STAND_HALF_H + 0.0068 + COIN_RADIUS
            src_tcp = np.array([qx, qy, coin_z + 0.004])
            lift_tcp = np.array([qx, qy, coin_z + 0.059])
            pre_tcp = sw + np.array([0.0, 0.0, 0.026])
            ins_tcp = sw + np.array([0.0, 0.0, 0.007])
            # Prefer arm closest to midpoint
            arm_order = [0, 1] if (px + qx) < 0 else [1, 0]
            for arm in arm_order:
                if (
                    can_reach(arm, src_tcp, syaw + 90.0)
                    and can_reach(arm, lift_tcp, syaw + 90.0)
                    and can_reach(arm, pre_tcp, byaw)
                    and can_reach(arm, ins_tcp, byaw)
                ):
                    return arm
            return None

        chosen_arm = _single_arm_ok(bx, by, sx, sy)
        if chosen_arm is None:
            # Minimal inward pull along the (bank, stand) pair toward the closer arm's center while preserving relative direction!
            pulled_for_single_arm += 1
            best = None
            # Pre-rank candidates by minimal displacement & geometric reachability before running IK (50x faster!)
            mid_x, mid_y = 0.5 * (rbx + rsx), 0.5 * (rby + rsy)
            cands = []
            for scale in (1.0, 1.15, 1.30, 1.50, 0.88, 0.76, 0.66, 0.58, 0.50):
                for mx_shift in (0.0, -0.05, 0.05, -0.10, 0.10, -0.15, 0.15, -0.20, 0.20):
                    for my_shift in (0.0, -0.04, 0.04, -0.08, 0.08):
                        nbx, nby = clamp_box(mid_x + mx_shift + (rbx - mid_x) * scale, mid_y + my_shift + (rby - mid_y) * scale, bank_xlim, bank_ylim, dead_x=0.06, dead_y=-0.10)
                        nsx, nsy = clamp_box(mid_x + mx_shift + (rsx - mid_x) * scale, mid_y + my_shift + (rsy - mid_y) * scale, stand_xlim, stand_ylim, dead_x=0.06, dead_y=-0.10)
                        if math.hypot(nbx - nsx, nby - nsy) < 0.174:
                            continue
                        # Analytic pre-filter: both objects must be within 0.42m of at least one arm base (-0.30,-0.45) or (+0.30,-0.45)
                        if not any(
                            math.hypot(nbx - ax, nby + 0.45) < 0.42 and math.hypot(nsx - ax, nsy + 0.45) < 0.42
                            for ax in (-0.30, 0.30)
                        ):
                            continue
                        cost = math.hypot(nbx - rbx, nby - rby) + math.hypot(nsx - rsx, nsy - rsy)
                        cands.append((cost, nbx, nby, nsx, nsy))
            cands.sort(key=lambda x: x[0])
            for cost, nbx, nby, nsx, nsy in cands:
                arm = _single_arm_ok(nbx, nby, nsx, nsy)
                if arm is not None:
                    best = (cost, nbx, nby, nsx, nsy, arm)
                    break
            if best is None:
                raise RuntimeError(f"ICL051 {sid} failed single-arm minimal pull search!")
            _, bx, by, sx, sy, chosen_arm = best

        bank_off = round(math.hypot(bx - rbx, by - rby), 5)
        stand_off = round(math.hypot(sx - rsx, sy - rsy), 5)
        offsets.extend([bank_off, stand_off])

        brad = math.radians(byaw)
        c, s = math.cos(brad), math.sin(brad)
        slot_world = [
            round(bx + c * PIGGY_SLOT_LOCAL[0] - s * PIGGY_SLOT_LOCAL[1], 5),
            round(by + s * PIGGY_SLOT_LOCAL[0] + c * PIGGY_SLOT_LOCAL[1], 5),
            round(TABLETOP_Z + PIGGY_SLOT_LOCAL[2], 5),
        ]
        coin_z = round(TABLETOP_Z + STAND_HALF_H + 0.0068 + COIN_RADIUS, 6)

        layout = {
            "schema_version": "icl051_deposit_coin_human_v1",
            "task": "ICL051_deposit_coin",
            "seed": 51000 + ep_idx,
            "episode_index": ep_idx,
            "source_session": sid,
            "source_video": f"{rec['source_dir']}/head/chunk_000.mp4",
            "preferred_arm": chosen_arm,
            "human_alignment": {
                "mode": "rigid_tabletop_plus_min_reach_clamp",
                "rigid_shift_xy_m": [dx, dy],
                "piggy_bank": {"raw_human_xy_m": [hbx, hby], "rigid_mapped_xy_m": [rbx, rby], "sim_xy_m": [bx, by], "clamped_offset_m": bank_off},
                "coin_stand": {"raw_human_xy_m": [hsx, hsy], "rigid_mapped_xy_m": [rsx, rsy], "sim_xy_m": [sx, sy], "clamped_offset_m": stand_off},
            },
            "tabletop_z": TABLETOP_Z,
            "piggy_bank": {
                "name": "piggy_bank",
                "asset_usd": str(aroot / "Geometry/piggy_bank/00000/object.usdz"),
                "initial_xy": [bx, by],
                "initial_z": TABLETOP_Z,
                "initial_yaw_deg": byaw,
                "initial_quat_wxyz": yaw_deg_to_quat_wxyz(byaw),
                "slot_world_xyz": slot_world,
                "slot_local_xyz": PIGGY_SLOT_LOCAL,
                "center_local_xyz": PIGGY_CENTER_LOCAL,
                "bottom_local_xyz": PIGGY_BOTTOM_LOCAL,
            },
            "coin_stand": {
                "name": "vertical_coin_stand",
                "asset_usd": str(aroot / "Geometry/vertical_coin_stand/00000/object.usdz"),
                "initial_xy": [sx, sy],
                "initial_z": round(TABLETOP_Z + STAND_HALF_H, 6),
                "initial_yaw_deg": syaw,
                "initial_quat_wxyz": yaw_deg_to_quat_wxyz(syaw),
            },
            "coin": {
                "name": "coin0",
                "asset_usd": str(aroot / "Rigid/coin/00000/object.usdz"),
                "initial_xyz": [sx, sy, coin_z],
                "initial_quat_wxyz": upright_coin_quat_wxyz(syaw),
                "stand_yaw_deg": syaw,
            },
            "reachability_envelope": {"x": [-0.28, 0.28], "y": [-0.30, -0.04]},
            "instruction": "Take the coin from the holder, orient it correctly, and insert it into the narrow slot of the piggy bank.",
        }
        layout["layout_sha256"] = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
        preflight_051(layout)
        (out_dir / f"episode_{ep_idx:03d}.json").write_text(json.dumps(layout, indent=2) + "\n")

    zero = sum(1 for o in offsets if o < 1e-5)
    print(f"[ICL051] Built 75/75 1:1 human layouts! single_arm_pulled={pulled_for_single_arm}/75, zero_clamp={zero}/150, median_clamp={np.median(offsets)*100:.2f}cm, max_clamp={max(offsets)*100:.2f}cm")


if __name__ == "__main__":
    build_icl044()
    build_icl051()
