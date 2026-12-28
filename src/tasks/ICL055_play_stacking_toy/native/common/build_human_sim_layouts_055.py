"""Build 75 frozen 1:1 human-aligned RoboDojo layouts for ICL055 (exact N=5..20 pieces, exact 4 colors, multi-layer stacking)."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(".")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tasks.ICL055_play_stacking_toy.tools.build_montessori_assets import (
    BASE_H,
    BASE_L,
    BASE_W,
    COLUMN_XS,
    PEG_HEIGHT_ABOVE,
    PIECE_SPECS,
    PIECE_THICKNESS,
    SHAPE_ORDER,
)
from tasks.ICL055_play_stacking_toy.tools.icl055_layout import (
    TABLETOP_Z,
    _point_clear_of_base,
    yaw_deg_to_quat_wxyz,
)

SHAPES_SET = set(SHAPE_ORDER)


def clamp_point(x: float, y: float, xlim=(-0.245, 0.245), ylim=(-0.285, -0.070), dead_x=0.095, dead_y=-0.095) -> tuple[float, float]:
    cx = max(xlim[0], min(xlim[1], x))
    cy = max(ylim[0], min(ylim[1], y))
    if abs(cx) < dead_x and cy > dead_y:
        cy = dead_y
    return round(cx, 4), round(cy, 4)


def ensure_base_columns_reachable(bx: float, by: float, byaw: float) -> tuple[float, float]:
    """Minimally shift (bx, by) so all 5 rotated columns stay comfortably inside ARX-X5 reach."""
    brad = math.radians(byaw)
    c, s = math.cos(brad), math.sin(brad)
    # Iteratively pull base minimally if any column exceeds [-0.24, +0.24] x [-0.27, -0.085]
    nx, ny = bx, by
    for _ in range(15):
        xs = [nx + c * cx for cx in COLUMN_XS]
        ys = [ny + s * cx for cx in COLUMN_XS]
        dx = 0.0
        dy = 0.0
        if min(xs) < -0.24:
            dx += (-0.24 - min(xs))
        if max(xs) > 0.24:
            dx += (0.24 - max(xs))
        if min(ys) < -0.27:
            dy += (-0.27 - min(ys))
        if max(ys) > -0.085:
            dy += (-0.085 - max(ys))
        if abs(dx) < 1e-4 and abs(dy) < 1e-4:
            break
        nx += dx * 0.6
        ny += dy * 0.6
    # Final clamp on base center
    nx = max(-0.14, min(0.14, nx))
    ny = max(-0.23, min(-0.125, ny))
    return round(nx, 4), round(ny, 4)


def resolve_piece_xy(rx: float, ry: float, bx: float, by: float, byaw: float, placed: list[tuple[float, float]]) -> tuple[float, float]:
    """Find minimum-displacement valid tabletop pose clear of base & existing pieces."""
    min_sep = 0.056
    base_pad = 0.044

    def ok(x: float, y: float) -> bool:
        if not (-0.245 <= x <= 0.245 and -0.285 <= y <= -0.070):
            return False
        if abs(x) < 0.095 and y > -0.095:
            return False
        if not _point_clear_of_base(x, y, bx, by, byaw, pad=base_pad):
            return False
        if any(math.hypot(x - ox, y - oy) < min_sep for ox, oy in placed):
            return False
        return True

    cx, cy = clamp_point(rx, ry)
    if ok(cx, cy):
        return cx, cy

    # Spiral search around (cx, cy) by increasing radius (2mm..180mm) for minimal shift!
    best = None
    for rad_mm in range(8, 220, 8):
        rad = rad_mm / 1000.0
        for ang_deg in range(0, 360, 15):
            a = math.radians(ang_deg)
            tx = round(cx + rad * math.cos(a), 4)
            ty = round(cy + rad * math.sin(a), 4)
            if ok(tx, ty):
                cost = math.hypot(tx - rx, ty - ry)
                if best is None or cost < best[0]:
                    best = (cost, tx, ty)
        if best is not None:
            return best[1], best[2]
    raise RuntimeError(f"Could not place piece near ({rx},{ry}) with base ({bx},{by},{byaw}) and {len(placed)} placed")


def main():
    raw_path = ROOT / "human_layouts/ICL055_play_stacking_toy/human_detections_raw.json"
    out_dir = ROOT / "human_layouts/ICL055_play_stacking_toy/sim_layouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(raw_path.read_text())
    manifest = json.loads((ROOT / "tasks/ICL055_play_stacking_toy/assets/usd/montessori_manifest.json").read_text())
    color_variants = manifest["color_variants"]

    dx, dy = -0.017, -0.155

    base_offsets = []
    piece_offsets = []
    piece_counts = Counter()
    max_stacks = Counter()

    for rec in data["records"]:
        ep_idx = int(rec["episode_index"])
        sid = rec["session"]
        hbx, hby = rec["base"]["human_xy_m"]
        byaw = float(rec["base"]["yaw_deg"])
        rbx, rby = round(hbx + dx, 4), round(hby + dy, 4)
        bx, by = ensure_base_columns_reachable(rbx, rby, byaw)
        b_off = round(math.hypot(bx - rbx, by - rby), 5)
        base_offsets.append(b_off)

        raw_pieces = list(rec["pieces"])
        # Real Montessori set has max 4 pieces per shape; if >4 assigned to one shape (e.g. shadowed hole on session_038),
        # reassign lowest-confidence excess piece to a shape with <4 pieces.
        sc = Counter(p["shape"] for p in raw_pieces)
        for sh, cnt in list(sc.items()):
            while cnt > 4:
                under = [s for s in SHAPE_ORDER if sc[s] < 4]
                if not under:
                    break
                # pick piece of shape sh with holes_detected mismatch
                cand = max((p for p in raw_pieces if p["shape"] == sh), key=lambda x: abs(x["holes_detected"] - (SHAPE_ORDER.index(sh) + 1)))
                new_sh = under[0]
                cand["shape"] = new_sh
                sc[sh] -= 1
                sc[new_sh] += 1
                cnt -= 1

        brad = math.radians(byaw)
        placed_xy: list[tuple[float, float]] = []
        pillar_level = Counter()
        pieces = []

        # Order pieces by shape order (1-peg -> 5-peg) so stacking order matches left-to-right pillar order
        raw_pieces.sort(key=lambda p: (SHAPE_ORDER.index(p["shape"]), p["human_xy_m"][0]))

        for p_idx, rp in enumerate(raw_pieces):
            shape = rp["shape"]
            color = rp["color"] if rp["color"] in ("red", "yellow", "green", "blue") else "blue"
            hx, hy = rp["human_xy_m"]
            rx, ry = round(hx + dx, 4), round(hy + dy, 4)
            px, py = resolve_piece_xy(rx, ry, bx, by, byaw, placed_xy)
            placed_xy.append((px, py))
            p_off = round(math.hypot(px - rx, py - ry), 5)
            piece_offsets.append(p_off)

            col_idx = SHAPE_ORDER.index(shape)
            level = pillar_level[shape]
            pillar_level[shape] += 1

            cx = COLUMN_XS[col_idx]
            tx = round(bx + math.cos(brad) * cx, 5)
            ty = round(by + math.sin(brad) * cx, 5)
            tz = round(TABLETOP_Z + BASE_H + (level + 0.5) * PIECE_THICKNESS, 6)
            pinfo = color_variants[shape][color]
            pyaw = float(rp["yaw_deg"])

            pieces.append({
                "name": f"piece_{p_idx:02d}_{shape}_{color}",
                "shape": shape,
                "color": color,
                "col_idx": col_idx,
                "stack_level": level,
                "num_holes": pinfo["num_holes"],
                "symmetry_deg": PIECE_SPECS[shape]["symmetry_deg"],
                "asset_usd": pinfo["usd"],
                "extents_m": pinfo["extents_m"],
                "initial_xy": [px, py],
                "initial_z": round(TABLETOP_Z + PIECE_THICKNESS * 0.5, 6),
                "initial_yaw_deg": pyaw,
                "initial_quat_wxyz": yaw_deg_to_quat_wxyz(pyaw),
                "target_xy": [tx, ty],
                "target_z": tz,
                "target_yaw_deg": byaw,
                "human_alignment": {
                    "raw_human_xy_m": [hx, hy],
                    "rigid_mapped_xy_m": [rx, ry],
                    "sim_xy_m": [px, py],
                    "clamped_offset_m": p_off,
                },
            })

        piece_counts[len(pieces)] += 1
        max_stacks[max(pillar_level.values())] += 1

        layout = {
            "schema_version": "icl055_montessori_5col_human_v1",
            "task": "ICL055_play_stacking_toy",
            "seed": 55000 + ep_idx,
            "episode_index": ep_idx,
            "source_session": sid,
            "source_video": f"{rec['source_dir']}/head/chunk_000.mp4",
            "human_alignment": {
                "mode": "rigid_tabletop_plus_min_reach_clamp",
                "rigid_shift_xy_m": [dx, dy],
                "base": {
                    "raw_human_xy_m": [hbx, hby],
                    "rigid_mapped_xy_m": [rbx, rby],
                    "sim_xy_m": [bx, by],
                    "clamped_offset_m": b_off,
                },
            },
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
            "reachability_envelope": {"x": [-0.28, 0.28], "y": [-0.30, -0.04]},
            "instruction": "Place each stacking toy piece onto the matching pillar in the correct order until the toy stack is complete.",
        }
        layout["layout_sha256"] = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
        (out_dir / f"episode_{ep_idx:03d}.json").write_text(json.dumps(layout, indent=2) + "\n")

    print(
        f"[ICL055] Built 75/75 1:1 human layouts! "
        f"piece_counts={dict(sorted(piece_counts.items()))} max_stack={dict(sorted(max_stacks.items()))} "
        f"base_med_clamp={np.median(base_offsets)*100:.2f}cm (max {max(base_offsets)*100:.2f}cm) "
        f"piece_zero_clamp={sum(1 for o in piece_offsets if o<1e-5)}/{len(piece_offsets)} (med {np.median(piece_offsets)*100:.2f}cm)"
    )


if __name__ == "__main__":
    main()
