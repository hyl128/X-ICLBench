"""World-XY block regions shared by corner tests and random collection (no simulator)."""

import itertools
import math
import numpy as np
from tasks.ICL053_put_object_cabinet.native.common.pose import CabinetPose


def allowed_rectangles(cfg, pos_xy, yaw, bounds):
    p = cfg["t04_layout_sampling"]
    (xr, yr) = (p["right_block_x_m"], p["block_y_m"])
    for interval in (xr, yr):
        if (
            len(interval) != 2
            or not all((math.isfinite(v) for v in interval))
            or interval[0] >= interval[1]
        ):
            raise ValueError("Block rectangle requires finite MIN < MAX")
    if xr[0] <= 0:
        raise ValueError("Right rectangle must lie at world x > 0")
    for k in ("center_band_m", "min_center_dx_m", "swept_x_clearance_m"):
        if not math.isfinite(p[k]) or p[k] < 0:
            raise ValueError(f"Invalid {k}")
    (cab, block) = (cfg["objects"]["cabinet"], cfg["objects"]["block"])
    pose = CabinetPose(pos_xy, 0.0, yaw, cab["scale_xy"], cab["scale_z"])
    lo = np.array(bounds["min"][:2]) * cab["scale_xy"]
    hi = np.array(bounds["max"][:2]) * cab["scale_xy"]
    lo[0] -= 0.66 * cab["scale_xy"]
    world = pose.metric_to_world(
        np.array([[x, y, 0.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    )
    radius = block["raw_half_extent_m"] * block["scale"] * math.sqrt(2)
    pad = radius + p["swept_x_clearance_m"]
    cx = pos_xy[0]
    sides = (
        ["right"]
        if cx < -p["center_band_m"]
        else ["left"] if cx > p["center_band_m"] else ["left", "right"]
    )
    table = cfg["table"]
    center = table["center"]
    half = np.array(table["size"]) / 2
    result = []
    for side in sides:
        (x0, x1) = xr if side == "right" else (-xr[1], -xr[0])
        if side == "right":
            x0 = max(x0, cx + p["min_center_dx_m"], float(world[:, 0].max()) + pad)
        else:
            x1 = min(x1, cx - p["min_center_dx_m"], float(world[:, 0].min()) - pad)
        x0 = math.ceil((max(x0, center[0] - half[0] + radius + 0.02) - 1e-10) * 1000) / 1000
        x1 = math.floor((min(x1, center[0] + half[0] - radius - 0.02) + 1e-10) * 1000) / 1000
        y0 = math.ceil((max(yr[0], center[1] - half[1] + radius + 0.02) - 1e-10) * 1000) / 1000
        y1 = math.floor((min(yr[1], center[1] + half[1] - radius - 0.02) + 1e-10) * 1000) / 1000
        if x0 < x1 and y0 < y1:
            result.append(dict(side=side, x=[x0, x1], y=[y0, y1]))
    return result


def sample_block(rng, rectangles):
    r = rng.choices(
        rectangles, weights=[(r["x"][1] - r["x"][0]) * (r["y"][1] - r["y"][0]) for r in rectangles]
    )[0]
    return [round(rng.uniform(*r["x"]), 3), round(rng.uniform(*r["y"]), 3)]


def corner_cases(cfg, bounds, cabinet_xs, yaws, drawers):
    cases = []
    cy = cfg["objects"]["cabinet"]["pos_xy"][1]
    for cx, yaw in itertools.product(cabinet_xs, yaws):
        rectangles = allowed_rectangles(cfg, [cx, cy], yaw, bounds)
        if not rectangles:
            raise ValueError(f"Empty block region at cabinet x={cx}, yaw={yaw}")
        for r in rectangles:
            for i, (x, y) in enumerate(itertools.product(r["x"], r["y"]), 1):
                for drawer in drawers:
                    cases.append(
                        dict(
                            id=f"x{cx:g}_yaw{yaw:g}_{r['side']}_corner{i}_drawer{drawer}",
                            drawer=drawer,
                            pos_xy=[cx, cy],
                            yaw=yaw,
                            block_xy=[x, y],
                            block_region=r,
                        )
                    )
    return cases
