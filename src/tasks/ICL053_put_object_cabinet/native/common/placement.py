"""Choose the drawer side nearest the active pick/place arm in cabinet coordinates."""

import math
import numpy as np


def lateral_placement(pose, arm_base_world, usable_limits, manual=None, offset=0.045, tie=0.01):
    (lo, hi) = map(float, usable_limits)
    if (
        not all((math.isfinite(v) for v in (lo, hi, offset, tie)))
        or lo > hi
        or offset < 0
        or (tie < 0)
    ):
        raise ValueError("Invalid usable drawer interval")
    arm_y = float(pose.world_to_metric(arm_base_world)[1])
    if not math.isfinite(arm_y):
        raise ValueError("Invalid arm base")
    if manual is not None:
        selected = float(manual)
        if not math.isfinite(selected) or not lo <= selected <= hi:
            raise ValueError(
                f"Manual placement {manual} outside usable drawer interval {usable_limits}"
            )
        mode = "manual"
    else:
        requested = 0.0 if abs(arm_y) <= tie else math.copysign(offset, arm_y)
        selected = float(np.clip(requested, lo, hi))
        mode = "auto"
    return (
        selected,
        dict(
            mode=mode,
            arm_base_local_y_m=arm_y,
            local_y_m=selected,
            preferred_offset_m=offset,
            usable_local_y_m=[lo, hi],
            side=(
                "center"
                if abs(selected) < 1e-08
                else "local_positive_y" if selected > 0 else "local_negative_y"
            ),
        ),
    )
