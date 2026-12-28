"""Evaluate both live poses and the saved trajectory against the same physical limits."""

import numpy as np
from scipy.spatial.transform import Rotation

from core.common.x5_collection.recording import verify_recording

CUBES = ("cube0", "cube1", "cube2")


def line_fit(positions):
    xy = np.asarray(positions)[:, :2]
    centered = xy - xy.mean(axis=0)
    _, _, axes = np.linalg.svd(centered)
    return float(np.abs(centered @ axes[1]).max()), axes[0]


def alignment(positions, rotations):
    error, line = line_fit(positions)
    axis_errors = []
    for r in rotations:
        cosine = max(abs(float(r[:2, j] @ line)) for j in (0, 1))
        axis_errors.append(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))
    return error, axis_errors


def valid_contacts(report):
    counts = report.get("tool_cube_physx_contact_reports", {})
    return (
        set(counts) == set(CUBES)
        and min(counts.values()) > 0
        and report.get("robot_tool_contact_reports", 0) > 0
        and report.get("direct_robot_cube_contacts") == []
    )


def check_trajectory(trace, result, limits):
    report = result["validation"]
    if not (report["official_reward_passed"] and report["strict_passed"] and valid_contacts(report)):
        raise RuntimeError("Missing official success or ruler contact evidence")
    if not result["tool_push_distance_m"] > limits["min_push_m"]:
        raise RuntimeError("Insufficient tool travel")
    initial = np.array([result["initial_objects"][name]["position"] for name in CUBES])
    initial_error, _ = line_fit(initial)
    if not initial_error >= limits["min_initial_error_m"]:
        raise RuntimeError("Already aligned at reset")
    points = np.array([[row["objects"][name]["position"] for name in CUBES] for row in trace])
    low, high = limits["cube_height_m"]
    lifts = (points[:, :, 2] - initial[:, 2]).max(axis=0)
    if not (
        np.isfinite(points).all()
        and low <= points[:, :, 2].min()
        and points[:, :, 2].max() <= high
        and lifts.max() < limits["max_cube_lift_m"]
    ):
        raise RuntimeError("A cube left the tabletop")
    moved = np.linalg.norm(points[-1, :, :2] - initial[:, :2], axis=1)
    if moved.min() <= limits["min_displacement_m"]:
        raise RuntimeError("Each cube must be pushed")
    rotations = [
        Rotation.from_quat(np.roll(trace[-1]["objects"][name]["quaternion_wxyz"], -1)).as_matrix()
        for name in CUBES
    ]
    error, angles = alignment(points[-1], rotations)
    if error >= limits["max_line_error_m"] or max(angles) >= limits["max_axis_error_deg"]:
        raise RuntimeError("Recorded alignment failed")
    stamps = np.array([row["timestamp"] for row in trace])
    if stamps[-1] - stamps[0] < limits["stable_window_s"]:
        raise RuntimeError("Missing stability window")
    window = points[stamps >= stamps[-1] - limits["stable_window_s"]]
    excursions = np.linalg.norm(window - points[-1], axis=2).max(axis=0)
    if excursions.max() > limits["max_excursion_m"]:
        raise RuntimeError("Recorded cubes did not settle")
    return {
        "initial_line_error_m": initial_error,
        "max_line_error_m": error,
        "axis_errors_deg": angles,
        "cube_displacement_m": moved.tolist(),
        "max_cube_lift_m": dict(zip(CUBES, lifts.tolist())),
        "final_2s_excursion_m": dict(zip(CUBES, excursions.tolist())),
        "tool_cube_physx_contact_reports": report["tool_cube_physx_contact_reports"],
        "robot_tool_contact_reports": report["robot_tool_contact_reports"],
        "direct_robot_cube_contacts": [],
    }


def verify(output, result, limits):
    frames, depth, trace = verify_recording(output, result)
    details = check_trajectory(trace, result, limits)
    return dict(
        passed=True,
        frames=frames,
        cameras=5,
        depth_rows=depth,
        rgb_depth_state_frame_alignment=True,
        physics_success=True,
        official_reward_passed=True,
        robot_reset=True,
        **details,
    )
