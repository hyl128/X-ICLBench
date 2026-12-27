"""Conservative box and sphere geometry for the ICL053 fruit pilot."""

import itertools
import numpy as np


def half_extents(extents):
    value = np.asarray(extents, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all() or np.any(value <= 0):
        raise ValueError("Fruit extents must be three finite positive numbers")
    return value / 2


def box_corners(half):
    h = np.asarray(half, dtype=float)
    return np.array(list(itertools.product(*[(-v, v) for v in h])))


def projected_half_extent(half, rotation, direction):
    return float(np.abs(np.asarray(direction) @ np.asarray(rotation)) @ np.asarray(half))


def cover_spheres(half, rotation, offset):
    sub = np.asarray(half, dtype=float) / 2
    centers = box_corners(sub) @ np.asarray(rotation).T + np.asarray(offset)
    return np.column_stack([centers, np.full(8, np.linalg.norm(sub))])


def mesh_cover_spheres(meshes, rotation, offset, margin=0.002):
    """Enclose every convex collision mesh in a sphere, padded to eight slots.

    A sphere contains the convex hull of its vertices as well as the vertices.
    Keeping separate banana hulls preserves its curved collision envelope.
    """
    if not meshes or len(meshes) > 8 or (not np.isfinite(margin)) or (margin < 0):
        raise ValueError("Expected one to eight collision meshes and a nonnegative margin")
    spheres = []
    for mesh in meshes:
        points = np.asarray(mesh, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or (not len(points))
            or (not np.isfinite(points).all())
        ):
            raise ValueError("Collision mesh must contain finite Nx3 vertices")
        center = (points.min(0) + points.max(0)) / 2
        radius = float(np.linalg.norm(points - center, axis=1).max() + margin)
        spheres.append([*np.asarray(rotation) @ center + offset, radius])
    spheres.extend([spheres[-1].copy() for _ in range(8 - len(spheres))])
    return np.asarray(spheres)


def projected_mesh_half_extent(points, rotation, direction):
    """Conservative extent about the fruit origin using actual hull vertices."""
    return float(np.abs(np.asarray(points) @ np.asarray(rotation).T @ np.asarray(direction)).max())


def post_release_retreat_targets(tcp, grasp_rotation, outward):
    """Short separated-gripper exits, with upward fallbacks around the rim."""
    tcp = np.asarray(tcp, dtype=float)
    grasp_rotation = np.asarray(grasp_rotation, dtype=float)
    outward = np.asarray(outward, dtype=float)
    if (
        tcp.shape != (3,)
        or grasp_rotation.shape != (3, 3)
        or outward.shape != (3,)
        or (not np.isfinite(tcp).all())
        or (not np.isfinite(grasp_rotation).all())
        or (not np.isfinite(outward).all())
    ):
        raise ValueError("Invalid post-release retreat pose")
    return [
        ("place_retreat_back_06", tcp - grasp_rotation[:, 0] * 0.06),
        ("place_retreat_back_04", tcp - grasp_rotation[:, 0] * 0.04),
        ("place_retreat_up_06", tcp + np.array([0.0, 0.0, 0.06])),
        ("place_retreat_out_up", tcp + outward * 0.04 + np.array([0.0, 0.0, 0.04])),
    ]


def post_release_exit_candidates(tcp, grasp_rotation, outward):
    """Empty-gripper separation poses including bounded wrist rotation."""
    from scipy.spatial.transform import Rotation

    result = [
        (label, point, np.asarray(grasp_rotation))
        for (label, point) in post_release_retreat_targets(tcp, grasp_rotation, outward)
    ]
    tcp = np.asarray(tcp)
    outward = np.asarray(outward)
    rotation = np.asarray(grasp_rotation)
    for angle in (-60, -30, 30, 60):
        tilted = Rotation.from_rotvec(rotation[:, 1] * np.deg2rad(angle)).as_matrix() @ rotation
        result.append(
            (f"place_retreat_tilt_{angle:+d}", tcp + outward * 0.04 + [0.0, 0.0, 0.06], tilted)
        )
    return result


def banana_grasp(position, rotation, collision_points):
    """Top grasp across the measured banana midsection, following its local X long axis.

    The converted banana has its long axis along local X. Return both equivalent
    finger orientations so planning can choose an accessible wrist configuration.
    """
    points = np.asarray(collision_points, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    position = np.asarray(position, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 4
        or (not np.isfinite(points).all())
    ):
        raise ValueError("Banana grasp needs finite collision mesh vertices")
    long = rotation[:, 0].copy()
    long[2] = 0.0
    norm = np.linalg.norm(long)
    if norm < 0.5:
        raise ValueError("Banana long axis is too steep for a top grasp")
    long /= norm
    (low, high) = (points.min(0), points.max(0))
    middle = (low[0] + high[0]) / 2
    slab = points[np.abs(points[:, 0] - middle) <= 0.15 * (high[0] - low[0])]
    if len(slab) < 4:
        slab = points[np.argsort(np.abs(points[:, 0] - middle))[: min(12, len(points))]]
    local = (slab.min(0) + slab.max(0)) / 2
    local[0] = middle
    world_slab = slab @ rotation.T + position
    height = float(np.ptp(world_slab[:, 2]))
    target = position + rotation @ local
    target[2] -= min(0.003, height / 4)
    down = np.array([0.0, 0.0, -1.0])
    jaw = np.cross(long, down)
    if np.dot(jaw, [-1.0, 0.0, 0.0]) < 0:
        jaw = -jaw
    frames = [
        np.column_stack([down, sign * jaw, np.cross(down, sign * jaw)]) for sign in (1.0, -1.0)
    ]
    width = float(np.ptp(world_slab @ jaw))
    return (
        target,
        frames,
        {
            "long_axis_world": long.tolist(),
            "jaw_axis_world": jaw.tolist(),
            "midsection_local_m": local.tolist(),
            "midsection_width_m": width,
            "grasp_world_m": target.tolist(),
            "geometry": "collision_mesh_midsection",
        },
    )


def drawer_points_check(
    position,
    rotation,
    points,
    cabinet_pose,
    opening,
    geometry,
    front_tolerance_m=0.0,
    side_tolerance_m=0.0,
    top_tolerance_m=0.0,
):
    """Check transformed collision vertices; report raw margins and applied tolerance."""
    points = np.asarray(points, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or (not len(points))
        or (not np.isfinite(points).all())
    ):
        raise ValueError("Collision points must be a nonempty finite Nx3 array")
    if not np.isfinite(front_tolerance_m) or front_tolerance_m < 0:
        raise ValueError("Front tolerance must be finite and nonnegative")
    if not np.isfinite(side_tolerance_m) or side_tolerance_m < 0:
        raise ValueError("Side tolerance must be finite and nonnegative")
    if not np.isfinite(top_tolerance_m) or top_tolerance_m < 0:
        raise ValueError("Top tolerance must be finite and nonnegative")
    world = points @ np.asarray(rotation, dtype=float).T + np.asarray(position, dtype=float)
    raw = cabinet_pose.to_asset(world, opening)
    (low, high) = (raw.min(axis=0), raw.max(axis=0))
    scale = cabinet_pose.scale
    margins = {
        "front_m": float((low[0] - geometry["cavity_x"][0]) * scale[0]),
        "back_m": float((geometry["cavity_x"][1] - high[0]) * scale[0]),
        "left_m": float((low[1] - geometry["cavity_y"][0]) * scale[1]),
        "right_m": float((geometry["cavity_y"][1] - high[1]) * scale[1]),
        "floor_with_tolerance_m": float((low[2] - geometry["floor_z"]) * scale[2] + 0.01),
        "top_m": float((geometry["wall_top_z"] - high[2]) * scale[2]),
    }
    adjusted = dict(
        margins,
        front_m=margins["front_m"] + front_tolerance_m,
        left_m=margins["left_m"] + side_tolerance_m,
        right_m=margins["right_m"] + side_tolerance_m,
        top_m=margins["top_m"] + top_tolerance_m,
    )
    return {
        "inside": all((value > 0 for value in adjusted.values())),
        "corner_bounds_asset": {"min": low.tolist(), "max": high.tolist()},
        "margins_m": margins,
        "adjusted_margins_m": adjusted,
        "front_tolerance_m": float(front_tolerance_m),
        "side_tolerance_m": float(side_tolerance_m),
        "top_tolerance_m": float(top_tolerance_m),
    }


def drawer_box_check(position, rotation, half, cabinet_pose, opening, geometry):
    """Report conservative fruit-box margins inside the drawer."""
    return drawer_points_check(
        position, rotation, box_corners(half), cabinet_pose, opening, geometry
    )


def convex_slab_cover_spheres(points, rotation, offset, margin=0.002, count=8):
    """Cover an entire convex collision hull by balls enclosing parallel slabs.

    Each slab's vertices consist of original hull vertices plus intersections
    of hull edges with its two cutting planes. A ball enclosing these vertices
    contains the whole convex slab, so the union covers the complete hull,
    including face and interior points. This is not a point-only sphere fit.
    """
    from scipy.spatial import ConvexHull, QhullError

    points = np.asarray(points, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    offset = np.asarray(offset, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 4
        or (not np.isfinite(points).all())
    ):
        raise ValueError("Expected finite 3D convex-hull vertices")
    if (
        rotation.shape != (3, 3)
        or offset.shape != (3,)
        or (not np.isfinite(rotation).all())
        or (not np.isfinite(offset).all())
    ):
        raise ValueError("Invalid sphere frame")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-05) or np.linalg.det(rotation) < 0:
        raise ValueError("Sphere rotation must be proper")
    if (
        isinstance(count, bool)
        or not isinstance(count, (int, np.integer))
        or (not 1 <= count <= 8)
        or (not np.isfinite(margin))
        or (margin < 0)
    ):
        raise ValueError("Expected one to eight balls and nonnegative margin")
    try:
        hull = ConvexHull(points)
    except QhullError as exc:
        raise ValueError("Collision hull must have nonzero 3D volume") from exc
    (_, vectors) = np.linalg.eigh(np.cov(points[hull.vertices].T))
    axis = vectors[:, -1]
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    projected = points @ axis
    boundaries = np.linspace(projected.min(), projected.max(), count + 1)
    edges = np.unique(
        np.sort(
            np.vstack(
                (hull.simplices[:, [0, 1]], hull.simplices[:, [1, 2]], hull.simplices[:, [2, 0]])
            ),
            axis=1,
        ),
        axis=0,
    )
    p0 = points[edges[:, 0]]
    p1 = points[edges[:, 1]]
    t0 = p0 @ axis
    t1 = p1 @ axis
    denominator = t1 - t0
    balls = []
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        vertices = [points[(projected >= lo - 1e-12) & (projected <= hi + 1e-12)]]
        for cut in (lo, hi):
            valid = np.abs(denominator) > 1e-14
            fraction = np.zeros(len(edges))
            fraction[valid] = (cut - t0[valid]) / denominator[valid]
            valid &= (fraction >= -1e-12) & (fraction <= 1 + 1e-12)
            vertices.append(
                p0[valid] + np.clip(fraction[valid], 0, 1)[:, None] * (p1[valid] - p0[valid])
            )
        vertices = np.vstack(vertices)
        if not len(vertices):
            raise ValueError("Empty convex slab")
        center = (vertices.min(0) + vertices.max(0)) / 2
        radius = float(np.linalg.norm(vertices - center, axis=1).max() + margin)
        balls.append([*rotation @ center + offset, radius])
    return np.asarray(balls)


def convex_grid_cover_spheres(points, rotation, offset, margin=0.002, count=8):
    """Conservatively cover convex cells with balls, choosing a compact grid.

    Clip the convex polytope at every cell plane, including all edge/plane
    intersections. Each cell is contained by its vertex-enclosing ball, so
    this retains coverage of faces and interior, not only original vertices.
    """
    from scipy.spatial import ConvexHull, QhullError

    points = np.asarray(points, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    offset = np.asarray(offset, dtype=float)
    if (
        count != 8
        or points.ndim != 2
        or points.shape[1] != 3
        or (len(points) < 4)
        or (not np.isfinite(points).all())
    ):
        raise ValueError("Expected convex 3D points and eight spheres")
    if (
        rotation.shape != (3, 3)
        or offset.shape != (3,)
        or (not np.isfinite(rotation).all())
        or (not np.isfinite(offset).all())
        or (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-05))
        or (np.linalg.det(rotation) < 0)
        or (not np.isfinite(margin))
        or (margin < 0)
    ):
        raise ValueError("Invalid sphere cover transform or margin")
    hull = ConvexHull(points)
    points = points[hull.vertices]
    (_, vectors) = np.linalg.eigh(np.cov(points.T))
    basis = vectors[:, ::-1]
    local = points @ basis
    (low, high) = (local.min(0), local.max(0))

    def clip(vertices, axis, value, above):
        if not len(vertices):
            return vertices
        distances = (vertices[:, axis] - value) * (1 if above else -1)
        inside = distances >= -1e-11
        if inside.all():
            return vertices
        if not inside.any():
            return np.empty((0, 3))
        try:
            h = ConvexHull(vertices)
            faces = h.simplices
            edges = np.unique(
                np.sort(np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1),
                axis=0,
            )
        except QhullError:
            edges = np.array(
                [(i, j) for i in range(len(vertices)) for j in range(i + 1, len(vertices))]
            )
        if not len(edges):
            return vertices[inside]
        (a, b) = (edges[:, 0], edges[:, 1])
        cross = inside[a] != inside[b]
        (a, b) = (a[cross], b[cross])
        if len(a):
            fraction = distances[a] / (distances[a] - distances[b])
            intersections = vertices[a] + fraction[:, None] * (vertices[b] - vertices[a])
            return np.unique(np.round(np.vstack((vertices[inside], intersections)), 12), axis=0)
        return vertices[inside]

    candidates = []
    import itertools

    for divisions in ((4, 2, 1), (2, 4, 1), (2, 2, 2), (8, 1, 1), (1, 8, 1)):
        balls = []
        for cell in itertools.product(*[range(n) for n in divisions]):
            vertices = local
            for axis, n in enumerate(divisions):
                if n == 1:
                    continue
                lo = low[axis] + (high[axis] - low[axis]) * cell[axis] / n
                hi = low[axis] + (high[axis] - low[axis]) * (cell[axis] + 1) / n
                vertices = clip(vertices, axis, lo, True)
                vertices = clip(vertices, axis, hi, False)
                if not len(vertices):
                    break
            if not len(vertices):
                continue
            vertices = vertices @ basis.T
            center = (vertices.min(0) + vertices.max(0)) / 2
            radius = float(np.linalg.norm(vertices - center, axis=1).max() + margin)
            balls.append([*rotation @ center + offset, radius])
        if balls:
            while len(balls) < count:
                balls.append(balls[-1].copy())
            candidates.append(np.asarray(balls))
    if not candidates:
        raise ValueError("No valid convex sphere cover")
    return min(candidates, key=lambda b: (float(b[:, 3].max()), float(b[:, 3].sum())))
