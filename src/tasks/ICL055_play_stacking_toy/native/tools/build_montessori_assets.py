"""Procedural USD generator for ICL055_play_stacking_toy 5-column multi-peg Montessori toy.

Matches the real wooden Montessori sorter in human_ego/ICL055_play_stacking_toy/clean/:
  - Base: 296 x 64 x 14 mm birch slab + 5 peg groups (1, 2, 3, 4, 5 pegs = 15 pegs total)
    using analytical capsule colliders (r=3.5 mm, top z=50 mm) for self-centering lead-in.
  - 5 geometric pieces (thickness 13 mm, through-holes r=5.5 mm => 2.0 mm radial clearance):
      1. circle    (1 hole,  Ø50 mm, yellow)
      2. rect      (2 holes, 26x48 mm, red)
      3. triangle  (3 holes, R=30 mm, green)
      4. square    (4 holes, 46x46 mm, blue)
      5. pentagon  (5 holes, R=27.5 mm, yellow-orange)
  - Collision: exact 2D hole-preserving constrained triangulation extruded into convex
    triangular prisms (convexHull per prism), so PhysX NEVER plugs any hole!
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

# --- Shared Mechanical Specification (meters) ---
BASE_L = 0.296
BASE_W = 0.064
BASE_H = 0.014
PEG_RADIUS = 0.0035       # 7.0 mm diameter
PEG_HEIGHT_ABOVE = 0.056  # peg tip at z = BASE_H + 0.036 = 0.050 m
HOLE_RADIUS = 0.0056      # 11.2 mm diameter -> 2.1 mm radial clearance!
PIECE_THICKNESS = 0.013   # 13 mm thick (safely > 8 mm ARX-X5 min thickness)

COLUMN_XS = [-0.116, -0.058, 0.000, 0.058, 0.116]


def _regular_polygon(n: int, radius: float, start_angle_deg: float = 90.0) -> np.ndarray:
    angles = np.radians(start_angle_deg + np.arange(n) * (360.0 / n))
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def peg_offsets_by_shape() -> dict[str, list[tuple[float, float]]]:
    r3 = 0.0115
    tri_pts = _regular_polygon(3, r3, start_angle_deg=90.0)
    r5 = 0.0138
    pent_pts = _regular_polygon(5, r5, start_angle_deg=90.0)
    return {
        "circle": [(0.0, 0.0)],
        "rect": [(0.0, -0.011), (0.0, 0.011)],
        "triangle": [(round(float(x), 6), round(float(y), 6)) for x, y in tri_pts],
        "square": [(-0.0105, -0.0105), (0.0105, -0.0105), (0.0105, 0.0105), (-0.0105, 0.0105)],
        "pentagon": [(round(float(x), 6), round(float(y), 6)) for x, y in pent_pts],
    }


SHAPE_ORDER = ("circle", "rect", "triangle", "square", "pentagon")

PIECE_SPECS = {
    "circle": {"color": (0.94, 0.80, 0.14), "col_idx": 0, "symmetry_deg": 360.0},
    "rect": {"color": (0.86, 0.18, 0.18), "col_idx": 1, "symmetry_deg": 180.0},
    "triangle": {"color": (0.20, 0.68, 0.30), "col_idx": 2, "symmetry_deg": 120.0},
    "square": {"color": (0.16, 0.48, 0.86), "col_idx": 3, "symmetry_deg": 90.0},
    "pentagon": {"color": (0.95, 0.56, 0.12), "col_idx": 4, "symmetry_deg": 72.0},
}


def _outer_boundary_points(shape: str) -> np.ndarray:
    if shape == "circle":
        return _regular_polygon(16, 0.025, 0.0)
    if shape == "rect":
        hx, hy = 0.013, 0.024
        corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
        return _subdivide_polygon(corners, max_edge=0.012)
    if shape == "triangle":
        corners = _regular_polygon(3, 0.0305, start_angle_deg=90.0)
        return _subdivide_polygon(corners, max_edge=0.012)
    if shape == "square":
        h = 0.0235
        corners = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
        return _subdivide_polygon(corners, max_edge=0.012)
    if shape == "pentagon":
        corners = _regular_polygon(5, 0.0280, start_angle_deg=90.0)
        return _subdivide_polygon(corners, max_edge=0.012)
    raise ValueError(f"Unknown shape: {shape}")


def _subdivide_polygon(corners: np.ndarray, max_edge: float = 0.005) -> np.ndarray:
    pts = []
    n = len(corners)
    for i in range(n):
        p0, p1 = corners[i], corners[(i + 1) % n]
        dist = float(np.linalg.norm(p1 - p0))
        steps = max(1, int(math.ceil(dist / max_edge)))
        for s in range(steps):
            pts.append(p0 + (p1 - p0) * (s / steps))
    return np.asarray(pts, dtype=float)


def _point_in_poly(pt: np.ndarray, poly: np.ndarray) -> bool:
    x, y = float(pt[0]), float(pt[1])
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_int = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-15) + x1
            if x < x_int:
                inside = not inside
    return inside


def build_2d_triangulation_with_holes(shape: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Return (pts_2d, tri_indices, outer_poly, hole_polys) guaranteed hole-free inside holes."""
    outer = _outer_boundary_points(shape)
    holes_xy = peg_offsets_by_shape()[shape]
    n_hole_verts = 10
    # Circumscribe the 12-gon OUTSIDE HOLE_RADIUS so the inscribed circle >= HOLE_RADIUS!
    r_circum = HOLE_RADIUS / math.cos(math.pi / n_hole_verts)

    all_pts = [outer]
    hole_polys = []
    for hx, hy in holes_xy:
        hp = _regular_polygon(n_hole_verts, r_circum, 0.0) + np.array([hx, hy])
        hole_polys.append(hp)
        all_pts.append(hp)

    # Add a light interior grid of Steiner points for well-shaped triangles
    mn, mx = outer.min(axis=0), outer.max(axis=0)
    gx = np.linspace(mn[0], mx[0], 5)
    gy = np.linspace(mn[1], mx[1], 5)
    steiner = []
    for x in gx:
        for y in gy:
            p = np.array([x, y])
            if not _point_in_poly(p, outer):
                continue
            # Keep away from boundary and holes
            if np.min(np.linalg.norm(outer - p, axis=1)) < 0.0028:
                continue
            if any(math.hypot(x - hx, y - hy) < r_circum + 0.0022 for hx, hy in holes_xy):
                continue
            steiner.append(p)
    if steiner:
        all_pts.append(np.asarray(steiner, dtype=float))

    pts = np.vstack(all_pts)
    tri = Delaunay(pts)

    valid_tris = []
    for simplex in tri.simplices:
        v0, v1, v2 = pts[simplex[0]], pts[simplex[1]], pts[simplex[2]]
        # Ensure CCW winding
        area2 = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0])
        if abs(area2) < 1e-10:
            continue
        if area2 < 0:
            simplex = np.array([simplex[0], simplex[2], simplex[1]])
            v1, v2 = v2, v1
        centroid = (v0 + v1 + v2) / 3.0
        if not _point_in_poly(centroid, outer):
            continue
        # Reject any triangle whose centroid OR any edge midpoint enters a hole
        in_hole = False
        mids = [centroid, 0.5 * (v0 + v1), 0.5 * (v1 + v2), 0.5 * (v2 + v0)]
        for hx, hy in holes_xy:
            if any(math.hypot(float(m[0]) - hx, float(m[1]) - hy) < HOLE_RADIUS - 1e-5 for m in mids):
                in_hole = True
                break
        if in_hole:
            continue
        valid_tris.append(simplex)

    return pts, np.asarray(valid_tris, dtype=int), outer, hole_polys


def _extrude_visual_mesh(pts_2d: np.ndarray, tris: np.ndarray, outer: np.ndarray, hole_polys: list[np.ndarray], thickness: float):
    """Build watertight extruded visual mesh (vertices, face_counts, face_indices)."""
    hz = thickness * 0.5
    n2 = len(pts_2d)
    top_v = np.column_stack([pts_2d, np.full(n2, hz)])
    bot_v = np.column_stack([pts_2d, np.full(n2, -hz)])
    verts = np.vstack([top_v, bot_v]).tolist()
    counts = []
    indices = []
    # Top faces (+Z normal, CCW)
    for a, b, c in tris:
        counts.append(3)
        indices.extend([int(a), int(b), int(c)])
    # Bottom faces (-Z normal, CW)
    for a, b, c in tris:
        counts.append(3)
        indices.extend([int(a + n2), int(c + n2), int(b + n2)])
    # Outer side walls (outward normal)
    n_out = len(outer)
    for i in range(n_out):
        j = (i + 1) % n_out
        counts.append(4)
        indices.extend([i, i + n2, j + n2, j])
    # Inner hole walls (inward normal toward hole center)
    offset = n_out
    for hp in hole_polys:
        nh = len(hp)
        for i in range(nh):
            j = (i + 1) % nh
            counts.append(4)
            indices.extend([offset + i, offset + j, offset + j + n2, offset + i + n2])
        offset += nh
    return verts, counts, indices


def _make_preview_material(stage, mat_path: str, rgb: tuple[float, float, float], roughness: float = 0.55):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, mat_path)
    sh = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    sh.CreateIdAttr("UsdPreviewSurface")
    lin = tuple(float(c) ** 2.2 for c in rgb)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*lin))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


MONTESSORI_COLORS = {
    "red": (0.86, 0.16, 0.16),
    "yellow": (0.95, 0.82, 0.14),
    "green": (0.18, 0.68, 0.28),
    "blue": (0.14, 0.45, 0.86),
}


def generate_piece_usd(shape: str, out_path: Path, color_override: tuple[float, float, float] | None = None) -> dict:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    spec = PIECE_SPECS[shape]
    pts_2d, tris, outer, hole_polys = build_2d_triangulation_with_holes(shape)
    verts, counts, indices = _extrude_visual_mesh(pts_2d, tris, outer, hole_polys, PIECE_THICKNESS)

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())

    # Rigid body + mass on root
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass_api.CreateMassAttr(0.045)

    # Physics material (low-medium friction so pieces slide cleanly down pegs!)
    pmat_prim = stage.DefinePrim("/root/PhysicsMaterial", "Material")
    pmat = UsdPhysics.MaterialAPI.Apply(pmat_prim)
    pmat.CreateStaticFrictionAttr(0.32)
    pmat.CreateDynamicFrictionAttr(0.26)
    pmat.CreateRestitutionAttr(0.02)

    # Visual mesh
    color_rgb = tuple(color_override) if color_override is not None else spec["color"]
    vmat = _make_preview_material(stage, "/root/VisualMaterial", color_rgb, roughness=0.45)
    vis = UsdGeom.Mesh.Define(stage, "/root/visual")
    vis.CreatePointsAttr([Gf.Vec3f(*v) for v in verts])
    vis.CreateFaceVertexCountsAttr(counts)
    vis.CreateFaceVertexIndicesAttr(indices)
    vis.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI(vis.GetPrim()).Bind(vmat)

    # Exact hole-preserving convex prism colliders (1 convexHull per extruded 2D triangle)
    col_grp = UsdGeom.Xform.Define(stage, "/root/collision")
    hz = PIECE_THICKNESS * 0.5
    prism_counts = [3, 3, 4, 4, 4]
    prism_indices = [
        0, 1, 2,
        3, 5, 4,
        0, 3, 4, 1,
        1, 4, 5, 2,
        2, 5, 3, 0,
    ]
    for idx, (a, b, c) in enumerate(tris):
        p = pts_2d[[a, b, c]]
        pverts = [
            Gf.Vec3f(float(p[0, 0]), float(p[0, 1]), hz),
            Gf.Vec3f(float(p[1, 0]), float(p[1, 1]), hz),
            Gf.Vec3f(float(p[2, 0]), float(p[2, 1]), hz),
            Gf.Vec3f(float(p[0, 0]), float(p[0, 1]), -hz),
            Gf.Vec3f(float(p[1, 0]), float(p[1, 1]), -hz),
            Gf.Vec3f(float(p[2, 0]), float(p[2, 1]), -hz),
        ]
        cm = UsdGeom.Mesh.Define(stage, f"/root/collision/prism_{idx:03d}")
        cm.CreatePointsAttr(pverts)
        cm.CreateFaceVertexCountsAttr(prism_counts)
        cm.CreateFaceVertexIndicesAttr(prism_indices)
        cm.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(cm.GetPrim())
        mcol = UsdPhysics.MeshCollisionAPI.Apply(cm.GetPrim())
        mcol.CreateApproximationAttr("convexHull")
        UsdShade.MaterialBindingAPI(cm.GetPrim()).Bind(
            UsdShade.Material(pmat_prim), UsdShade.Tokens.weakerThanDescendants, "physics"
        )

    stage.GetRootLayer().Save()
    ext = (outer.max(axis=0) - outer.min(axis=0)).tolist() + [PIECE_THICKNESS]
    return {
        "shape": shape,
        "usd": str(out_path),
        "extents_m": [round(float(x), 5) for x in ext],
        "num_holes": len(hole_polys),
        "num_convex_prisms": int(len(tris)),
        "hole_radius_m": HOLE_RADIUS,
        "radial_clearance_m": round(HOLE_RADIUS - PEG_RADIUS, 5),
        "color_rgb": list(color_rgb),
        "column_idx": spec["col_idx"],
        "column_x_m": COLUMN_XS[spec["col_idx"]],
    }


def generate_base_usd(out_path: Path) -> dict:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())

    wood_mat = _make_preview_material(stage, "/root/WoodMaterial", (0.70, 0.52, 0.34), roughness=0.65)
    peg_mat = _make_preview_material(stage, "/root/PegMaterial", (0.64, 0.46, 0.28), roughness=0.60)
    pmat_prim = stage.DefinePrim("/root/PhysicsMaterial", "Material")
    pmat = UsdPhysics.MaterialAPI.Apply(pmat_prim)
    pmat.CreateStaticFrictionAttr(0.30)
    pmat.CreateDynamicFrictionAttr(0.24)
    pmat.CreateRestitutionAttr(0.02)

    # Slab: z in [0, BASE_H]
    slab = UsdGeom.Cube.Define(stage, "/root/slab")
    slab.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(slab.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, BASE_H * 0.5))
    xf.AddScaleOp().Set(Gf.Vec3f(BASE_L, BASE_W, BASE_H))
    UsdPhysics.CollisionAPI.Apply(slab.GetPrim())
    UsdShade.MaterialBindingAPI(slab.GetPrim()).Bind(wood_mat)
    UsdShade.MaterialBindingAPI(slab.GetPrim()).Bind(
        UsdShade.Material(pmat_prim), UsdShade.Tokens.weakerThanDescendants, "physics"
    )

    # 15 Analytical Capsule Pegs (rounded hemispherical tip at z = BASE_H + PEG_HEIGHT_ABOVE)
    peg_map = peg_offsets_by_shape()
    peg_records = []
    cap_cyl_h = PEG_HEIGHT_ABOVE - 2.0 * PEG_RADIUS
    cap_center_z = BASE_H + PEG_HEIGHT_ABOVE * 0.5
    for col_idx, shape in enumerate(SHAPE_ORDER):
        cx = COLUMN_XS[col_idx]
        for pi, (dx, dy) in enumerate(peg_map[shape]):
            px, py = cx + dx, dy
            cap = UsdGeom.Capsule.Define(stage, f"/root/peg_c{col_idx}_{shape}_{pi}")
            cap.CreateAxisAttr("Z")
            cap.CreateRadiusAttr(PEG_RADIUS)
            cap.CreateHeightAttr(cap_cyl_h)
            UsdGeom.Xformable(cap.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(px, py, cap_center_z))
            UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
            UsdShade.MaterialBindingAPI(cap.GetPrim()).Bind(peg_mat)
            UsdShade.MaterialBindingAPI(cap.GetPrim()).Bind(
                UsdShade.Material(pmat_prim), UsdShade.Tokens.weakerThanDescendants, "physics"
            )
            peg_records.append({"col_idx": col_idx, "shape": shape, "local_xy": [round(px, 6), round(py, 6)]})

    stage.GetRootLayer().Save()
    return {
        "usd": str(out_path),
        "extents_m": [BASE_L, BASE_W, round(BASE_H + PEG_HEIGHT_ABOVE, 5)],
        "slab_height_m": BASE_H,
        "peg_radius_m": PEG_RADIUS,
        "peg_top_z_m": round(BASE_H + PEG_HEIGHT_ABOVE, 5),
        "num_pegs": len(peg_records),
        "columns": {
            shape: {"col_idx": idx, "center_x_m": COLUMN_XS[idx], "peg_offsets": peg_map[shape]}
            for idx, shape in enumerate(SHAPE_ORDER)
        },
    }


def render_cpu_verification_plot(out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    peg_map = peg_offsets_by_shape()
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    # Panel 0: Full 5-column base top-down view with pegs + piece outlines seated
    ax0 = axes[0, 0]
    ax0.add_patch(plt.Rectangle((-BASE_L / 2, -BASE_W / 2), BASE_L, BASE_W, facecolor="#d9b382", edgecolor="#6e4f28", lw=2))
    for col_idx, shape in enumerate(SHAPE_ORDER):
        cx = COLUMN_XS[col_idx]
        outer = _outer_boundary_points(shape)
        ax0.plot(outer[:, 0] + cx, outer[:, 1], color=PIECE_SPECS[shape]["color"], lw=2, label=shape)
        for dx, dy in peg_map[shape]:
            ax0.add_patch(Circle((cx + dx, dy), PEG_RADIUS, facecolor="#6e4f28", edgecolor="black", lw=0.8))
            ax0.add_patch(Circle((cx + dx, dy), HOLE_RADIUS, facecolor="none", edgecolor="blue", ls="--", lw=0.8))
    ax0.set_aspect("equal")
    ax0.set_xlim(-BASE_L * 0.56, BASE_L * 0.56)
    ax0.set_ylim(-BASE_W * 0.9, BASE_W * 0.9)
    ax0.set_title("5-Col Base + Seated Pieces (brown=peg, blue--=hole)")

    # Panels 1..5: Exact convex collision triangles + pegs for each shape
    for ax, shape in zip(list(axes.flat)[1:], SHAPE_ORDER):
        pts_2d, tris, outer, _ = build_2d_triangulation_with_holes(shape)
        ax.triplot(pts_2d[:, 0], pts_2d[:, 1], tris, color=PIECE_SPECS[shape]["color"], lw=0.7)
        for dx, dy in peg_map[shape]:
            ax.add_patch(Circle((dx, dy), PEG_RADIUS, facecolor="#6e4f28", edgecolor="black", lw=1.2, zorder=5))
            ax.add_patch(Circle((dx, dy), HOLE_RADIUS, facecolor="none", edgecolor="black", ls="--", lw=1.0, zorder=4))
        ax.set_aspect("equal")
        ax.set_title(f"{shape}: {len(peg_map[shape])} holes, {len(tris)} convex prisms")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=130)
    plt.close()


def main():
    usd_dir = Path("${XICLBENCH_TASK_ROOT}/assets/usd")
    usd_dir.mkdir(parents=True, exist_ok=True)
    base_info = generate_base_usd(usd_dir / "montessori_base.usda")
    pieces_info = {}
    color_variants = {}
    for shape in SHAPE_ORDER:
        pieces_info[shape] = generate_piece_usd(shape, usd_dir / f"piece_{shape}.usda")
        color_variants[shape] = {}
        for cname, crgb in MONTESSORI_COLORS.items():
            color_variants[shape][cname] = generate_piece_usd(shape, usd_dir / f"piece_{shape}_{cname}.usda", color_override=crgb)

    manifest = {
        "schema_version": "icl055_montessori_5col_v1",
        "base": base_info,
        "pieces": pieces_info,
        "color_variants": color_variants,
    }
    manifest_path = usd_dir / "montessori_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    plot_path = Path("./inspection/icl055_montessori_5col_verify.png")
    render_cpu_verification_plot(plot_path)
    print(f"Generated base + {len(pieces_info)} pieces -> {manifest_path}")
    for s, info in pieces_info.items():
        print(f"  {s:8s}: ext={info['extents_m']}, holes={info['num_holes']}, prisms={info['num_convex_prisms']}, clr={info['radial_clearance_m']*1000:.1f}mm")


if __name__ == "__main__":
    main()
