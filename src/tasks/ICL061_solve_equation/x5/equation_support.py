"""A single white visual support, with official pads retaining physics/labels."""

import hashlib
from pathlib import Path


def apply_support(stage, geometry, output):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    output = Path(output)
    asset = output / "equation_support.usd"
    support = Usd.Stage.CreateNew(str(asset))
    UsdGeom.SetStageUpAxis(support, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(support, 1.0)
    root = UsdGeom.Xform.Define(support, "/EquationSupport")
    support.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(support, "/EquationSupport/Sheet")
    count = len([n for n in geometry if n.startswith("mat")])
    half_width = ((count - 1) * 0.085 + 0.10) / 2
    mesh.CreatePointsAttr(
        [
            (-half_width, -0.16, 0.7702),
            (half_width, -0.16, 0.7702),
            (half_width, 0.04, 0.7702),
            (-half_width, 0.04, 0.7702),
        ]
    )
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    material = UsdShade.Material.Define(support, "/EquationSupport/White")
    shader = UsdShade.Shader.Define(support, "/EquationSupport/White/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.87, 0.90, 0.92))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    support.GetRootLayer().Save()
    stage.DefinePrim("/World/EquationSupport").GetReferences().AddReference(str(asset.resolve()))
    for name, obj in geometry.items():
        if name.startswith("mat"):
            UsdGeom.Imageable(stage.GetPrimAtPath(str(obj.prim_path))).MakeInvisible()
    return {
        "file": asset.name,
        "sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
        "official_pad_colliders_retained": True,
        "visual_width_m": half_width * 2,
    }
