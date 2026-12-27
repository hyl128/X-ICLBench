"""RoboDojo's native static camera stand, independent of camera calibration."""

import hashlib
from pathlib import Path
import os

ASSET = (
    Path(os.environ.get("ROBODOJO_ASSET_ROOT", "third_party/RoboDojo/Assets"))
    / "Object/RoboDojo/Geometry/camera_stand/00000/object.usd"
)


def add_head_camera_stand(stage, table_top, config=None):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    config = config or {}
    if not config.get("enabled", True):
        return {"enabled": False}
    source = Path(config.get("usd", ASSET))
    if not source.is_file():
        raise FileNotFoundError(source)
    position = [0.0, -0.47, float(table_top)]
    path = "/World/HeadCameraStand"
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(str(source))
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*position))
    xf.AddOrientOp().Set(Gf.Quatf(0.7071067811865476, -0.7071067811865476, 0.0, 0.0))
    xf.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)
        if child.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(child).CreateRigidBodyEnabledAttr(False)
    bounds = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
        .ComputeWorldBound(prim)
        .ComputeAlignedRange()
    )
    if bounds.IsEmpty():
        raise RuntimeError("Camera stand asset contains no visible geometry")
    return {
        "enabled": True,
        "prim_path": path,
        "usd": str(source),
        "asset_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "position_world_m": position,
        "rotation_wxyz": [0.7071067811865476, -0.7071067811865476, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "collision_enabled": False,
        "camera_calibration_changed": False,
        "world_bounds_m": {"min": list(bounds.GetMin()), "max": list(bounds.GetMax())},
        "pose_source": "RoboDojo native Geometry camera_stand; table-relative height",
    }
