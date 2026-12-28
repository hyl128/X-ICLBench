"""Instance-owned cabinet simulation components, extracted from the retained X5 collector."""


class CleanScene:

    def configure_scene(self):
        if self.a.drawer is not None:
            self.a.set = list(self.a.set) + [f"objects.cabinet.drawer_level={self.a.drawer}"]
        self.SC = self.load_from_args(self.a)
        if self.a.gpu is None or self.a.out is None:
            self.p.error("需要 --gpu 和 --out")
        self.a.out = self.a.out.resolve()
        try:
            self.TABLE_APPEARANCE = self.resolve_table(
                self.SC, self.a.table_style, self.a.table_seed
            )
            self.CABINET_APPEARANCE = self.resolve_cabinet(self.SC, self.a.cabinet_color)
        except (ValueError, KeyError) as exc:
            self.exc = exc
            raise SystemExit(f"外观参数错误：{self.exc}")
        self.CAB = self.SC["objects"]["cabinet"]
        self.BLK = self.SC["objects"]["block"]
        self.ROB = self.SC["robots"]
        self.CAM = self.SC["cameras"]
        self.BLOCK_YAW_DEG = float(
            self.BLK.get("rotate_z_deg", 0.0)
            if self.a.block_yaw_deg is None
            else self.a.block_yaw_deg
        )
        if not self.math.isfinite(self.BLOCK_YAW_DEG):
            self.p.error("--block-yaw-deg 必须为有限数值")
        self.BLK["rotate_z_deg"] = self.BLOCK_YAW_DEG
        self._place_setting = (
            self.a.place_local_y
            if self.a.place_local_y is not None
            else self.CAB.get("place_local_y_m", "auto")
        )
        self.PLACE_LOCAL_Y = (
            None if str(self._place_setting).lower() == "auto" else float(self._place_setting)
        )
        if self.PLACE_LOCAL_Y is not None and (not __import__("math").isfinite(self.PLACE_LOCAL_Y)):
            self.p.error("--place-local-y must be auto or finite")
        self.CAB["place_local_y_m"] = "auto" if self.PLACE_LOCAL_Y is None else self.PLACE_LOCAL_Y
        self.MOTION = {
            "post_open_retreat_m": 0.09,
            "waypoint_step_m": 0.02,
            "corridor_tolerance_m": 0.005,
            "gripper_front_clearance_m": 0.02,
            "clear_back_depth_tol_m": 0.03,
            "clear_back_lateral_tol_m": 0.04,
            "clear_back_z_tol_m": 0.05,
            "clear_side_depth_tol_m": 0.04,
            "clear_side_z_tol_m": 0.05,
            "front_envelope_tol_m": 0.06,
            "retreat_session_z_tol_m": 0.05,
            **self.SC.get("t04_motion", {}),
        }
        if any(
            (
                not __import__("math").isfinite(float(v)) or float(v) <= 0
                for v in self.MOTION.values()
            )
        ):
            raise SystemExit("t04_motion 参数必须为有限正数")
        self.DRAWER_LEVEL = int(self.CAB["drawer_level"])
        if self.DRAWER_LEVEL not in (1, 2, 3):
            raise SystemExit("objects.cabinet.drawer_level 只能是 1、2、3")
        self.DRAWER_JOINT = f"joint_{self.DRAWER_LEVEL}"
        self.DRAWER_LINK = f"link_{self.DRAWER_LEVEL}"
        from tasks.ICL053_put_object_cabinet.native.common.pose import CabinetPose

        self.CabinetPose = CabinetPose
        self.CabinetPose(
            self.CAB["pos_xy"],
            0.0,
            self.CAB["rotate_z_deg"],
            self.CAB["scale_xy"],
            self.CAB["scale_z"],
        )
        for self._side, self._arm in self.ROB["arms"].items():
            if (
                max(
                    (
                        abs(x - y)
                        for (x, y) in zip(
                            self._arm["base_quat_wxyz"], [0.70710678, 0, 0, 0.70710678]
                        )
                    )
                )
                > 0.002
            ):
                raise SystemExit(
                    f"T04 目前要求两臂基座朝向为绕 z 转 90°（robots.arms.{self._side}.base_quat_wxyz）"
                )
        self.GRIP_OPEN = float(self.ROB["gripper"]["open"])
        self.GRIP_CLOSE = float(self.ROB["gripper"]["close"])
        self.TCP = float(self.ROB["tcp_offset_m"])

    def spawn_scene(self, native_sim):
        import numpy as np

        self.np = np
        import torch

        self.torch = torch
        import omni.usd

        self.omni = omni
        import isaaclab.sim as sim_utils

        self.sim_utils = sim_utils
        from isaacsim.core.prims import SingleArticulation

        self.SingleArticulation = SingleArticulation
        from isaacsim.core.utils.types import ArticulationAction

        self.ArticulationAction = ArticulationAction
        from pxr import Usd, UsdGeom, UsdPhysics, Gf

        self.Usd = Usd
        self.UsdGeom = UsdGeom
        self.UsdPhysics = UsdPhysics
        self.Gf = Gf
        self.cfg = {
            "T04": {
                "scale": 0.22,
                "scale_z": 0.16,
                "body_mass": 3.0,
                "moving_mass": 0.15,
                "joint": "joint_3",
                "goal": 0.13,
                "stiffness": 300.0,
                "damping": 30.0,
                "force_limit": 30.0,
                "tolerance": 0.01,
            },
            "T20": {
                "scale": 0.3,
                "body_mass": 4.0,
                "moving_mass": 0.4,
                "joint": "joint_0",
                "goal": 1.2,
                "stiffness": 20.0,
                "damping": 2.0,
                "force_limit": 5.0,
                "tolerance": 0.08,
            },
        }[self.a.task]
        self.cfg.update(
            scale=float(self.CAB["scale_xy"]),
            scale_z=float(self.CAB["scale_z"]),
            body_mass=float(self.CAB["body_mass_kg"]),
            moving_mass=float(self.CAB["drawer_mass_kg"]),
            joint=self.DRAWER_JOINT,
        )
        self.fixture_y = float(self.CAB["pos_xy"][1])
        self.report["fixture_translation_world_m"] = [
            float(self.CAB["pos_xy"][0]),
            self.fixture_y,
            0.0,
        ]
        self.report["candidate_parameters"] = self.cfg
        self.report["parameter_status"] = "engineering_test_values_not_measured_real_parameters"
        self.geo = self.json.loads((self.HERE / "out/geometry_v1/geometry.json").read_text())[
            self.a.task
        ]
        self.sim = native_sim.sim
        self.stage = self.omni.usd.get_context().get_stage()
        self.fixture = self.stage.DefinePrim("/World/Fixture", "Xform")
        self.fixture.GetReferences().AddReference(str(self.HERE / self.CAB["usd"]))
        self.x = self.UsdGeom.Xformable(self.fixture)
        self.sz = self.cfg.get("scale_z", self.cfg["scale"])
        self.z = self.table_top_z(self.SC) - self.geo["bounds"]["min"][2] * self.sz + 0.002
        self.cabinet_pose = self.CabinetPose(
            self.CAB["pos_xy"], self.z, self.CAB["rotate_z_deg"], self.cfg["scale"], self.sz
        )
        self.report["cabinet_pose"] = {
            "origin_world_m": self.cabinet_pose.origin.tolist(),
            "yaw_deg": float(self.CAB["rotate_z_deg"]),
            "outward_world": self.cabinet_pose.outward.tolist(),
        }
        self.x.ClearXformOpOrder()
        self.x.AddTranslateOp(opSuffix="candidate").Set(self.Gf.Vec3d(*self.cabinet_pose.origin))
        self.x.AddRotateZOp(opSuffix="candidate").Set(float(self.CAB["rotate_z_deg"]))
        self.x.AddScaleOp(opSuffix="candidate").Set(
            self.Gf.Vec3f(self.cfg["scale"], self.cfg["scale"], self.sz)
        )
        self.base = self.stage.GetPrimAtPath("/World/Fixture/base/visuals")
        if self.base:
            self.base.SetActive(False)
        self.moving = {j["body1"].split("/")[-1] for j in self.geo["joints"]}
        for self.prim in self.Usd.PrimRange(self.fixture):
            if self.prim.HasAPI(self.UsdPhysics.RigidBodyAPI):
                self.mass = self.UsdPhysics.MassAPI.Apply(self.prim)
                self.value = (
                    0.01
                    if self.prim.GetName() == "base"
                    else (
                        self.cfg["moving_mass"]
                        if self.prim.GetName() in self.moving
                        else self.cfg["body_mass"]
                    )
                )
                self.mass.CreateMassAttr(self.value)
                if self.prim.GetName() != "base":
                    self.mass.CreateDiagonalInertiaAttr(self.Gf.Vec3f(0))
            if self.prim.IsA(self.UsdPhysics.PrismaticJoint) or self.prim.IsA(
                self.UsdPhysics.RevoluteJoint
            ):
                if self.prim.IsA(self.UsdPhysics.PrismaticJoint):
                    for self.attr in ["physics:lowerLimit", "physics:upperLimit"]:
                        self.v = self.prim.GetAttribute(self.attr).Get()
                        self.prim.GetAttribute(self.attr).Set(self.v * self.cfg["scale"])
                self.typ = "linear" if self.prim.IsA(self.UsdPhysics.PrismaticJoint) else "angular"
                self.d = self.UsdPhysics.DriveAPI.Apply(self.prim, self.typ)
                self.d.CreateTypeAttr("force")
                self.d.CreateStiffnessAttr(0.0)
                self.d.CreateDampingAttr(
                    float(self.CAB["slide_damping"]) if self.typ == "linear" else 0.0
                )
                self.d.CreateMaxForceAttr(
                    float(self.CAB["slide_max_force"]) if self.typ == "linear" else 0.0
                )
                self.d.CreateTargetPositionAttr(0.0)
        self.floor_geo = self.json.loads((self.HERE / "out/geometry_v2/geometry.json").read_text())[
            "T04"
        ]
        self.xcache = self.UsdGeom.XformCache(self.Usd.TimeCode.Default())
        self.fixture_world = self.xcache.GetLocalToWorldTransform(self.fixture)
        self.report["added_floor_colliders"] = []
        for self.drawer_link in ("link_1", "link_2", "link_3"):
            self.planes = [
                m["bounds"]
                for m in self.floor_geo["mesh_bounds"]
                if f"/{self.drawer_link}/visuals/" in m["path"]
                and m["bounds"]
                and (m["bounds"]["size"][2] < 1e-05)
                and (m["bounds"]["size"][0] > 0.5)
                and (m["bounds"]["size"][1] > 0.5)
            ]
            if not self.planes:
                raise RuntimeError("drawer floor plane not found: " + self.drawer_link)
            self.top = max((pl["max"][2] for pl in self.planes))
            self.floor_lo = self.np.array(
                [
                    max((pl["min"][0] for pl in self.planes)),
                    max((pl["min"][1] for pl in self.planes)),
                    self.top - 0.01 / self.sz,
                ]
            )
            self.floor_hi = self.np.array(
                [
                    min((pl["max"][0] for pl in self.planes)),
                    min((pl["max"][1] for pl in self.planes)),
                    self.top,
                ]
            )
            self.link_path = f"/World/Fixture/{self.drawer_link}"
            self.link_world = self.xcache.GetLocalToWorldTransform(
                self.stage.GetPrimAtPath(self.link_path)
            )
            self.floor_cube = self.UsdGeom.Cube.Define(
                self.stage, self.link_path + "/kn_floor_collider"
            )
            self.floor_cube.CreateSizeAttr(2.0)
            self.fc = (self.floor_lo + self.floor_hi) / 2
            self.fe = (self.floor_hi - self.floor_lo) / 2
            self.floor_local = (
                self.Gf.Matrix4d().SetScale(self.Gf.Vec3d(*self.fe))
                * self.Gf.Matrix4d().SetTranslate(self.Gf.Vec3d(*self.fc))
                * self.fixture_world
                * self.link_world.GetInverse()
            )
            self.UsdGeom.Xformable(self.floor_cube).AddTransformOp().Set(self.floor_local)
            self.UsdPhysics.CollisionAPI.Apply(self.floor_cube.GetPrim())
            self.UsdGeom.Imageable(self.floor_cube).MakeInvisible()
            self.report["added_floor_colliders"].append(
                {
                    "prim": self.link_path + "/kn_floor_collider",
                    "raw_min": self.floor_lo.tolist(),
                    "raw_max": self.floor_hi.tolist(),
                    "world_top_z_m": float(self.z + self.top * self.sz),
                    "world_thickness_m": 0.01,
                }
            )
        if self.TABLE_APPEARANCE["kind"] == "wood":
            from isaaclab.sim.spawners.meshes.meshes_cfg import MeshCuboidCfg

            self.MeshCuboidCfg = MeshCuboidCfg
            self.tc = self.MeshCuboidCfg(
                size=tuple(self.SC["table"]["size"]),
                collision_props=self.sim_utils.CollisionPropertiesCfg(),
            )
        else:
            self.tc = self.sim_utils.CuboidCfg(
                size=tuple(self.SC["table"]["size"]),
                collision_props=self.sim_utils.CollisionPropertiesCfg(),
            )
        self.tc.func("/World/Table", self.tc, translation=tuple(self.SC["table"]["center"]))
        from core.common.table_appearance import apply_table_appearance

        self.apply_table_appearance = apply_table_appearance
        if self.TABLE_APPEARANCE["kind"] == "clean":
            from isaacsim.core.prims import SingleXFormPrim

            self.SingleXFormPrim = SingleXFormPrim
            from core.common.official_environment import apply_table_color

            self.apply_table_color = apply_table_color
            self.report["table_visual"] = self.apply_table_color(
                self.stage,
                "/World/Table",
                tuple(self.TABLE_APPEARANCE["base_color_rgb"]),
                self.SingleXFormPrim("/World/Table"),
            )
            self.report["table_visual"][
                "color_source"
            ] = "configs/scene_common.yml appearance.table_styles[clean]（默认值即她的 CLEAN_TABLE_COLOR_RGB）"
        else:
            self.report["table_visual"] = self.apply_table_appearance(
                self.stage, "/World/Table", self.TABLE_APPEARANCE, self.a.out
            )
        self.report["table_visual"]["requested"] = self.a.table_style
        if self.CABINET_APPEARANCE is not None:
            from tasks.ICL053_put_object_cabinet.native.common.appearance import (
                apply_cabinet_appearance,
            )

            self.report["cabinet_visual"] = apply_cabinet_appearance(
                self.stage, "/World/Fixture", self.CABINET_APPEARANCE, self.a.out
            )
            self.report["cabinet_visual"]["requested"] = (
                self.a.cabinet_color
                if self.a.cabinet_color is not None
                else self.SC["appearance"]["defaults"]["cabinet_color"]
            )
        else:
            self.report["cabinet_visual"] = {
                "style": "original",
                "note": "asset gray texture unchanged",
            }
        print(
            "[APPEARANCE] table",
            self.report["table_visual"].get("style"),
            "cabinet",
            self.report["cabinet_visual"].get("style"),
            flush=True,
        )
        import imageio.v2 as imageio

        self.imageio = imageio
        import transforms3d as t3d

        self.t3d = t3d
        self.repo = self.Path(self.runtime_root)
        self.sys.path.insert(0, str(self.repo))
        from env.global_configs import ASSETS_PATH

        self.ASSETS_PATH = ASSETS_PATH
        from env.scene_manager.objects.ground import Ground

        self.Ground = Ground
        from env.scene_manager.objects.room import Room

        self.Room = Room
        self.environment = self.SC.get("environment", {})
        if self.environment:
            self.room_cfg = dict(self.environment["room"])
            self.room_usd = self.Path(self.ASSETS_PATH) / self.room_cfg.pop("usd")
            self.ground_cfg = dict(self.environment["ground"])
            self.ground_size = float(self.ground_cfg.pop("env_spacing"))
            self.material_dir = (
                self.Path(self.ASSETS_PATH) / "Material" / self.ground_cfg["materials"]["default"]
            )
            if not self.room_usd.is_file() or not list(self.material_dir.glob("*.mdl")):
                raise FileNotFoundError(f"T20 背景资产缺失：{self.room_usd} / {self.material_dir}")
            self.room = self.Room("/World/Room", str(self.room_usd), self.room_cfg)
            self.ground = self.Ground(
                "/World/Ground", self.ground_cfg, env_spacing=self.ground_size
            )
            self.report["environment"] = {
                "room_usd": str(self.room_usd),
                "room": self.room_cfg,
                "ground": self.ground_cfg,
                "ground_size_m": self.ground_size,
                "ground_material_dir": str(self.material_dir),
            }
        from env.robot_manager.robot_config.x5 import get_robot_config

        self.get_robot_config = get_robot_config
        self.robot = self.get_robot_config()
        self.init_joint = dict(self.robot.init_state.joint_pos)
        if self.ROB["init_joint_pos"] is not None:
            self.init_joint.update(
                {f"joint{i + 1}": float(v) for (i, v) in enumerate(self.ROB["init_joint_pos"])}
            )
        self.report["robot_init_joint_pos"] = self.init_joint
        self.arms = {
            side: native_sim.scene[f"robot{index}"] for index, side in enumerate(("left", "right"))
        }
        self.robot_paths = {
            side: str(arm.cfg.prim_path).replace("env_.*", "env_0")
            for side, arm in self.arms.items()
        }
        self.LIGHT = self.light_preset(self.SC)
        self.report["light"] = self.LIGHT
        if self.LIGHT["type"] != "dome":
            raise RuntimeError("目前灯光档位只支持 type: dome")
        if self.LIGHT.get("texture"):
            from env.scene_manager.objects.background import Background

            self.Background = Background
            self.texture = self.Path(self.ASSETS_PATH) / self.LIGHT["texture"]
            if not self.texture.is_file():
                raise FileNotFoundError(self.texture)
            self.background = self.Background(
                "/World/Light",
                {"intensity": float(self.LIGHT["intensity"]), "texture_path": str(self.texture)},
            )
            self.report["light"]["texture_path"] = str(self.texture)
        else:
            self.light = self.sim_utils.DomeLightCfg(intensity=float(self.LIGHT["intensity"]))
            self.light.func("/World/Light", self.light)
        self.block = None
        self.block_scale = float(self.BLK["scale"])
        self.block_half = float(self.BLK["raw_half_extent_m"]) * self.block_scale
        self.report["block"] = {"scale": self.block_scale, "edge_m": 2 * self.block_half}
        if True:
            from env.scene_manager.objects.rigid import RigidObject

            self.RigidObject = RigidObject
            from env.global_configs import OBJECTS_PATH

            self.OBJECTS_PATH = OBJECTS_PATH
            self.block = self.RigidObject(
                prim_path=self.BLK["prim_path"],
                usd_path=f"{self.OBJECTS_PATH}/{self.BLK['usd']}",
                inst_config={
                    "physics": {"type": "rigid", "mass": float(self.BLK["mass_kg"])},
                    "visual": {"color": list(self.BLK["color"])},
                },
                env_origin=[0.0, 0.0, 0.0],
                default_pos=(
                    *self.BLK["pos_xy"],
                    self.table_top_z(self.SC) + self.block_half + 0.002,
                ),
                default_ori=(
                    self.math.cos(self.math.radians(self.BLOCK_YAW_DEG) / 2),
                    0.0,
                    0.0,
                    self.math.sin(self.math.radians(self.BLOCK_YAW_DEG) / 2),
                ),
                scale=(self.block_scale,) * 3,
            )

    def initialize_scene(self):
        if self.block is not None:
            self.block.initialize()
        self.art = self.SingleArticulation("/World/Fixture", name="fixture")
        self.art.initialize()
        self.report["joint_names"] = list(self.art.dof_names)
        self.drawer = self.report["joint_names"].index(self.DRAWER_JOINT)
        self.report["fixture_drives"] = {
            "stiffness": 0,
            "damping_N_s_per_m": float(self.CAB["slide_damping"]),
            "max_force_N": float(self.CAB["slide_max_force"]),
            "note": "damping only = viscous slide friction, no position target",
        }
        self.report["limitations"] = [
            "RoboDojo TaskEnv with task-owned cabinet contact geometry",
            "per-part fixture/other-arm boxes and carried cube sphere cover; not full mesh collision proof",
            "fixture and both robot bodies retain physical collisions",
            "engineering validation, not formal accepted dataset",
        ]
        self.bases = {
            n: self.np.array(self.ROB["arms"][n]["base_pos"], float) for n in ("left", "right")
        }
        self.left = self.arms["left"]
        self.ai = [self.left.joint_names.index(f"joint{i}") for i in range(1, 7)]
        self.gi = [self.left.joint_names.index("joint7"), self.left.joint_names.index("joint8")]
        self.BASE = self.bases["left"]
        self.active_arm = "left"
        for self.ar in self.arms.values():
            self.ar.write_joint_state_to_sim(
                self.ar.data.default_joint_pos.clone(),
                self.torch.zeros_like(self.ar.data.default_joint_pos),
            )
            self.ar.set_joint_position_target(self.ar.data.default_joint_pos.clone())
        self.targets = {n: ar.data.default_joint_pos.clone() for (n, ar) in self.arms.items()}
        self.target = self.targets["left"]
        self.home_q = {
            n: self.array(ar.data.default_joint_pos[0])[self.ai].tolist()
            for (n, ar) in self.arms.items()
        }
        self.phase = "settle"
        self.steps = 0
        self.last_rgb = None
        self.guard_open = False
        self.report["open_guard"] = {"threshold_m": 0.08, "enabled": False, "minimum_m": None}
        (self.a.out / "frames").mkdir()

    def create_planner(self):
        self.initial = float(self.array(self.art.get_joint_positions())[self.drawer])
        self.report["initial_drawer_m"] = self.initial
        if abs(self.initial) > 0.01:
            raise RuntimeError("drawer not initially closed")
        from env.planner_manager.curobo_planner import CuroboPlanner

        self.CuroboPlanner = CuroboPlanner
        self.identity = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        from tasks.ICL053_put_object_cabinet.native.common.collision import DrawerCollisionScene

        self.DrawerCollisionScene = DrawerCollisionScene
        from curobo.scene import Scene

        self.Scene = Scene
        self.detailed_geo = self.json.loads(
            (self.HERE / "out/geometry_v2/geometry.json").read_text()
        )["T04"]
        self.DG = self.drawer_geometry(self.detailed_geo, self.DRAWER_LINK)
        self.report["drawer"] = {
            "level": self.DRAWER_LEVEL,
            "joint": self.DRAWER_JOINT,
            **{k: v for (k, v) in self.DG.items() if k != "handle_bar"},
            "rim_world_z_m": float(self.z + self.DG["rim_z"] * self.sz),
            "floor_world_z_m": float(self.z + self.DG["floor_z"] * self.sz),
        }
        print("[DRAWER]", self.report["drawer"], flush=True)
        self.proxy = self.DrawerCollisionScene(
            self.detailed_geo,
            self.cfg["scale"],
            self.z,
            self.stage,
            self.arms["right"],
            lambda: self.array(self.art.get_joint_positions()).tolist(),
            self.block,
            self.a.out,
            fixture_y=self.fixture_y,
            scale_z=self.sz,
            handle_link=self.DRAWER_LINK,
            handle_visuals=self.DG["handle_visuals"],
            cabinet_pose=self.cabinet_pose,
        )
        self.proxy.block_size = 2 * self.block_half
        self.initial_world = self.proxy.model()
        self.report["planner_collision_inventory"] = {
            "cuboids": len(self.initial_world["cuboid"]),
            "fixture_parts": len(self.proxy.parts),
            "other_arm_links": len(self.proxy.other),
            "threshold_m": 0.08,
        }
        import yaml

        self.yaml = yaml
        self.robot_yaml = self.yaml.safe_load(
            (self.repo / "Assets/Robots/x5/curobo.yml").read_text()
        )
        self.kin = self.robot_yaml["robot_cfg"]["kinematics"]
        self.kin["extra_links"] = {
            "attached_object": {
                "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
                "joint_name": "kn_attach_joint",
                "joint_type": "FIXED",
                "link_name": "attached_object",
                "parent_link_name": "link6",
            }
        }
        self.kin["extra_collision_spheres"] = {"attached_object": 8}
        self.kin["collision_link_names"] = list(self.kin["collision_link_names"]) + [
            "attached_object"
        ]
        self.kin.setdefault("self_collision_ignore", {})["attached_object"] = ["link6"]
        self.kin.setdefault("self_collision_buffer", {})["attached_object"] = 0.0
        self.local_yaml = self.a.out / "x5_carried.yml"
        self.local_yaml.write_text(self.yaml.safe_dump(self.robot_yaml))
        self.planner = self.CuroboPlanner(
            robot_origin_pose=self.identity,
            active_joints_name=[f"joint{i}" for i in range(1, 7)],
            all_joints=[f"joint{i}" for i in range(1, 7)],
            dt=0.004,
            yml_path=str(self.local_yaml),
            table_height=-0.025,
            compute_device="cuda:0",
            scene_model=self.initial_world,
        )
        self.Rbase = self.np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
        self.handle_rot = self.np.column_stack(
            [self.cabinet_pose.inward, [0.0, 0.0, 1.0], -self.cabinet_pose.rotation[:, 1]]
        )
        self.down = self.np.column_stack([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        self.detailed_geo = self.json.loads(
            (self.HERE / "out/geometry_v2/geometry.json").read_text()
        )["T04"]
        self.bounds = self.DG["handle_bar"]
        self.raw_center = (
            self.np.array(self.bounds["min"]) + self.np.array(self.bounds["max"])
        ) / 2
        self.handle0 = self.cabinet_pose.to_world(self.raw_center)
        self.report["scale_experiment"] = {
            "original_scale": 0.27,
            "trial_scale": self.cfg["scale"],
            "trial_scale_z": self.sz,
            "cabinet_height_m": self.geo["bounds"]["size"][2] * self.sz,
            "handle_closed_world_m": self.handle0.tolist(),
            "drawer_limit_m": 0.66 * self.cfg["scale"],
            "unchanged": [
                "robot",
                "block geometry",
                "mass assumptions",
                "8cm guard",
                "collision policy",
            ],
            "source_script_sha256": "6eae5ea24473483806c9177d07bbe5625656124bf4c7a31164e79c3a028b8cd0",
        }
        self.report["moves"] = []
        self.report["skills"] = []
        from curobo._src.collision.attachment_manager import AttachmentManager

        self.AttachmentManager = AttachmentManager
        self.carry_manager = self.AttachmentManager(
            kinematics=self.planner.motion_planner.kinematics,
            scene_collision=None,
            device_cfg=self.planner.device_cfg,
        )
        self.carried = False
        self.carry_relative = None
        self.carry_rotation = None
        self.prepared_return_home = None
        self.clearance_anchor = None
