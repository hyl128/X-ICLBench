"""Operations shared by Clean and Hard cabinet controllers."""


class CabinetCapture:

    def define_camera(self, path, optics, translate, orient_wxyz=None, rotate_xyz_deg=None):
        sensor = self.UsdGeom.Camera.Define(self.stage, path)
        xf = self.UsdGeom.Xformable(sensor.GetPrim())
        xf.AddTranslateOp().Set(self.Gf.Vec3d(*translate))
        if orient_wxyz is not None:
            xf.AddOrientOp().Set(
                self.Gf.Quatf(
                    float(orient_wxyz[0]), self.Gf.Vec3f(*[float(v) for v in orient_wxyz[1:]])
                )
            )
        if rotate_xyz_deg is not None:
            xf.AddRotateXYZOp().Set(self.Gf.Vec3f(*[float(v) for v in rotate_xyz_deg]))
        sensor.CreateFocalLengthAttr(float(optics["focal_length"]))
        sensor.CreateHorizontalApertureAttr(float(optics["horizontal_aperture"]))
        sensor.CreateVerticalApertureAttr(float(optics["vertical_aperture"]))
        sensor.CreateClippingRangeAttr(self.Gf.Vec2f(*optics["clipping_range"]))
        return path

    def optics_of(self, c):
        return {
            "resolution": tuple(c["resolution"]),
            "focal_length": float(c["focal_length_mm"]),
            "horizontal_aperture": float(c["horizontal_aperture_mm"]),
            "vertical_aperture": float(c["vertical_aperture_mm"]),
            "clipping_range": tuple(c["clipping_range_m"]),
        }

    def frame_state(self):
        robots = {}
        link_matrices = {}
        for side, ar in self.arms.items():
            bi = ar.body_names.index("link6")
            lp = self.array(ar.data.body_link_pos_w[0, bi])
            quat = self.array(ar.data.body_link_quat_w[0, bi])
            rot = self.t3d.quaternions.quat2mat(quat)
            matrix = self.np.eye(4)
            matrix[:3, :3] = rot
            matrix[:3, 3] = lp
            link_matrices[side] = matrix
            robots[side] = {
                "joint": self.array(ar.data.joint_pos[0])[self.ai],
                "fingers": self.array(ar.data.joint_pos[0])[self.gi],
                "ee_pose": self.np.r_[lp + rot[:, 0] * self.TCP, quat],
                "target": self.array(self.targets[side][0])[self.ai + self.gi],
            }
        camera_matrices = {
            n: link_matrices[s] @ m if s else m for (n, (s, m)) in self.camera_mounts.items()
        }
        return (robots, camera_matrices)

    def snapshot(self, name):
        self.sim.render()
        self.last_rgb = self.read_rgb("cam_head")
        self.imageio.imwrite(self.a.out / "frames" / f"{name}.png", self.last_rgb)
        self.report.setdefault("snapshots", []).append(
            {"file": f"frames/{name}.png", **self.state()}
        )
