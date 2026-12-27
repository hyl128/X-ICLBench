"""Operations shared by Clean and Hard cabinet controllers."""


class CabinetCollision:

    def array(self, v):
        return v.detach().cpu().numpy() if hasattr(v, "detach") else self.np.asarray(v)

    def drawer_geometry(self, geo, link):
        ms = [
            (int(m["path"].split("/visuals/visual_")[1].split("/")[0]), m["bounds"])
            for m in geo["mesh_bounds"]
            if f"/{link}/visuals/visual_" in m["path"] and m["bounds"]
        ]
        handle = [(i, b) for (i, b) in ms if b["min"][0] < -0.44]
        bar = [b for (i, b) in handle if b["size"][1] > 0.5]
        panel = [
            b
            for (i, b) in ms
            if b["max"][0] < -0.38 and b["min"][0] > -0.44 and (b["size"][1] > 0.8)
        ]
        inner = [
            b
            for (i, b) in ms
            if abs(b["min"][0] + 0.3854) < 0.002 and b["max"][0] < -0.36 and (b["size"][1] > 0.7)
        ]
        floors = [
            b
            for (i, b) in ms
            if b["size"][2] < 1e-05 and b["size"][0] > 0.5 and (b["size"][1] > 0.5)
        ]
        if not (
            len(handle) == 3
            and len(bar) == 1
            and (len(panel) == 1)
            and (len(inner) == 1)
            and floors
        ):
            raise RuntimeError(f"{link} 的抽屉网格识别失败")
        skip = {id(b) for (i, b) in handle} | {id(panel[0])}
        return {
            "link": link,
            "handle_visuals": sorted((i for (i, b) in handle)),
            "handle_bar": bar[0],
            "rim_z": panel[0]["max"][2],
            "front_panel_x": panel[0]["min"][0],
            "inner_front_x": inner[0]["max"][0],
            "floor_z": max((b["max"][2] for b in floors)),
            "wall_top_z": max((b["max"][2] for (i, b) in ms if id(b) not in skip)),
            "cavity_x": [max((b["min"][0] for b in floors)), min((b["max"][0] for b in floors))],
            "cavity_y": [max((b["min"][1] for b in floors)), min((b["max"][1] for b in floors))],
        }

    def detach_collision(self):
        self.carry_manager.detach("attached_object")
        self.carried = False
        self.proxy.carried = False
        self.report.setdefault("attachment", {})["detached"] = True
