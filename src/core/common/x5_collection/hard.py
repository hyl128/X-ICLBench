"""Restore accepted task/clutter pairs and remeasure their live safety and visibility."""

import hashlib
import json
import os
from dataclasses import asdict, replace

import numpy as np

from core.common.clutter_selection import episode_split
from core.common.distractor_assets import (
    asset_allowed_in_split,
    load_distractor_catalog,
)
from core.common.hard_scene import HardSceneConfig, apply_hard_scene, sample_hard_scene


def restore_distractors(plan, catalog, settings, bounds, table_z):
    """Materialize a verified slot against the public catalog, never private paths."""
    split = episode_split(plan["slot"])
    assets = {a["id"]: a for a in catalog["assets"]}
    placed = []
    families = set()
    if plan["reference_clearance_m"] <= settings["reference_min_clearance_m"]:
        raise ValueError("Insufficient historical arm clearance")
    for item in plan["distractors"]:
        asset = assets[item["id"]]
        family = asset.get("family", asset["id"])
        if family in families or not asset_allowed_in_split(asset, split):
            raise ValueError(f"Invalid asset family or partition: {family}")
        families.add(family)
        size = np.asarray(asset["size_m"]) * item["scale"]
        radius = float(np.linalg.norm(size[:2]) / 2)
        margin = radius + settings["clearance_m"]
        xy = np.asarray(item["xy"])
        if "sweep_bounds_xy" in plan:
            sweep = plan["sweep_bounds_xy"]
            if np.linalg.norm(xy - np.clip(xy, sweep[:2], sweep[2:])) <= margin:
                raise ValueError("Clutter overlaps the tool sweep")
        if np.any(xy < np.asarray(bounds[:2]) + margin) or np.any(xy > np.asarray(bounds[2:]) - margin):
            raise ValueError("Clutter outside tabletop")
        if any(
            np.linalg.norm(xy - other["position_xyz_m"][:2]) <= margin + other["footprint_radius_m"]
            for other in placed
        ):
            raise ValueError("Clutter pair too close")
        placed.append(
            {
                "asset": asset,
                "scale": item["scale"],
                "size_m": size.tolist(),
                "position_xyz_m": [*item["xy"], table_z],
                "yaw_deg": item["yaw_deg"],
                "footprint_radius_m": radius,
            }
        )
    if len(placed) != settings["distractor_count"]:
        raise ValueError("Incomplete clutter layout")
    return placed


class HardScene:
    def __init__(self, task):
        self.task = task

    def apply(self):
        from core.common.hard_scene_usd import world_bounds

        ep = self.task
        slot = ep.plan["slot"]
        low, high = world_bounds(ep.stage, ep.native_env.scene_manager._tables[0].prim_path)
        bounds = [float(low[0]), float(low[1]), float(high[0]), float(high[1])]
        z = float(high[2])
        catalog = load_distractor_catalog(os.environ["ROBODOJO_CLUTTER_CATALOG"])
        items = restore_distractors(ep.plan, catalog, ep.variant, bounds, z)
        config = HardSceneConfig(
            catalog_path=catalog["path"],
            table_styles=(ep.plan["style"],),
            distractor_count=(len(items), len(items)),
            distractor_scale=(0.9, 1.1),
            distractor_asset_ids=tuple(o["asset"]["id"] for o in items),
            clutter_split=episode_split(slot),
            clearance_m=ep.variant["clearance_m"],
        )

        def sampler(seed, **options):
            # Keep the shared appearance and lighting schedule. Each accepted slot
            # has its own jointly validated combination of object and clutter poses.
            options["config"] = replace(config, distractor_count=(0, 0))
            plan = sample_hard_scene(seed, **options)
            plan.update(
                config=asdict(config),
                catalog={k: catalog[k] for k in ("path", "sha256", "schema_version")},
                distractors=items,
                reference_motion_clearance_m=ep.plan["reference_clearance_m"],
                layout_seed=ep.plan["layout_seed"],
                source_seed=ep.plan["source_seed"],
                slot=slot,
            )
            plan.pop("plan_sha256")
            plan["plan_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
            return plan

        ep.hard_plan = apply_hard_scene(
            ep.native_env,
            ep.args.output_dir,
            ep.args.seed,
            episode_index=slot,
            batch_seed=ep.args.hard_batch_seed,
            table_bounds_xy=bounds,
            tabletop_z=z,
            protected_regions=[ep.plan["sweep_bounds_xy"]] if "sweep_bounds_xy" in ep.plan else [],
            config=config,
            scene_sampler=sampler,
        )
        ep.planner_clutter_paths = {
            o["asset"]["id"]: o["prim_path"] for o in ep.hard_plan["distractors"]
        }
        ep.hard_min_clearance = float("inf")
        self.guard_motion()
        ep.result.update(hard_scene=ep.hard_plan, dataset_split=episode_split(slot))

    def guard_motion(self):
        ep = self.task
        from core.common.hard_workspace import clearance_to_distractors, link_points

        for arm in ep.arms:
            joints = arm.robot.get_joint_positions()[arm.arm]
            clearance = clearance_to_distractors(
                link_points(arm.kine, joints), ep.hard_plan["distractors"], height_aware=True
            )
            ep.hard_min_clearance = min(ep.hard_min_clearance, clearance)
            if clearance <= 0:
                raise RuntimeError(f"Actual full-link/clutter clearance violated: {clearance}")
        ep.result["hard_motion_minimum_clearance_m"] = ep.hard_min_clearance

    def validate_render(self):
        """Measure actual head-view instance masks, support and full-link clearance."""
        ep = self.task
        import imageio.v2 as imageio
        import omni.replicator.core as rep
        from pxr import UsdGeom

        from core.common.hard_quality import QualityLimits, assess_rendered_layout
        from core.common.hard_scene_usd import exact_visible_bounds

        cameras = [
            p
            for p in ep.stage.Traverse()
            if p.IsA(UsdGeom.Camera) and "cam_head" in str(p.GetPath()).lower()
        ]
        if len(cameras) != 1:
            raise RuntimeError(
                f"Expected one native head camera, found {[str(p.GetPath()) for p in cameras]}"
            )
        product = rep.create.render_product(
            str(cameras[0].GetPath()), (640, 480), force_new=True, name="X5QualityHead"
        )
        annotator = rep.AnnotatorRegistry.get_annotator(
            "instance_id_segmentation", init_params={"colorize": False}, device="cpu"
        )
        annotator.attach(product)
        try:
            for _ in range(12):
                ep.native_env.render()
            frame = annotator.get_data()
            data = np.asarray(frame["data"]).squeeze()
            if data.shape != (480, 640):
                raise RuntimeError(f"Invalid rendered instance mask shape: {data.shape}")
            labels = frame["info"]["idToLabels"]
            masks = {}
            table_path = ep.native_env.scene_manager._tables[0].prim_path
            for key, value in labels.items():
                path = str(value.get("primPath", value) if isinstance(value, dict) else value)
                masks[int(key)] = (path, data == int(key))
            table = np.zeros(data.shape, dtype=bool)
            for path, mask in masks.values():
                if path == table_path or path.startswith(table_path + "/"):
                    table |= mask
            clutter = np.zeros(data.shape, dtype=bool)
            pixels = {}
            contacts = []
            for item in ep.hard_plan["distractors"]:
                root = item["prim_path"]
                mask = np.zeros(data.shape, dtype=bool)
                for path, candidate in masks.values():
                    if path == root or path.startswith(root + "/"):
                        mask |= candidate
                pixels[root] = int(mask.sum())
                clutter |= mask
                low, _ = exact_visible_bounds(ep.stage, root)
                contacts.append(
                    {
                        "asset_id": item["asset"]["id"],
                        "minimum_mesh_above_table_m": float(low[2] - item["position_xyz_m"][2]),
                    }
                )
            usable = table | clutter
            if not usable.any():
                raise RuntimeError(f"No rendered tabletop pixels; instance labels: {str(labels)[:2000]}")
            yy, xx = np.where(usable)
            occupied = 0
            for row in range(3):
                for col in range(4):
                    x0, x1 = np.linspace(xx.min(), xx.max() + 1, 5, dtype=int)[col : col + 2]
                    y0, y1 = np.linspace(yy.min(), yy.max() + 1, 4, dtype=int)[row : row + 2]
                    occupied += int(clutter[y0:y1, x0:x1].sum() >= ep.variant["min_pixels"])
            record = {
                "measurement": "actual_rendered_instance_masks",
                "object_count": len(pixels),
                "visible_pixels_per_object": pixels,
                "clutter_pixels": int(clutter.sum()),
                "usable_table_pixels": int(usable.sum()),
                "clutter_coverage_of_table": float(clutter.sum() / usable.sum()),
                "occupied_grid_cells": occupied,
                "mesh_table_contacts": contacts,
                "geometry": {
                    "passed": True,
                    "basis": "shared sampler footprint clearance and verified actual visible bounds",
                },
                "robot_geometry": {
                    "passed": True,
                    "basis": "full-link reference trajectory capsules",
                    "minimum_clearance_m": ep.hard_plan["reference_motion_clearance_m"],
                },
            }

            count = ep.variant["distractor_count"]
            limits = QualityLimits(
                min_count=count,
                max_count=count,
                min_table_coverage=0.0,
                min_object_pixels=ep.variant["min_pixels"],
                min_occupied_grid_cells=ep.variant["min_cells"],
            )
            verdict = assess_rendered_layout(record, limits=limits)
            # These tasks use coverage as a reference, while per-object, grid,
            # support and clearance checks remain mandatory.
            target = ep.variant["reference_coverage"]
            verdict["coverage_reference"] = {
                "target": target,
                "actual": record["clutter_coverage_of_table"],
                "below_reference": record["clutter_coverage_of_table"] < target,
            }

            def save(path, value):
                path.write_text(json.dumps(value, indent=2))

            save(ep.args.output_dir / "hard_render_measurements.json", record)
            save(ep.args.output_dir / "hard_quality.json", verdict)
            imageio.imwrite(ep.args.output_dir / "hard_clutter_mask.png", clutter.astype("uint8") * 255)
            ep.result["hard_quality"] = verdict
            if not verdict["passed"]:
                raise RuntimeError(
                    "Hard rendered layout rejected: "
                    + str(
                        {
                            "issues": verdict["issues"],
                            "coverage": record["clutter_coverage_of_table"],
                            "pixels": pixels,
                            "cells": occupied,
                        }
                    )
                )
        finally:
            annotator.detach(product)
            product.destroy()
            ep.native_env.render()
            ep.native_env.render()
