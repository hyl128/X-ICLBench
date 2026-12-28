"""Reconstruct 1:1 3D tabletop (x, y, yaw) for all 75 ICL044 human ego frame-0 RGB-D sessions."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

EGO_ROOT = Path("./ego_first_frames/ICL044_swap_blocks_memory")
OUT_DIR = Path("./human_layouts/ICL044_swap_blocks_memory")


def project_to_table(depth_m: np.ndarray, intr: dict, pl: dict):
    h, w = depth_m.shape
    fx, fy, cx, cy = float(intr["fx"]), float(intr["fy"]), float(intr["ppx"]), float(intr["ppy"])
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    X = (u - cx) * depth_m / fx
    Y = (v - cy) * depth_m / fy
    Z = depth_m
    orig = np.array(pl["origin_cam"], dtype=np.float64)
    xh = np.array(pl["x_axis_cam"], dtype=np.float64)
    yh = np.array(pl["y_axis_cam"], dtype=np.float64)
    zh = np.array(pl["z_axis_cam"], dtype=np.float64)
    dx, dy, dz = X - orig[0], Y - orig[1], Z - orig[2]
    tx = dx * xh[0] + dy * xh[1] + dz * xh[2]
    ty = dx * yh[0] + dy * yh[1] + dz * yh[2]
    tz = dx * zh[0] + dy * zh[1] + dz * zh[2]
    return tx, ty, tz


def detect_cube(mask: np.ndarray, tx: np.ndarray, ty: np.ndarray, tz: np.ndarray) -> dict | None:
    # Keep largest connected component with reasonable area (300..8000 px)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(clean)
    best_id = -1
    best_area = 0
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if 250 <= area <= 12000 and area > best_area:
            best_area = area
            best_id = cid
    if best_id < 0:
        return None
    comp = labels == best_id
    # Focus on upper 40% of cube height (top face) for cleanest XY centroid & yaw
    z_vals = tz[comp]
    z_hi = np.percentile(z_vals, 55)
    top = comp & (tz >= z_hi)
    if int(top.sum()) < 80:
        top = comp
    pts_xy = np.stack([tx[top], ty[top]], axis=1).astype(np.float32)
    # Trim extreme 5% radial outliers
    med = np.median(pts_xy, axis=0)
    dists = np.linalg.norm(pts_xy - med, axis=1)
    keep = dists <= max(0.032, float(np.percentile(dists, 90)))
    pts_xy = pts_xy[keep]
    if len(pts_xy) < 40:
        return None
    # Fit minimum-area rectangle in metric tabletop XY (mm scale for numerical stability)
    rect = cv2.minAreaRect((pts_xy * 1000.0).astype(np.float32))
    (cx_mm, cy_mm), (rw_mm, rh_mm), angle_deg = rect
    # Normalize cube yaw to [-45, +45) due to 90-deg square symmetry
    yaw = ((float(angle_deg) + 45.0) % 90.0) - 45.0
    ys, xs = np.where(comp)
    return {
        "human_xy_m": [round(float(cx_mm) / 1000.0, 5), round(float(cy_mm) / 1000.0, 5)],
        "yaw_deg": round(yaw, 2),
        "top_z_m": round(float(np.percentile(z_vals, 95)), 4),
        "rect_mm": [round(float(rw_mm), 1), round(float(rh_mm), 1)],
        "area_px": best_area,
        "pixel_centroid": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
        "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ann_dir = OUT_DIR / "annotated"
    ann_dir.mkdir(exist_ok=True)
    idx_data = json.loads((EGO_ROOT / "sessions_index.json").read_text())

    records = []
    missing = []
    for entry in idx_data["sessions"]:
        ep_idx = int(entry["episode_index"])
        sid = entry["session"]
        d = EGO_ROOT / sid
        meta = json.loads((d / "frame0_meta.json").read_text())
        bgr = cv2.imread(str(d / "rgb.jpg"))
        depth_m = cv2.imread(str(d / "depth_mm.png"), cv2.IMREAD_UNCHANGED).astype(np.float64) * meta["depth_scale_m"]
        tx, ty, tz = project_to_table(depth_m, meta["intrinsics_color"], meta["plane"])
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # Tabletop mask excluding human body/edges, height 8mm..70mm
        above = (depth_m > 0.35) & (tz > 0.008) & (tz < 0.070) & (np.abs(tx) < 0.45) & (ty > -0.35) & (ty < 0.35)
        red_mask = above & (((hsv[:, :, 0] <= 14) | (hsv[:, :, 0] >= 162)) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 45))
        grn_mask = above & ((hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 98) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 35))

        red = detect_cube(red_mask, tx, ty, tz)
        grn = detect_cube(grn_mask, tx, ty, tz)
        if red is None or grn is None:
            missing.append((sid, red is not None, grn is not None))
        records.append({
            "episode_index": ep_idx,
            "session": sid,
            "source_dir": entry["source_dir"],
            "red": red,
            "green": grn,
        })

        # Draw annotation overlay
        vis = bgr.copy()
        for name, obj, col in (("RED", red, (0, 0, 255)), ("GRN", grn, (0, 220, 0))):
            if obj is None:
                continue
            x1, y1, x2, y2 = obj["bbox_xyxy"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cx_p, cy_p = int(obj["pixel_centroid"][0]), int(obj["pixel_centroid"][1])
            cv2.circle(vis, (cx_p, cy_p), 5, col, -1)
            lbl = f"{name} ({obj['human_xy_m'][0]:+.2f},{obj['human_xy_m'][1]:+.2f}) y={obj['yaw_deg']:+.0f}"
            cv2.putText(vis, lbl, (max(5, x1 - 10), max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        cv2.putText(vis, f"{sid}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        cv2.imwrite(str(ann_dir / f"{sid}.jpg"), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

    # Build 5x15 contact sheet (or 3 sheets of 5x5) for fast visual QA
    for sheet_idx in range(3):
        rows = []
        for r in range(5):
            row_imgs = []
            for c in range(5):
                i = sheet_idx * 25 + r * 5 + c
                sid = records[i]["session"]
                im = cv2.resize(cv2.imread(str(ann_dir / f"{sid}.jpg")), (320, 180))
                row_imgs.append(im)
            rows.append(np.hstack(row_imgs))
        cv2.imwrite(str(OUT_DIR / f"qa_sheet_{sheet_idx}.jpg"), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    xs = [o["human_xy_m"][0] for r in records for o in (r["red"], r["green"]) if o is not None]
    ys = [o["human_xy_m"][1] for r in records for o in (r["red"], r["green"]) if o is not None]
    dists = [
        math.hypot(r["red"]["human_xy_m"][0] - r["green"]["human_xy_m"][0],
                   r["red"]["human_xy_m"][1] - r["green"]["human_xy_m"][1])
        for r in records if r["red"] and r["green"]
    ]
    summary = {
        "task": "ICL044_swap_blocks_memory",
        "total": len(records),
        "detected_both": sum(1 for r in records if r["red"] and r["green"]),
        "missing": missing,
        "human_x_range_m": [round(min(xs), 4), round(max(xs), 4), round(float(np.median(xs)), 4)],
        "human_y_range_m": [round(min(ys), 4), round(max(ys), 4), round(float(np.median(ys)), 4)],
        "pair_dist_m": [round(min(dists), 4), round(float(np.median(dists)), 4), round(max(dists), 4)],
    }
    (OUT_DIR / "human_detections_raw.json").write_text(json.dumps({"summary": summary, "records": records}, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
