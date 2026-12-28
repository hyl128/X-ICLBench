"""Reconstruct 1:1 3D tabletop (x, y, yaw) for montessori_base & ALL colored pieces across 75 ICL055 human sessions."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

EGO_ROOT = Path("./ego_first_frames/ICL055_play_stacking_toy")
OUT_DIR = Path("./human_layouts/ICL055_play_stacking_toy")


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


def detect_base(bgr: np.ndarray, hsv: np.ndarray, depth_m: np.ndarray, tx, ty, tz) -> tuple[dict | None, np.ndarray]:
    # Wooden 5-column base: elongated, low-to-medium saturation, elevated tz > 13mm (slab 17mm + pegs up to 60mm)
    work = (depth_m > 0.35) & (np.abs(tx) < 0.43) & (ty > -0.32) & (ty < 0.21)
    # Exclude highly saturated colored pieces (S >= 75)
    # Use CIE-LAB yellow-warmth (b*) + darkness relative to tabletop + elevated pegs!
    # The birch Montessori base is warm yellow-brown vs cool neutral-pink table, and always has pegs tz > 18mm.
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    not_bright_piece = hsv[:, :, 1] < 72
    tbl = work & (np.abs(tz) < 0.006) & (hsv[:, :, 1] < 40)
    tbl_l = float(np.median(lab[:, :, 0][tbl])) if int(tbl.sum()) > 200 else 185.0
    tbl_b = float(np.median(lab[:, :, 2][tbl])) if int(tbl.sum()) > 200 else 130.0
    warm_wood = ((lab[:, :, 2] - tbl_b) > 5.0) & ((tbl_l - lab[:, :, 0]) > 4.0) & (tz > 0.001) & (tz < 0.085)
    comp = None
    best_area = 0
    for peg_thr in (0.015, 0.0085):
        high_pegs = (tz > peg_thr) & (tz < 0.085)
        mask = work & not_bright_piece & (warm_wood | high_pegs)
        clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        num, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
        best_id, b_area = -1, 0
        for cid in range(1, num):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if 3000 <= area <= 45000 and area > b_area:
                b_area = area
                best_id = cid
        if best_id < 0:
            continue
        c_try = labels == best_id
        pts_try = np.stack([tx[c_try], ty[c_try]], axis=1).astype(np.float32)
        rect_try = cv2.minAreaRect((pts_try * 1000.0).astype(np.float32))
        (_, _), (rw_t, rh_t), _ = rect_try
        if max(rw_t, rh_t) >= 220.0:
            comp, best_area, rect = c_try, b_area, rect_try
            break
        comp, best_area, rect = c_try, b_area, rect_try
    if comp is None:
        return None, np.zeros_like(work, dtype=bool)
    (cx_mm, cy_mm), (rw_mm, rh_mm), angle_deg = rect
    # Major axis vector along length (~290mm)
    if rw_mm >= rh_mm:
        long_mm, short_mm = rw_mm, rh_mm
        ang_rad = math.radians(angle_deg)
    else:
        long_mm, short_mm = rh_mm, rw_mm
        ang_rad = math.radians(angle_deg + 90.0)
    major = np.array([math.cos(ang_rad), math.sin(ang_rad)], dtype=np.float64)
    center_xy = np.array([cx_mm / 1000.0, cy_mm / 1000.0], dtype=np.float64)

    # Disambiguate 1-peg end (-X in our montessori_base USD) vs 5-peg end (+X):
    # Count high peg pixels (tz > 0.030m) on +major vs -major halves!
    proj = (tx - center_xy[0]) * major[0] + (ty - center_xy[1]) * major[1]
    pos_pegs = int((comp & (tz > 0.028) & (proj > 0.02)).sum())
    neg_pegs = int((comp & (tz > 0.028) & (proj < -0.02)).sum())
    if neg_pegs > pos_pegs:
        major = -major

    # yaw_deg so R_z(yaw) @ [1, 0] = major (1-peg at -X -> 5-peg at +X)
    yaw_deg = math.degrees(math.atan2(float(major[1]), float(major[0])))
    ys, xs = np.where(comp)
    info = {
        "human_xy_m": [round(float(center_xy[0]), 5), round(float(center_xy[1]), 5)],
        "yaw_deg": round(yaw_deg, 2),
        "major_xy": [round(float(major[0]), 4), round(float(major[1]), 4)],
        "rect_mm": [round(float(long_mm), 1), round(float(short_mm), 1)],
        "peg_px_pos_neg": [max(pos_pegs, neg_pegs), min(pos_pegs, neg_pegs)],
        "area_px": best_area,
        "pixel_centroid": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
        "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
    }
    return info, comp


def classify_color(h_med: float) -> str:
    if h_med <= 14 or h_med >= 158:
        return "red"
    if 15 <= h_med <= 36:
        return "yellow"
    if 37 <= h_med <= 92:
        return "green"
    return "blue"


def classify_piece_shape(comp_u8: np.ndarray, pts_xy_mm: np.ndarray) -> tuple[str, int, dict]:
    """Classify shape by counting inner holes (1..5) + contour geometry fallback."""
    # Find contour hierarchy to count true internal holes (RETR_CCOMP)
    # Pad by 4px so border holes don't clip
    ys, xs = np.where(comp_u8 > 0)
    y0, y1 = max(0, ys.min() - 4), min(comp_u8.shape[0], ys.max() + 5)
    x0, x1 = max(0, xs.min() - 4), min(comp_u8.shape[1], xs.max() + 5)
    patch = comp_u8[y0:y1, x0:x1].copy()
    # Slight close (3x3) only on outer contour? Actually raw mask preserves small holes best!
    contours, hier = cv2.findContours(patch, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = 0
    outer_cnt = None
    outer_area = 0.0
    if hier is not None and len(contours) > 0:
        h0 = hier[0]
        # Find largest outer contour (parent == -1)
        best_oi = -1
        for i, cnt in enumerate(contours):
            if h0[i][3] == -1:
                a = cv2.contourArea(cnt)
                if a > outer_area:
                    outer_area = a
                    best_oi = i
        outer_cnt = contours[best_oi]
        # Count child contours (holes) with area between 8 and 350 px
        for i, cnt in enumerate(contours):
            if h0[i][3] == best_oi:
                ha = cv2.contourArea(cnt)
                if 6.0 <= ha <= 350.0:
                    holes += 1

    # Also compute metric minAreaRect & circularity & polygon approx on outer contour
    rect = cv2.minAreaRect(pts_xy_mm.astype(np.float32))
    (_, _), (rw, rh), ang = rect
    aspect = max(rw, rh) / max(min(rw, rh), 1.0)
    perim = cv2.arcLength(outer_cnt, True) if outer_cnt is not None else 1.0
    circ = 4.0 * math.pi * outer_area / max(perim * perim, 1.0)
    hull = cv2.convexHull(outer_cnt) if outer_cnt is not None else None
    hull_area = cv2.contourArea(hull) if hull is not None else outer_area
    approx_v = len(cv2.approxPolyDP(hull, 0.045 * cv2.arcLength(hull, True), True)) if hull is not None else 0

    # Primary: hole count if in 1..5 AND consistent with aspect/geometry
    if aspect >= 1.55:
        shape = "rect"
    elif holes == 1 and circ > 0.84 and approx_v >= 6:
        shape = "circle"
    elif holes == 2 and aspect >= 1.25:
        shape = "rect"
    elif holes == 3:
        shape = "triangle"
    elif holes == 4:
        shape = "square"
    elif holes == 5:
        shape = "pentagon"
    else:
        # Geometry fallback when a peg hole is partially shadowed
        if aspect >= 1.45:
            shape = "rect"
        elif approx_v == 3:
            shape = "triangle"
        elif circ >= 0.85 and holes <= 2:
            shape = "circle"
        elif approx_v == 4:
            shape = "square"
        else:
            shape = "pentagon"

    diag = {
        "holes": holes,
        "aspect": round(aspect, 2),
        "circ": round(circ, 2),
        "approx_v": approx_v,
        "rect_mm": [round(float(max(rw, rh)), 1), round(float(min(rw, rh)), 1)],
    }
    return shape, holes, diag


def detect_pieces(bgr: np.ndarray, hsv: np.ndarray, depth_m: np.ndarray, tx, ty, tz, base_mask: np.ndarray) -> list[dict]:
    work = (depth_m > 0.35) & (np.abs(tx) < 0.44) & (ty > -0.32) & (ty < 0.21)
    # Dilate base mask slightly so wood edges aren't picked up
    base_dil = cv2.dilate(base_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    # High saturation pieces (R/Y/G/B) sitting on tabletop (exclude shadows & beige wood)
    sat_mask = work & (~base_dil) & (hsv[:, :, 1] >= 50) & (hsv[:, :, 2] >= 50) & (tz > -0.005) & (tz < 0.040)
    # Use small open only to remove salt noise without filling peg holes!
    clean = cv2.morphologyEx(sat_mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(clean)

    pieces = []
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if not (350 <= area <= 6000):
            continue
        comp = labels == cid
        ys, xs = np.where(comp)
        # Skip pieces clipped on image edge
        if xs.min() <= 3 or xs.max() >= bgr.shape[1] - 4 or ys.min() <= 3 or ys.max() >= bgr.shape[0] - 4:
            continue
        pts_xy = np.stack([tx[comp], ty[comp]], axis=1).astype(np.float64)
        med_xy = np.median(pts_xy, axis=0)
        h_vals = hsv[:, :, 0][comp]
        # Circular median for hue (handles red wraparound 0/180)
        ang = h_vals.astype(np.float64) * (2.0 * math.pi / 180.0)
        h_med = (math.degrees(math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))) / 2.0) % 180.0
        color = classify_color(h_med)
        shape, holes, diag = classify_piece_shape(comp.astype(np.uint8), (pts_xy * 1000.0))
        if diag["circ"] < 0.28 and area < 700:
            continue

        rect = cv2.minAreaRect((pts_xy * 1000.0).astype(np.float32))
        (_, _), (rw, rh), r_ang = rect
        yaw_deg = float(r_ang if rw >= rh else r_ang + 90.0)
        yaw_deg = ((yaw_deg + 90.0) % 180.0) - 90.0

        pieces.append({
            "shape": shape,
            "color": color,
            "human_xy_m": [round(float(med_xy[0]), 5), round(float(med_xy[1]), 5)],
            "yaw_deg": round(yaw_deg, 2),
            "area_px": area,
            "holes_detected": holes,
            "diag": diag,
            "pixel_centroid": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
            "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        })
    # Sort deterministically by shape order then x
    order = {"circle": 0, "rect": 1, "triangle": 2, "square": 3, "pentagon": 4}
    pieces.sort(key=lambda p: (order.get(p["shape"], 9), p["human_xy_m"][0]))
    return pieces


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ann_dir = OUT_DIR / "annotated"
    ann_dir.mkdir(exist_ok=True)
    idx_data = json.loads((EGO_ROOT / "sessions_index.json").read_text())

    records = []
    missing_base = []
    piece_count_hist = Counter()
    max_per_shape_hist = Counter()

    for entry in idx_data["sessions"]:
        ep_idx = int(entry["episode_index"])
        sid = entry["session"]
        d = EGO_ROOT / sid
        meta = json.loads((d / "frame0_meta.json").read_text())
        bgr = cv2.imread(str(d / "rgb.jpg"))
        depth_m = cv2.imread(str(d / "depth_mm.png"), cv2.IMREAD_UNCHANGED).astype(np.float64) * meta["depth_scale_m"]
        tx, ty, tz = project_to_table(depth_m, meta["intrinsics_color"], meta["plane"])
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        base, base_mask = detect_base(bgr, hsv, depth_m, tx, ty, tz)
        if base is None:
            missing_base.append(sid)
        pieces = detect_pieces(bgr, hsv, depth_m, tx, ty, tz, base_mask)
        piece_count_hist[len(pieces)] += 1
        sc = Counter(p["shape"] for p in pieces)
        max_per_shape_hist[max(sc.values()) if sc else 0] += 1

        records.append({
            "episode_index": ep_idx,
            "session": sid,
            "source_dir": entry["source_dir"],
            "base": base,
            "piece_count": len(pieces),
            "shape_counts": dict(sc),
            "pieces": pieces,
        })

        vis = bgr.copy()
        if base:
            x1, y1, x2, y2 = base["bbox_xyxy"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 0), 2)
            cx_p, cy_p = int(base["pixel_centroid"][0]), int(base["pixel_centroid"][1])
            mx, my = base["major_xy"]
            cv2.arrowedLine(vis, (cx_p, cy_p), (int(cx_p + mx * 90), int(cy_p - my * 90)), (255, 255, 0), 3)
            cv2.putText(vis, f"BASE y={base['yaw_deg']:+.0f} n={len(pieces)}", (max(5, x1), max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
        col_map = {"red": (0, 0, 255), "yellow": (0, 220, 255), "green": (0, 200, 0), "blue": (255, 120, 0)}
        abbr = {"circle": "C", "rect": "R", "triangle": "T", "square": "S", "pentagon": "P"}
        for p in pieces:
            x1, y1, x2, y2 = p["bbox_xyxy"]
            col = col_map.get(p["color"], (255, 255, 255))
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis, f"{abbr[p['shape']]}{p['holes_detected']}", (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv2.putText(vis, f"ep{ep_idx:02d} {sid} ({len(pieces)}pcs)", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
        cv2.imwrite(str(ann_dir / f"{sid}.jpg"), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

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

    summary = {
        "task": "ICL055_play_stacking_toy",
        "total": len(records),
        "detected_base": sum(1 for r in records if r["base"] is not None),
        "missing_base": missing_base,
        "piece_count_distribution": dict(sorted(piece_count_hist.items())),
        "max_stack_per_pillar_distribution": dict(sorted(max_per_shape_hist.items())),
    }
    (OUT_DIR / "human_detections_raw.json").write_text(json.dumps({"summary": summary, "records": records}, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
