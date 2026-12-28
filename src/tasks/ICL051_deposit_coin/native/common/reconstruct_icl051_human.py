"""Reconstruct 1:1 3D tabletop (x, y, yaw) for piggy_bank & coin_stand across all 75 ICL051 human sessions."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

EGO_ROOT = Path("./ego_first_frames/ICL051_deposit_coin")
OUT_DIR = Path("./human_layouts/ICL051_deposit_coin")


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


def detect_piggy_bank(bgr: np.ndarray, hsv: np.ndarray, depth_m: np.ndarray, tx, ty, tz) -> dict | None:
    # Tabletop interior (exclude back wall at ty > 0.21 and extreme side walls)
    work = (depth_m > 0.35) & (np.abs(tx) < 0.44) & (ty > -0.32) & (ty < 0.21)
    pink = ((hsv[:, :, 0] <= 20) | (hsv[:, :, 0] >= 140)) & (hsv[:, :, 1] >= 25) & (hsv[:, :, 2] >= 100)
    mask = work & (tz > 0.035) & (tz < 0.16) & pink
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, k)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    best_id, best_area = -1, 0
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area > 4000 and area > best_area:
            best_area = area
            best_id = cid
    if best_id < 0:
        return None
    comp = labels == best_id
    pts_xy = np.stack([tx[comp], ty[comp]], axis=1).astype(np.float64)
    center_xy = np.median(pts_xy, axis=0)
    # PCA major axis of piggy bank body, refined by the razor-sharp dark slot line on top!
    centered = pts_xy - center_xy
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, 1]
    # Detect dark slot pixels near the top center of the piggy bank
    bank_v = float(np.median(hsv[:, :, 2][comp]))
    r_from_c = np.hypot(tx - center_xy[0], ty - center_xy[1])
    slot_m = comp & (r_from_c < 0.045) & (tz > 0.080) & (hsv[:, :, 2] < bank_v - 38)
    if int(slot_m.sum()) >= 15:
        spts = np.stack([tx[slot_m], ty[slot_m]], axis=1).astype(np.float64)
        sc = spts - np.median(spts, axis=0)
        sv, svecs = np.linalg.eigh(np.cov(sc.T))
        if sv[1] > 4.0 * max(sv[0], 1e-9):
            s_dir = svecs[:, 1]
            if float(np.dot(s_dir, major)) < 0:
                s_dir = -s_dir
            major = s_dir

    # Disambiguate snout (+Y in RoboDojo piggy_bank) vs tail (-Y):
    # In RoboDojo piggy_bank/00000: y in [-0.114, +0.095], ears/head are at the wider/taller end!
    # Check 3D height near +major vs -major ends: ears stick up highest (tz > 0.112m) on head end!
    proj_l = centered @ major
    q_lo, q_hi = np.percentile(proj_l, 15), np.percentile(proj_l, 85)
    end_pos = comp & ((tx - center_xy[0]) * major[0] + (ty - center_xy[1]) * major[1] > q_hi * 0.5)
    end_neg = comp & ((tx - center_xy[0]) * major[0] + (ty - center_xy[1]) * major[1] < q_lo * 0.5)
    z_pos = float(np.percentile(tz[end_pos], 97)) if int(end_pos.sum()) > 50 else 0.0
    z_neg = float(np.percentile(tz[end_neg], 97)) if int(end_neg.sum()) > 50 else 0.0
    if z_neg > z_pos:
        major = -major

    # RoboDojo piggy_bank slot runs along local Y axis (front-to-back); yaw=0 means local +Y points along world +Y (0, 1)
    # So yaw_deg = atan2(-major_x, major_y) in degrees (since R_z(yaw) @ [0,1] = [-sin(yaw), cos(yaw)])
    yaw_deg = math.degrees(math.atan2(-float(major[0]), float(major[1])))

    ys, xs = np.where(comp)
    return {
        "human_xy_m": [round(float(center_xy[0]), 5), round(float(center_xy[1]), 5)],
        "yaw_deg": round(yaw_deg, 2),
        "major_xy": [round(float(major[0]), 4), round(float(major[1]), 4)],
        "top_z_m": round(float(np.percentile(tz[comp], 97)), 4),
        "area_px": best_area,
        "pixel_centroid": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
        "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
    }


def detect_coin_stand(bgr: np.ndarray, hsv: np.ndarray, depth_m: np.ndarray, tx, ty, tz, bank: dict | None) -> dict | None:
    # Dark brown wooden holder + gold coin: strongly darker than beige table OR bright orange/gold
    work = (depth_m > 0.35) & (np.abs(tx) < 0.44) & (ty > -0.32) & (ty < 0.21)
    # Exclude piggy bank region
    if bank is not None:
        bx, by = bank["human_xy_m"]
        far_from_bank = np.hypot(tx - bx, ty - by) > 0.115
    else:
        far_from_bank = np.ones_like(work, dtype=bool)

    # Estimate local table luminance (median V on low-tz table pixels)
    table_v = float(np.median(hsv[:, :, 2][work & (np.abs(tz) < 0.008)]))
    dark_wood = (hsv[:, :, 2] < table_v - 38) & (hsv[:, :, 1] >= 25) & (hsv[:, :, 0] <= 32)
    gold_coin = (hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 30) & (hsv[:, :, 1] >= 95) & (hsv[:, :, 2] >= 90)
    mask = work & far_from_bank & (tz > -0.008) & (tz < 0.060) & (dark_wood | gold_coin)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    best_id, best_score = -1, 0.0
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if 300 <= area <= 8000:
            comp = labels == cid
            # Prefer elongated component (~4:1 aspect ratio) with gold pixels inside
            gold_px = int((comp & gold_coin).sum())
            score = area + gold_px * 10.0
            if score > best_score:
                best_score = score
                best_id = cid
    if best_id < 0:
        return None
    comp = labels == best_id
    pts_xy = np.stack([tx[comp], ty[comp]], axis=1).astype(np.float64)
    center_xy = np.median(pts_xy, axis=0)
    centered = pts_xy - center_xy
    cov = np.cov(centered.T)
    _, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, 1]  # stand long axis = coin groove axis = RoboDojo stand local +X!
    # Normalize yaw to [-90, +90) because stand & coin are 180-deg symmetric
    yaw_deg = math.degrees(math.atan2(float(major[1]), float(major[0])))
    yaw_deg = ((yaw_deg + 90.0) % 180.0) - 90.0

    ys, xs = np.where(comp)
    return {
        "human_xy_m": [round(float(center_xy[0]), 5), round(float(center_xy[1]), 5)],
        "yaw_deg": round(yaw_deg, 2),
        "major_xy": [round(float(major[0]), 4), round(float(major[1]), 4)],
        "area_px": int(stats[best_id, cv2.CC_STAT_AREA]),
        "gold_px": int((comp & gold_coin).sum()),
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

        bank = detect_piggy_bank(bgr, hsv, depth_m, tx, ty, tz)
        stand = detect_coin_stand(bgr, hsv, depth_m, tx, ty, tz, bank)
        if bank is None or stand is None:
            missing.append((sid, bank is not None, stand is not None))
        records.append({
            "episode_index": ep_idx,
            "session": sid,
            "source_dir": entry["source_dir"],
            "piggy_bank": bank,
            "coin_stand": stand,
        })

        vis = bgr.copy()
        if bank:
            x1, y1, x2, y2 = bank["bbox_xyxy"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 255), 2)
            cx_p, cy_p = int(bank["pixel_centroid"][0]), int(bank["pixel_centroid"][1])
            mx, my = bank["major_xy"]
            cv2.arrowedLine(vis, (cx_p, cy_p), (int(cx_p + mx * 65), int(cy_p - my * 65)), (255, 0, 255), 3)
            cv2.putText(vis, f"BANK ({bank['human_xy_m'][0]:+.2f},{bank['human_xy_m'][1]:+.2f}) y={bank['yaw_deg']:+.0f}", (max(5, x1), max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)
        if stand:
            x1, y1, x2, y2 = stand["bbox_xyxy"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cx_p, cy_p = int(stand["pixel_centroid"][0]), int(stand["pixel_centroid"][1])
            mx, my = stand["major_xy"]
            cv2.line(vis, (int(cx_p - mx * 45), int(cy_p + my * 45)), (int(cx_p + mx * 45), int(cy_p - my * 45)), (0, 200, 255), 3)
            cv2.putText(vis, f"COIN ({stand['human_xy_m'][0]:+.2f},{stand['human_xy_m'][1]:+.2f}) y={stand['yaw_deg']:+.0f}", (max(5, x1), max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
        cv2.putText(vis, f"ep{ep_idx:02d} {sid}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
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

    bxs = [r["piggy_bank"]["human_xy_m"][0] for r in records if r["piggy_bank"]]
    bys = [r["piggy_bank"]["human_xy_m"][1] for r in records if r["piggy_bank"]]
    sxs = [r["coin_stand"]["human_xy_m"][0] for r in records if r["coin_stand"]]
    sys_ = [r["coin_stand"]["human_xy_m"][1] for r in records if r["coin_stand"]]
    dists = [
        math.hypot(r["piggy_bank"]["human_xy_m"][0] - r["coin_stand"]["human_xy_m"][0],
                   r["piggy_bank"]["human_xy_m"][1] - r["coin_stand"]["human_xy_m"][1])
        for r in records if r["piggy_bank"] and r["coin_stand"]
    ]
    summary = {
        "task": "ICL051_deposit_coin",
        "total": len(records),
        "detected_both": sum(1 for r in records if r["piggy_bank"] and r["coin_stand"]),
        "missing": missing,
        "bank_x_m": [round(min(bxs), 4), round(float(np.median(bxs)), 4), round(max(bxs), 4)],
        "bank_y_m": [round(min(bys), 4), round(float(np.median(bys)), 4), round(max(bys), 4)],
        "stand_x_m": [round(min(sxs), 4), round(float(np.median(sxs)), 4), round(max(sxs), 4)],
        "stand_y_m": [round(min(sys_), 4), round(float(np.median(sys_)), 4), round(max(sys_), 4)],
        "pair_dist_m": [round(min(dists), 4), round(float(np.median(dists)), 4), round(max(dists), 4)],
    }
    (OUT_DIR / "human_detections_raw.json").write_text(json.dumps({"summary": summary, "records": records}, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
