"""专门验证跨接点到时：门槛跨越点与持续末点分在两张原扫时的单原扫核对。"""
from __future__ import annotations

import math
import random
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/opt/pointwise-env/site-packages")

from drumtrace.database import Database
from drumtrace.catalog import Catalog
from drumtrace.workbench import Workbench

W, H = 900, 300
B_START = 30.0


def signal_mm(station: float) -> float:
    # 平静基线在 0 附近；台站 36s 起阶跃到约 1.6mm 并持续
    base = 0.25 * math.sin(station * 0.5)
    if station < 36.0:
        return base
    return base + 1.7


def make_plate(path: Path, seed: int, t0: float, duration: float, fold=None):
    rng = random.Random(seed)
    img = Image.new("RGB", (W, H), (245, 232, 199))
    draw = ImageDraw.Draw(img)
    grid = (202, 141, 124)
    left, right = 40, W - 40
    draw.rectangle((left - 8, 40, right + 8, H - 30), outline=grid)
    baseline_y = 170
    px_per_s = (right - left) / duration
    points = []
    for x in range(left, right):
        station = t0 + (x - left) / px_per_s
        points.append((x, baseline_y - signal_mm(station) * 14 + rng.uniform(-0.3, 0.3)))
    if fold:
        f0, f1 = fold
        draw.line(points[:f0], fill=(40, 44, 40), width=3)
        draw.line(points[f1:], fill=(40, 44, 40), width=3)
        draw.rectangle((left + f0, 60, left + f1, 260), fill=(226, 205, 172))
    else:
        draw.line(points, fill=(40, 44, 40), width=3)
    img.save(path, format="PNG", dpi=(240, 240))
    return left, right, baseline_y


def scale_payload(left, right, baseline, t0_iso, duration):
    return {"zero": {"x": left, "y": baseline}, "timing": {"x": right, "y": baseline},
            "amplitude": {"x": left, "y": baseline - 40},
            "seconds_extent": duration, "mm_extent": 2.0, "start": t0_iso, "marks": []}


def lane_payload(left, right, baseline):
    return {"name": "主笔道", "region": {"left": left, "top": baseline - 60, "right": right, "bottom": baseline + 60},
            "anchors": [], "maximum_step": 8, "weight": 0.04, "confidence_floor": 0.27}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pa, pb = tmp / "a.png", tmp / "b.png"
        la, ra, base = make_plate(pa, 11, 0.0, 50.0)
        lb, rb, _ = make_plate(pb, 12, B_START, 40.0, fold=(95, 108))  # 折痕在台站约 34.5s
        wb = Workbench(Database(tmp / "data"))
        col = wb.db.add_collection({"accession": "T-2", "name": "跨接", "description": "", "station": "ST"})
        sa = wb.catalog.import_scan(pa.read_bytes(), "a.png", 1, col["id"],
                                    {"title": "前段", "origin": "synthetic", "event_date": "1964-10-21", "note": ""})
        sb = wb.catalog.import_scan(pb.read_bytes(), "b.png", 1, col["id"],
                                    {"title": "后段", "origin": "synthetic", "event_date": "1964-10-21", "note": ""})
        wb.edit_settings(sa["id"], "scale", {"data": scale_payload(la, ra, base, "1964-10-21T00:00:00Z", 50.0)})
        wb.edit_settings(sb["id"], "scale", {"data": scale_payload(lb, rb, base, "1964-10-21T00:00:30Z", 40.0)})
        ta = wb.compute(sa["id"], "trace", lane_payload(la, ra, base))
        tb = wb.compute(sb["id"], "trace", lane_payload(lb, rb, base))
        plan = {"second": sb["id"], "window": {"start": 32.0, "stop": 45.0}, "tolerance_mm": 1.5,
                "keep_seconds": 0.5, "preference": "steady", "width": 900, "height": 240,
                "first_trace": ta["id"], "second_trace": tb["id"]}
        sp0 = wb.compute(sa["id"], "splice", plan)["payload"]
        # 手选一个落在阶跃(36s)之后、持续窗之内的接点，强制跨越点与末点分在两侧
        target = next(c["station_seconds"] for c in sp0["candidates"] if 36.4 < c["station_seconds"] < 38.0)
        sp = wb.compute(sa["id"], "splice", {**plan, "junction_seconds": target})["payload"]
        junction = sp["junction"]["station_seconds"]
        print("junction:", junction, "dir change:", sp["junction"]["direction_change_deg"],
              "contiguous:", sp["junction"]["contiguous_ink"])
        assert sp["junction"]["direction_change_deg"] is not None

        # 接点放在阶跃（36s）之前，跨越点在 A、持续末点在 B -> 必须单原扫核对
        reading = {"label": "P", "phase": "P", "quiet": {"start": 2.0, "stop": 10.0},
                   "search": {"start": 33.0, "stop": 44.0}, "threshold": 0.6, "hold": 1.5,
                   "polarity": "up"}
        arr = wb.compute(sa["id"], "splice-arrival", {**reading, "splice": sp and _find_splice(wb, sa["id"])})
        ap = arr["payload"]
        print("cross arrival:", ap["status"], "can_enter:", ap["can_enter"])
        if ap["reading"]:
            v = ap["reading"]["verification"]
            print("  crosses junction:", ap["reading"]["crosses_junction"], "verify:", v["status"],
                  v.get("scan_title"), v.get("onset_home_seconds"))
        assert ap["reading"] and ap["reading"]["crosses_junction"]
        assert ap["can_enter"] is True
        assert ap["reading"]["verification"]["status"] == "entered_single_scan"
        # 阶跃 36s 在 B 的 home 秒 = 6s，应由 B 单独证实
        assert v["scan"] == sb["id"]
        print("CROSS-JUNCTION OK")


def _find_splice(wb, scan_id):
    rows = wb.db.results(scan_id, ("splice",))
    return rows[0]["id"]


if __name__ == "__main__":
    main()
