"""端到端冒烟：合成两张部分重叠的鼓段原扫，走标尺→描迹→拼接→跨接点读签。"""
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
from drumtrace.digitize import png

W, H = 900, 300
BASE_T = 0.0          # 前一张纸尺起点台站秒
B_START = 30.0        # 后一张从台站 30s 开始（重叠 30..50s）
DURATION_A = 50.0
DURATION_B = 40.0     # 覆盖台站 30..70s


def wave_mm(station: float) -> float:
    return 1.1 * math.sin(station * 0.9) + 0.6 * math.cos(station * 0.43)


def make_plate(path: Path, seed: int, t0: float, duration: float, fold=None):
    rng = random.Random(seed)
    img = Image.new("RGB", (W, H), (245, 232, 199))
    draw = ImageDraw.Draw(img)
    grid = (202, 141, 124)
    left, right = 40, W - 40
    draw.rectangle((left - 8, 40, right + 8, H - 30), outline=grid)
    for x in range(left, right, 30):
        draw.line((x, 40, x, H - 30), fill=grid, width=1)
    baseline_y = 170
    px_per_s = (right - left) / duration
    points = []
    for x in range(left, right):
        station = t0 + (x - left) / px_per_s
        points.append((x, baseline_y - wave_mm(station) * 14 + rng.uniform(-0.4, 0.4)))
    if fold:
        f0, f1 = fold
        draw.line(points[:f0], fill=(40, 44, 40), width=3)
        draw.line(points[f1:], fill=(40, 44, 40), width=3)
        draw.rectangle((left + f0, 60, left + f1, 260), fill=(226, 205, 172))
        draw.line((left + f0, 60, left + f0 + 6, 260), fill=(190, 150, 120), width=2)
    else:
        draw.line(points, fill=(40, 44, 40), width=3)
    img.save(path, format="PNG", dpi=(240, 240))
    return left, right, baseline_y, px_per_s


def scale_payload(left, right, baseline, t0_iso, duration):
    return {
        "zero": {"x": left, "y": baseline}, "timing": {"x": right, "y": baseline},
        "amplitude": {"x": left, "y": baseline - 40},
        "seconds_extent": duration, "mm_extent": 2.0, "start": t0_iso, "marks": [],
    }


def lane_payload(left, right, baseline):
    return {"name": "主笔道", "region": {"left": left, "top": baseline - 60, "right": right, "bottom": baseline + 60},
            "anchors": [], "maximum_step": 8, "weight": 0.04, "confidence_floor": 0.27}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        plate_a = tmp / "a.png"
        plate_b = tmp / "b.png"
        la, ra, base, pps_a = make_plate(plate_a, 1, BASE_T, DURATION_A)
        lb, rb, _, pps_b = make_plate(plate_b, 2, B_START, DURATION_B, fold=(120, 134))
        wb = Workbench(Database(tmp / "data"))
        col = wb.db.add_collection({"accession": "T-1", "name": "测试", "description": "", "station": "ST"})
        scan_a = wb.catalog.import_scan(plate_a.read_bytes(), "a.png", 1, col["id"],
                                        {"title": "前段", "origin": "synthetic", "event_date": "1964-10-21", "note": ""})
        scan_b = wb.catalog.import_scan(plate_b.read_bytes(), "b.png", 1, col["id"],
                                        {"title": "后段", "origin": "synthetic", "event_date": "1964-10-21", "note": ""})
        id_a, id_b = scan_a["id"], scan_b["id"]
        wb.edit_settings(id_a, "scale", {"data": scale_payload(la, ra, base, "1964-10-21T00:00:00Z", DURATION_A)})
        wb.edit_settings(id_b, "scale", {"data": scale_payload(lb, rb, base, "1964-10-21T00:00:30Z", DURATION_B)})
        tr_a = wb.compute(id_a, "trace", lane_payload(la, ra, base))
        tr_b = wb.compute(id_b, "trace", lane_payload(lb, rb, base))
        print("trace A readable:", tr_a["payload"]["summary"]["readable_fraction"])
        print("trace B readable:", tr_b["payload"]["summary"]["readable_fraction"], "gaps:", tr_b["payload"]["summary"]["gaps"])

        plan = {"second": id_b, "window": {"start": 32.0, "stop": 48.0}, "tolerance_mm": 1.2,
                "keep_seconds": 1.0, "preference": "clarity", "width": 900, "height": 240,
                "first_trace": tr_a["id"], "second_trace": tr_b["id"]}
        splice_res = wb.compute(id_a, "splice", plan)
        sp = splice_res["payload"]
        print("clock offset:", sp["clock_offset_seconds"], "candidates:", sp["candidate_count"])
        print("chosen junction:", sp["junction"]["station_seconds"], "offset mm:", sp["junction"]["offset_mm"],
              "runs:", sp["junction"]["left_run_seconds"], sp["junction"]["right_run_seconds"])
        print("merged spans:", sp["merged"]["summary"]["first"], "->", sp["merged"]["summary"]["last"],
              "gaps kept:", len(sp["merged"]["gaps"]), "scans:", sp["merged"]["summary"]["scans"])
        assert sp["clock_offset_seconds"] == 30.0
        assert sp["candidate_count"] >= 1
        assert sp["merged"]["summary"]["first"] < 1.0 and sp["merged"]["summary"]["last"] > 69.0

        # 接点回看 probe
        probe = wb.splice_probe(splice_res["id"], {"station_seconds": sp["junction"]["station_seconds"]})
        print("probe:", probe["sources"]["a"]["status"], probe["sources"]["b"]["status"],
              probe["sources"]["b"]["home_seconds"])

        # 偏好切换：steady
        plan2 = {**plan, "preference": "steady"}
        sp2 = wb.compute(id_a, "splice", plan2)["payload"]
        print("steady chosen:", sp2["junction"]["station_seconds"],
              "dir change:", sp2["junction"]["direction_change_deg"])

        # 手选接点
        picked = sp["candidates"][-1]["station_seconds"]
        plan3 = {**plan, "junction_seconds": picked}
        sp3 = wb.compute(id_a, "splice", plan3)["payload"]
        assert abs(sp3["junction"]["station_seconds"] - picked) < 1e-7
        print("manual junction ok:", picked)

        # 跨接点读签：把寻读窗放在接点附近，门槛很低，应当能登记
        reading = {"label": "P", "phase": "P", "quiet": {"start": 2.0, "stop": 8.0},
                   "search": {"start": 30.0, "stop": 46.0}, "threshold": 0.25, "hold": 0.4,
                   "polarity": "either"}
        arr = wb.compute(id_a, "splice-arrival", {**reading, "splice": splice_res["id"]})
        ap = arr["payload"]
        print("splice arrival:", ap["status"], ap.get("reason"))
        if ap["reading"]:
            print("  reading:", ap["reading"]["seconds"], "crosses:", ap["reading"]["crosses_junction"],
                  "verify:", ap["reading"]["verification"]["status"])

        # 单扫普通读签仍可用
        single = wb.compute(id_a, "arrival", {**reading, "trace": tr_a["id"],
                                              "search": {"start": 10.0, "stop": 25.0}})
        print("single-scan arrival:", single["payload"]["status"], single["payload"]["can_enter"])

        # replay
        finding = wb.replay(splice_res["id"])
        print("replay splice valid:", finding["valid"], "diffs:", len(finding["differences"]))
        finding2 = wb.replay(arr["id"])
        print("replay arrival valid:", finding2["valid"], "diffs:", len(finding2["differences"]))

        # 过严容差应报错
        bad = {**plan, "tolerance_mm": 0.0001}
        try:
            wb.compute(id_a, "splice", bad)
            print("ERROR: should have rejected")
        except Exception as exc:
            print("strict tolerance rejected as expected:", str(exc)[:40])

        print("SMOKE OK")


if __name__ == "__main__":
    main()
