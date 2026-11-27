"""负例：门槛跨越与持续末点分在接点两侧，且没有一张原扫能单独证实时，拒绝登记。"""
from __future__ import annotations
import sys
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/opt/pointwise-env/site-packages")

from drumtrace import splice
from drumtrace.arrival import Reading
from drumtrace.values import Interval


class FakeScale:
    def timestamp_at(self, s):
        return None


def rows(prefix, start, stop, step, shift, reliable_after=None, unreliable_after=None):
    out = []
    t = start
    while t <= stop + 1e-9:
        reliable = True
        if reliable_after is not None and t < reliable_after:
            reliable = False
        if unreliable_after is not None and t >= unreliable_after:
            reliable = False
        mm = 0.0 if t < 35.8 else 1.5
        out.append({"seconds": round(t - shift, 7), "mm": mm,
                    "pixel": {"x": round(t * 10, 3), "y": 100}, "confidence": 0.9,
                    "competitor": 0.05, "covered": True, "reliable": reliable,
                    "state": "observed" if reliable else "no_source"})
        t += step
    return out


def main():
    step = 0.12
    # A 可靠到 36.45（含跨越点与接点，但不到持续末点）；B 从接点后第一个样点才可靠（只有末点一侧）
    trace_a_rows = rows("a", 0.0, 37.0, step, 0.0, unreliable_after=36.45)
    trace_b_rows = rows("b", 30.0, 70.0, step, 30.0, reliable_after=36.2)
    traces = {
        "scanA": {"payload": {"samples": trace_a_rows}, "_shift": 0.0, "_title": "前段"},
        "scanB": {"payload": {"samples": trace_b_rows}, "_shift": 30.0, "_title": "后段"},
    }
    # 构造 merged：接点 36.2，前段取 A、后段取 B，缺口保留
    aligned_a = splice.align_trace.__wrapped__ if hasattr(splice.align_trace, "__wrapped__") else None
    # 直接手工拼 merged 样点（台站秒）
    merged_rows = []
    for r in trace_a_rows:
        station = r["seconds"]
        if station <= 36.2:
            merged_rows.append({**r, "seconds": round(station, 7), "scan": "scanA",
                                "scan_title": "前段", "home_seconds": r["seconds"]})
    for r in trace_b_rows:
        station = r["seconds"] + 30.0
        if station > 36.2 and station <= 70.0:
            merged_rows.append({**r, "seconds": round(station, 7), "scan": "scanB",
                                "scan_title": "后段", "home_seconds": r["seconds"]})
    merged_rows.sort(key=lambda r: r["seconds"])
    merged = {"samples": merged_rows,
              "summary": {"junction_seconds": 36.2, "first": 0.0, "last": 70.0,
                          "readable": sum(r["reliable"] for r in merged_rows),
                          "gaps": [], "columns": len(merged_rows), "readable_fraction": 0.9,
                          "peak_to_peak_mm": 1.5, "scans": ["scanA", "scanB"]}}
    reading = Reading(station_phase="P", quiet=Interval(2.0, 10.0), search=Interval(33.0, 44.0),
                      threshold=0.6, hold=1.5, polarity="up", label="P")
    scales = {"scanA": FakeScale(), "scanB": FakeScale()}
    out = splice.pick_splice(merged, traces, scales, reading, FakeScale())
    print("status:", out["status"], "can_enter:", out["can_enter"])
    print("reason:", out["reason"])
    if out["reading"]:
        print("crosses:", out["reading"]["crosses_junction"],
              "verify:", out["reading"]["verification"]["status"])
    assert out["can_enter"] is False
    assert out["status"] == "recheck"
    assert out["reading"]["crosses_junction"] is True
    assert out["reading"]["verification"]["status"] == "split_across_junction"
    print("NEGATIVE OK")


if __name__ == "__main__":
    main()
