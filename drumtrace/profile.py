from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import sqrt
from statistics import median
from typing import Any

import numpy as np

from .errors import require
from .values import Interval, optional_real, obj


@dataclass(frozen=True)
class Wave:
    rows: list[dict]
    times: list[float]
    step_hint: float

    @classmethod
    def from_trace(cls, payload: dict) -> Wave:
        rows = payload["samples"]
        require(len(rows) >= 2, "描迹需要两个时间样点")
        times = [row["seconds"] for row in rows]
        steps = [b - a for a, b in zip(times, times[1:]) if b > a]
        require(bool(steps), "描迹未覆盖走时时间")
        return cls(rows, times, median(steps))

    @property
    def range(self) -> Interval:
        return Interval(self.times[0], self.times[-1])

    def within(self, interval: Interval) -> list[dict]:
        a = bisect_left(self.times, interval.start - 1e-7)
        b = bisect_right(self.times, interval.stop + 1e-7)
        return self.rows[a:b]

    def sample(self, query: float, *, max_gap: float | None = None) -> dict | None:
        index = bisect_left(self.times, query)
        if index < len(self.times) and abs(self.times[index] - query) <= 1e-7:
            row = self.rows[index]
            return row if row["reliable"] else None
        if index == 0 or index == len(self.times):
            return None
        a, b = self.rows[index - 1], self.rows[index]
        gap = b["seconds"] - a["seconds"]
        if not a["reliable"] or not b["reliable"] or gap <= 0 or gap > (max_gap or 2.5 * self.step_hint):
            return None
        fraction = (query - a["seconds"]) / gap
        return {
            "seconds": query, "mm": a["mm"] + fraction * (b["mm"] - a["mm"]), "reliable": True,
            "confidence": min(a["confidence"], b["confidence"]),
            "pixel": {axis: a["pixel"][axis] + fraction * (b["pixel"][axis] - a["pixel"][axis])
                      for axis in ("x", "y")},
        }


def continuous_blocks(rows: list[dict], step: float) -> list[list[dict]]:
    blocks = []
    segment = []
    for row in rows:
        fits = not segment or 1e-8 < row["seconds"] - segment[-1]["seconds"] <= 2.5 * step
        if row["reliable"] and fits:
            segment.append(row)
            continue
        if segment:
            blocks.append(segment)
            segment = []
        if row["reliable"]:
            segment = [row]
    if segment:
        blocks.append(segment)
    return blocks


def _window_stats(rows: list[dict], window: Interval, step: float) -> dict:
    good = [row for row in rows if row["reliable"]]
    values = [row["mm"] for row in good]
    blocks = continuous_blocks(rows, step)
    result = {
        "window": window.serial(), "samples": len(rows), "observed": len(good),
        "observed_fraction": round(len(good) / len(rows), 6) if rows else 0,
        "continuous_runs": len(blocks),
        "observed_seconds": round(sum(block[-1]["seconds"] - block[0]["seconds"] for block in blocks), 6),
        "first_pixel": good[0]["pixel"] if good else None, "last_pixel": good[-1]["pixel"] if good else None,
    }
    if not values:
        return {**result, "minimum_mm": None, "maximum_mm": None, "mean_mm": None,
                "peak_to_peak_mm": None, "rms_mm": None, "center_mm": None}
    return {
        **result, "minimum_mm": min(values), "maximum_mm": max(values),
        "mean_mm": round(sum(values) / len(values), 6),
        "peak_to_peak_mm": round(max(values) - min(values), 6),
        "rms_mm": round(sqrt(sum(x * x for x in values) / len(values)), 6),
        "center_mm": round(median(values), 6),
    }


def measurements(body: Any, trace: dict) -> dict:
    incoming = obj(body, "纸带量读")
    wave = Wave.from_trace(trace)
    region = Interval.read(incoming.get("window"), "量读秒窗")
    rows = wave.within(region)
    quantile = optional_real(incoming.get("quantile"), "振幅百分位", 0.95, 0.5, 1)
    stats = _window_stats(rows, region, wave.step_hint)
    good = [row["mm"] for row in rows if row["reliable"]]
    absolute = np.abs(np.asarray(good) - stats["center_mm"]) if good else None
    return {
        **stats, "absolute_quantile": quantile,
        "quantile_mm": round(float(np.quantile(absolute, quantile)), 6) if absolute is not None else None,
    }


def envelope(trace: dict, interval: Interval, buckets: int) -> dict:
    wave = Wave.from_trace(trace)
    res = []
    for i in range(buckets):
        start = interval.start + interval.length * i / buckets
        upper = interval.start + interval.length * (i + 1) / buckets
        a = bisect_left(wave.times, start)
        b = bisect_left(wave.times, upper) if i < buckets - 1 else bisect_right(wave.times, upper)
        rows = wave.rows[a:b]
        observed = [row["mm"] for row in rows if row["reliable"]]
        res.append({
            "seconds": (start + upper) / 2, "min": min(observed) if observed else None,
            "max": max(observed) if observed else None, "expected": len(rows), "observed": len(observed),
        })
    return {"series": res, "window": interval.serial(), "buckets": buckets, "source_step": wave.step_hint}
