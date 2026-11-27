from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from .cards import fit_line, font
from .errors import require
from .profile import Wave, continuous_blocks
from .values import Interval, choice, obj, optional_real, truth


@dataclass(frozen=True)
class SignalPlan:
    interval: Interval
    center: str
    threshold: float
    shortest: float
    marks: bool

    @classmethod
    def read(cls, body: Any) -> SignalPlan:
        incoming = obj(body, "振幅复算")
        return cls(
            Interval.read(incoming.get("window"), "振幅窗口"),
            choice(incoming.get("center", "median"), "去趋势方式", ("median", "robust-line", "zero")),
            optional_real(incoming.get("threshold"), "峰突起毫米", 0.20, 0.002, 300),
            optional_real(incoming.get("shortest"), "峰间隔秒", 0.35, 0.005, 300),
            truth(incoming.get("marks"), "画峰值标记", True),
        )

    def serial(self) -> dict:
        return {"window": self.interval.serial(), "center": self.center, "threshold": self.threshold,
                "shortest": self.shortest, "marks": self.marks}


def _detrend(times: np.ndarray, values: np.ndarray, mode: str) -> tuple[np.ndarray, dict]:
    offset = float(np.median(values))
    if mode == "zero":
        return values, {"center_mm": 0, "slope_mm_per_sec": 0}
    d = values - offset
    if mode == "median" or values.size < 6 or times[-1] <= times[0]:
        return d, {"center_mm": offset, "slope_mm_per_sec": 0}
    t = times - times[0]
    initial = [offset, 0]
    spread = max(0.02, 1.48 * float(np.median(abs(d))))
    result = least_squares(lambda x: x[0] + x[1] * t - values, initial, loss="soft_l1", f_scale=spread)
    p = result.x
    return values - (p[0] + p[1] * t), {"center_mm": float(p[0]), "slope_mm_per_sec": float(p[1])}


def _energy(values: np.ndarray, times: np.ndarray) -> tuple[float, float]:
    x = values * values
    if len(x) < 2:
        return 0, 0
    area = float(np.dot(np.diff(times), (x[:-1] + x[1:]) / 2))
    return area, float(times[-1] - times[0])


def _peaks(rows: list[dict], values: np.ndarray, plan: SignalPlan, step: float) -> list[dict]:
    if len(rows) < 3:
        return []
    width = max(1, round(plan.shortest / step))
    output = []
    for number, name in ((1, "up"), (-1, "down")):
        items, props = find_peaks(values * number, distance=width, prominence=plan.threshold)
        for i, pos in enumerate(items):
            sample = rows[pos]
            output.append({
                "seconds": sample["seconds"], "raw": sample["pixel"], "mm": sample["mm"],
                "polarity": name, "offset_mm": float(values[pos]), "prominence_mm": float(props["prominences"][i]),
            })
    return sorted(output, key=lambda row: row["seconds"])


def _interval_summary(blocks: list[dict], peaks: list[dict]) -> dict:
    total = sum(item["duration"] for item in blocks)
    energy = sum(item["integral_mm2s"] for item in blocks)
    values = [v for item in blocks for v in item["values"]]
    same_periods = []
    for block in blocks:
        seconds = [p["seconds"] for p in peaks
                   if p["polarity"] == "up" and block["start"] <= p["seconds"] <= block["stop"]]
        same_periods.extend(b - a for a, b in zip(seconds, seconds[1:]))
    return {
        "observed_seconds": round(total, 7), "observed_blocks": len(blocks), "peaks": len(peaks),
        "rms_mm": round(sqrt(energy / total), 6) if total else None,
        "energy_mm2s": round(energy, 6),
        "peak_to_peak_mm": round(max(values) - min(values), 6) if values else None,
        "positive_cycle_seconds": round(float(np.median(same_periods)), 6) if same_periods else None,
    }


def _decimate(vectors: list[dict], cap: int = 400) -> list[list[dict]]:
    selected = []
    for row in vectors:
        current = row["times"]
        values = row["values"]
        block = []
        for group in np.array_split(np.arange(len(current)), min(cap, len(current))):
            where = [group[values[group].argmin()], group[values[group].argmax()]]
            for i in sorted(set(where)):
                block.append({"seconds": float(current[i]), "mm": round(float(values[i]), 6)})
        selected.append(block)
    return selected


def _plot(narrative: dict, segments: list[list[dict]], plan: SignalPlan) -> Image.Image:
    w, h = 1024, 330
    rect = (87, 68, w - 34, h - 55)
    canvas = Image.new("RGB", (w, h), "#f9f3e7")
    draw = ImageDraw.Draw(canvas)
    ink = "#204c43"
    draw.text((28, 23), "Amplitude review", font=font(24, True), fill=ink)
    top = max([abs(row["mm"]) for segment in segments for row in segment] + [0.25])
    left, upper, right, lower = rect

    def xy(t: float, amplitude: float) -> tuple[float, float]:
        x = left + (t - plan.interval.start) / plan.interval.length * (right - left)
        y = (upper + lower) / 2 - amplitude / top * ((lower - upper) / 2) * 0.95
        return x, y

    for i in range(6):
        t = plan.interval.start + plan.interval.length * i / 5
        x, _ = xy(t, 0)
        draw.line((x, upper, x, lower), fill="#d6ceba", width=1)
        draw.text((x - 10, lower + 8), f"{t:.3g}", fill="#576459", font=font(13))
    for ratio in (-1, -0.5, 0, 0.5, 1):
        a = ratio * top
        _, y = xy(plan.interval.start, a)
        draw.line((left, y, right, y), fill="#d6ceba", width=1 if ratio else 2)
        draw.text((18, y - 6), f"{a:.3g} mm", fill="#576459", font=font(13))
    for values in segments:
        if len(values) >= 2:
            draw.line([xy(row["seconds"], row["mm"]) for row in values], fill=ink, width=2)
    if plan.marks:
        for row in narrative["peaks"]:
            x, y = xy(row["seconds"], row["offset_mm"])
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#b77d32")
    stats = narrative["summary"]
    descriptor = f"OBSERVED {stats['observed_seconds']:.4g} S    PEAKS {stats['peaks']}"
    description, face = fit_line(draw, descriptor, "#576459", 13, w - 95)
    draw.text((left, h - 21), description, font=face, fill="#576459")
    return canvas


def process(payload: dict, plan: SignalPlan) -> tuple[dict, Image.Image]:
    wave = Wave.from_trace(payload)
    available = wave.within(plan.interval)
    require(bool(available), "这段秒窗与描迹没有交集")
    segments = continuous_blocks(available, wave.step_hint)
    rows = []
    all_peaks = []
    for part in segments:
        if len(part) < 2:
            continue
        times = np.array([row["seconds"] for row in part], dtype=float)
        stored = np.array([row["mm"] for row in part], dtype=float)
        values, trend = _detrend(times, stored, plan.center)
        integral, span = _energy(values, times)
        peaks = _peaks(part, values, plan, wave.step_hint)
        rows.append({"start": float(times[0]), "stop": float(times[-1]), "times": times, "values": values,
                     "duration": span, "integral_mm2s": integral, "trend": trend, "peaks": len(peaks)})
        all_peaks.extend(peaks)
    summary = _interval_summary(rows, all_peaks)
    display = _decimate(rows)
    result = {
        "settings": plan.serial(), "summary": summary, "peaks": all_peaks, "series": display,
        "segments": [{key: value for key, value in item.items() if key not in ("times", "values")} for item in rows],
    }
    return result, _plot(result, display, plan)
