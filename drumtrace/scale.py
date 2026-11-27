from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import timedelta
from math import atan2, degrees, hypot
from typing import Any

import numpy as np

from .errors import ArchiveError, require
from .values import Point, obj, real, sequence, timestamp

MIN_AXIS_PIXELS = 8
MIN_RAY_SINE = 0.18


@dataclass(frozen=True)
class Tick:
    point: Point
    seconds: float

    @classmethod
    def read(cls, incoming: Any, width: int, height: int, label: str) -> Tick:
        value = obj(incoming, label)
        return cls(Point.read(value, label).bounded(width, height, label),
                   real(value.get("seconds"), f"{label}累计秒", -86400, 172800))

    def serial(self) -> dict:
        return {**self.point.serial(), "seconds": self.seconds}


@dataclass(frozen=True)
class Bracket:
    lo: int
    hi: int
    extrapolated: bool


def bracket(ordered: list[float], query: float) -> Bracket:
    cut = bisect_right(ordered, query)
    end = min(max(cut, 1), len(ordered) - 1)
    return Bracket(end - 1, end, query < ordered[0] or query > ordered[-1])


def lerp(a: float, b: float, ratio: float) -> float:
    return a + (b - a) * ratio


@dataclass(frozen=True)
class PlateScale:
    zero: Point
    timing: Point
    amplitude: Point
    seconds_extent: float
    mm_extent: float
    start: str | None
    marks: tuple[Tick, ...]

    @classmethod
    def read(cls, incoming: Any, width: int, height: int) -> PlateScale:
        value = obj(incoming, "标尺")
        zero = Point.read(value.get("zero"), "起点").bounded(width, height, "起点")
        timing = Point.read(value.get("timing"), "走时点").bounded(width, height, "走时点")
        amplitude = Point.read(value.get("amplitude"), "振幅点").bounded(width, height, "振幅点")
        seconds_extent = real(value.get("seconds_extent"), "走时跨度", 0.001, 86400)
        mm_extent = real(value.get("mm_extent"), "振幅标尺", 0.05, 300)
        origin = value.get("start")
        start = timestamp(origin, "首点时刻").isoformat().replace("+00:00", "Z") if origin else None
        raw_marks = value.get("marks", [])
        marks = tuple(Tick.read(row, width, height, f"秒标 {i+1}")
                      for i, row in enumerate(sequence(raw_marks, "秒标", maximum=32)))
        result = cls(zero, timing, amplitude, seconds_extent, mm_extent, start, marks)
        result.validate()
        return result

    @property
    def matrix(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return (
            (self.timing.x - self.zero.x, self.amplitude.x - self.zero.x),
            (self.timing.y - self.zero.y, self.amplitude.y - self.zero.y),
        )

    @property
    def determinant(self) -> float:
        ((a, b), (c, d)) = self.matrix
        return a * d - b * c

    def validate(self):
        ((a, b), (c, d)) = self.matrix
        t, h = hypot(a, c), hypot(b, d)
        require(min(t, h) >= MIN_AXIS_PIXELS, "两个标尺方向都需至少 8 个原图像素")
        require(abs(self.determinant) / (t * h) >= MIN_RAY_SINE, "两根标尺太接近平行，不能独立量时与振幅")
        anchors = self.anchors()
        for left, right in zip(anchors, anchors[1:]):
            require((right[0] - left[0]) * t >= 0.5, "有秒标重叠在同一走时位置")
            require(right[1] > left[1], "秒标累计秒须沿纸带走向严格递增")

    def projection(self, x: Any, y: Any) -> tuple[Any, Any]:
        ((a, b), (c, d)) = self.matrix
        det = self.determinant
        dx, dy = x - self.zero.x, y - self.zero.y
        return (d * dx - b * dy) / det, (a * dy - c * dx) / det

    def anchors(self) -> list[tuple[float, float]]:
        rows = [(0.0, 0.0), (1.0, self.seconds_extent)]
        rows.extend((float(self.projection(t.point.x, t.point.y)[0]), t.seconds) for t in self.marks)
        return sorted(rows)

    def seconds_at(self, fraction: float) -> tuple[float, bool]:
        points = self.anchors()
        bound = bracket([row[0] for row in points], fraction)
        left, right = points[bound.lo], points[bound.hi]
        seconds = lerp(left[1], right[1], (fraction - left[0]) / (right[0] - left[0]))
        return seconds, bound.extrapolated

    def fraction_at(self, seconds: float) -> tuple[float, bool]:
        points = self.anchors()
        bound = bracket([row[1] for row in points], seconds)
        left, right = points[bound.lo], points[bound.hi]
        fraction = lerp(left[0], right[0], (seconds - left[1]) / (right[1] - left[1]))
        return fraction, bound.extrapolated

    def to_physical(self, point: Point) -> dict:
        fraction, vertical = self.projection(point.x, point.y)
        seconds, extended = self.seconds_at(fraction)
        return {
            "seconds": round(seconds, 6),
            "mm": round(vertical * self.mm_extent, 6),
            "clock": self.timestamp_at(seconds),
            "extent": "extrapolated" if extended else "anchor_interval",
        }

    def to_pixel(self, seconds: float, mm: float) -> tuple[Point, bool]:
        fraction, extended = self.fraction_at(seconds)
        y_fraction = mm / self.mm_extent
        ((a, b), (c, d)) = self.matrix
        return Point(self.zero.x + a * fraction + b * y_fraction,
                     self.zero.y + c * fraction + d * y_fraction), extended

    def timestamp_at(self, seconds: float) -> str | None:
        if not self.start:
            return None
        zero = timestamp(self.start, "首点时刻")
        try:
            return (zero + timedelta(seconds=seconds)).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        except OverflowError as exc:
            raise ArchiveError("点位换算超出日历范围") from exc

    def physical_axes(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u, v = self.projection(x, y)
        points = self.anchors()
        su = np.array([row[0] for row in points])
        sv = np.array([row[1] for row in points])
        seconds = np.interp(u, su, sv)
        left, right = u < su[0], u > su[-1]
        seconds[left] = sv[0] + (u[left] - su[0]) * ((sv[1] - sv[0]) / (su[1] - su[0]))
        seconds[right] = sv[-1] + (u[right] - su[-1]) * ((sv[-1] - sv[-2]) / (su[-1] - su[-2]))
        return seconds, v * self.mm_extent, left | right

    def summary(self) -> dict:
        ((a, b), (c, d)) = self.matrix
        pairs = []
        for lower, upper in zip(self.anchors(), self.anchors()[1:]):
            seconds_per_px = (upper[1] - lower[1]) / (hypot(a, c) * (upper[0] - lower[0]))
            pairs.append({
                "from_seconds": lower[1], "to_seconds": upper[1],
                "seconds_per_px": round(seconds_per_px, 9),
            })
        return {
            "bearing": round(degrees(atan2(c, a)), 4),
            "raw_x_direction": "right" if a >= 0 else "left",
            "amplitude_mm_per_px": round(self.mm_extent / hypot(b, d), 7),
            "time_segments": pairs,
            "determinant": self.determinant,
        }

    def serial(self) -> dict:
        return {
            "zero": self.zero.serial(), "timing": self.timing.serial(), "amplitude": self.amplitude.serial(),
            "seconds_extent": self.seconds_extent, "mm_extent": self.mm_extent, "start": self.start,
            "marks": [mark.serial() for mark in self.marks],
        }

    @classmethod
    def suggest(cls, width: int, height: int, dpi: float | None) -> PlateScale:
        margin = max(1, width // 25)
        baseline = min(height - 2, max(9, height // 2))
        zero = Point(margin, baseline)
        timing = Point(width - margin - 1, baseline)
        amplitude = Point(margin, max(0, baseline - max(8, height // 6)))
        imputed_mm = max(0.1, (zero.y - amplitude.y) * 25.4 / dpi) if dpi else 2.0
        return cls(zero, timing, amplitude, 60.0, imputed_mm, None, ())


def read_probe(body: Any, scale: PlateScale, width: int, height: int) -> dict:
    value = obj(body, "标尺点读")
    if value.get("coordinate") == "physical":
        seconds = real(value.get("seconds"), "累计秒", -86400, 172800)
        mm = real(value.get("mm"), "振幅毫米", -1000, 1000)
        point, extended = scale.to_pixel(seconds, mm)
        return {
            "pixel": point.serial(), "seconds": seconds, "mm": mm,
            "covered": 0 <= point.x < width and 0 <= point.y < height,
            "clock": scale.timestamp_at(seconds),
            "extent": "extrapolated" if extended else "anchor_interval",
        }
    point = Point.read(value).bounded(width, height)
    return {"pixel": point.serial(), "covered": True, **scale.to_physical(point)}
