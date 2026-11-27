from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .errors import require
from .grid import Grid, prepare
from .marks import uncovered_mask
from .scale import PlateScale
from .values import Box, Point, integer, obj, optional_real


@dataclass(frozen=True)
class TickRequest:
    window: Box
    polarity: str
    period: float
    sensitivity: float
    minimum_distance: int

    @classmethod
    def read(cls, value: Any, width: int, height: int) -> TickRequest:
        row = obj(value, "秒齿巡检")
        polarity = row.get("polarity", "dark")
        require(polarity in ("dark", "light"), "秒齿可检查深齿或亮缝")
        return cls(
            Box.read(row.get("window"), width, height, name="秒齿带", minimum=5), polarity,
            optional_real(row.get("period"), "标准齿距秒", 1.0, 0.005, 3600),
            optional_real(row.get("sensitivity"), "明显度", 0.075, 0.005, 0.95),
            integer(row.get("minimum_distance", 8), "最小齿距像素", 2, 500),
        )

    def serial(self) -> dict:
        return {
            "window": self.window.serial(), "polarity": self.polarity, "period": self.period,
            "sensitivity": self.sensitivity, "minimum_distance": self.minimum_distance,
        }


def _weighted_smooth(values: np.ndarray, usable: np.ndarray, sigma: float) -> np.ndarray:
    filtered = gaussian_filter1d(np.where(usable, values, 0), sigma=sigma, mode="nearest")
    weights = gaussian_filter1d(usable.astype(float), sigma=sigma, mode="nearest")
    return np.divide(filtered, weights, out=np.zeros_like(filtered), where=weights > 0.1)


def _sharpness(ink: np.ndarray, covered: np.ndarray, config: TickRequest) -> tuple[np.ndarray, np.ndarray]:
    enough = covered.sum(axis=0) >= max(2, covered.shape[0] * 0.55)
    sample = np.where(covered, ink, 0)
    raw = sample.sum(axis=0) / np.maximum(1, covered.sum(axis=0))
    radius = max(0.9, min(5, config.minimum_distance / 9))
    fine = _weighted_smooth(raw, enough, radius)
    coarse = _weighted_smooth(raw, enough, max(4, config.minimum_distance / 3))
    values = fine - coarse if config.polarity == "dark" else coarse - fine
    return np.where(enough, values, 0), enough


def _mark_row(ink: np.ndarray, covered: np.ndarray, column: int, config: TickRequest) -> float:
    fringe = slice(max(0, column - 1), min(ink.shape[1], column + 2))
    useful = covered[:, fringe]
    values = ink[:, fringe].mean(axis=1)
    if config.polarity == "light":
        values = 1.0 - values
    votes = np.maximum(0, values) * useful.any(axis=1)
    weights = np.sum(votes)
    return float(np.dot(votes, np.arange(ink.shape[0])) / weights) if weights else (ink.shape[0] - 1) / 2


def _timing_rows(peaks, window: Box, expected: float) -> list[dict]:
    spacing = [b["seconds"] - a["seconds"] for a, b in zip(peaks, peaks[1:])]
    typical = median(spacing) if spacing else expected
    result = []
    for previous, current in zip(peaks, peaks[1:]):
        elapsed = current["seconds"] - previous["seconds"]
        span = max(1, int(round(elapsed / expected)))
        estimate = elapsed - span * expected
        state = "ok"
        if previous["extent"] != "anchor_interval" or current["extent"] != "anchor_interval":
            state = "outside_marks"
        elif abs(estimate) > expected * 0.18:
            state = "uneven"
        elif span > 1:
            state = "possible_gap"
        result.append({
            "from": previous["pixel"], "to": current["pixel"], "seconds": round(elapsed, 6),
            "period_delta_seconds": round(estimate, 6), "tick_count": span, "state": state,
            "diff_from_median_seconds": round(elapsed - typical, 6),
        })
    return result


def inspect(image: Image.Image, config: TickRequest, grid: Grid, scale: PlateScale,
            annotations: list[dict]) -> dict:
    box = config.window
    require(box.area <= 900_000, "秒齿带最多检查 90 万原像素")
    view = prepare(image.crop(box.rect()), grid)
    blocked = uncovered_mask(image, annotations)[box.top:box.bottom, box.left:box.right]
    coverage = view.covered & ~blocked
    values, enough = _sharpness(view.ink, coverage, config)
    peaks, props = find_peaks(values, prominence=config.sensitivity, distance=config.minimum_distance)
    records = []
    for i, column in enumerate(peaks):
        if not enough[column]:
            continue
        y = _mark_row(view.ink, coverage, int(column), config)
        src = Point(float(box.left + column), box.top + y)
        records.append({
            "pixel": src.serial(), "prominence": round(float(props["prominences"][i]), 6),
            **scale.to_physical(src),
        })
    records.sort(key=lambda row: row["seconds"])
    spacing = _timing_rows(records, box, config.period)
    return {
        "settings": config.serial(), "ticks": records, "spacing": spacing,
        "summary": {
            "ticks": len(records), "possible_gaps": sum(row["state"] == "possible_gap" for row in spacing),
            "skewed_pairs": sum(row["state"] == "uneven" for row in spacing),
            "median_spacing": round(median(row["seconds"] for row in spacing), 6) if spacing else None,
            "source_columns": int(enough.sum()),
        },
    }


def overlay(image: Image.Image, result: dict) -> Image.Image:
    box = Box(**result["settings"]["window"])
    raster = image.crop(box.rect()).convert("RGBA")
    paint = Image.new("RGBA", raster.size)
    brush = ImageDraw.Draw(paint)
    for row in result["ticks"]:
        x = row["pixel"]["x"] - box.left
        y = row["pixel"]["y"] - box.top
        brush.line((x, 0, x, raster.height), width=1, fill=(14, 146, 140, 195))
        brush.ellipse((x - 3, y - 3, x + 3, y + 3), width=2, outline=(242, 160, 57, 255))
    return Image.alpha_composite(raster, paint)
