from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks

from .compare import Plane, physical_grid
from .digitize import raster_artifact, rgb_arrays
from .errors import require
from .grid import Grid, prepare
from .marks import uncovered_mask
from .scale import PlateScale
from .values import Box, Interval, integer, obj, optional_real, truth


@dataclass(frozen=True)
class Bands:
    area: Box
    spacing: int
    spread: int
    floor: float
    keep_outer: bool

    @classmethod
    def read(cls, body: Any, width: int, height: int) -> Bands:
        value = obj(body, "鼓纸纸道导览")
        area = Box.read(value.get("area"), width, height, minimum=12)
        require(area.area <= 1_200_000, "纸道导览最多检查 120 万原像素")
        return cls(
            area, integer(value.get("spacing", 24), "最少道间隔", 4, 500),
            integer(value.get("spread", 13), "参考道的半高", 2, 250),
            optional_real(value.get("floor"), "最小强度", 0.06, 0.004, 0.8),
            truth(value.get("keep_outer"), "纳入首尾亮线", False),
        )

    def serial(self) -> dict:
        return {"area": self.area.serial(), "spacing": self.spacing, "spread": self.spread,
                "floor": self.floor, "keep_outer": self.keep_outer}


def _band_density(ink: np.ndarray, valid: np.ndarray, spacing: int) -> tuple[np.ndarray, np.ndarray]:
    counts = valid.sum(axis=1)
    coverage = counts / valid.shape[1]
    row_vote = np.clip(ink - 0.2, 0, 1).sum(axis=1) / np.maximum(1, counts)
    values = np.where(coverage >= 0.45, row_vote, 0)
    small = gaussian_filter1d(values, sigma=max(1, min(6, spacing / 7)))
    backdrop = gaussian_filter1d(values, sigma=max(5, spacing / 2))
    return np.clip(small - backdrop * 0.65, 0, None), coverage


def band_report(image: Image.Image, settings: Bands, grid: Grid,
                annotations: list[dict]) -> tuple[dict, Image.Image]:
    area = settings.area
    crop = image.crop(area.rect())
    ink = prepare(crop, grid)
    unavailable = uncovered_mask(image, annotations)[area.top:area.bottom, area.left:area.right]
    density, coverage = _band_density(ink.ink, ink.covered & ~unavailable, settings.spacing)
    work = np.pad(density, 1) if settings.keep_outer else density
    peaks, info = find_peaks(work, distance=settings.spacing, prominence=settings.floor)
    if settings.keep_outer:
        peaks -= 1
    chosen = []
    for i, y in enumerate(peaks):
        top, bottom = max(0, y - settings.spread), min(area.height, y + settings.spread + 1)
        usable = coverage[top:bottom].mean()
        if coverage[y] < 0.45:
            continue
        span = Box(area.left, area.top + int(top), area.right, area.top + int(bottom))
        chosen.append({
            "region": span.serial(), "center_y": int(area.top + y),
            "prominence": round(float(info["prominences"][i]), 6),
            "observed_fraction": round(float(usable), 6),
        })
    overlay = crop.convert("RGBA")
    layer = Image.new("RGBA", overlay.size)
    draw = ImageDraw.Draw(layer)
    for row in chosen:
        span = Box(**row["region"])
        rect = (0, span.top - area.top, area.width - 1, span.bottom - area.top - 1)
        draw.rectangle(rect, fill=(29, 118, 103, 68), outline=(29, 145, 120, 228), width=2)
        y = row["center_y"] - area.top
        draw.line((0, y, area.width - 1, y), fill=(181, 114, 50, 180), width=1)
    return {
        "settings": settings.serial(), "bands": chosen,
        "summary": {"bands": len(chosen), "analyzed_rows": area.height,
                    "uncertain_rows": int((coverage < 0.45).sum())},
    }, Image.alpha_composite(overlay, layer)


@dataclass(frozen=True)
class Rectify:
    time: Interval
    amplitude: Interval
    pixels_per_second: float
    pixels_per_mm: float

    @classmethod
    def read(cls, body: Any) -> Rectify:
        value = obj(body, "校正纸道")
        seconds = Interval.read(value.get("time"), "校正走时")
        mm = Interval.read(value.get("amplitude"), "校正振幅")
        result = cls(
            seconds, mm,
            optional_real(value.get("pixels_per_second"), "每秒输出像素", 16, 0.25, 3000),
            optional_real(value.get("pixels_per_mm"), "每毫米输出像素", 20, 0.25, 1000),
        )
        w, h = result.shape()
        require(w <= 3600 and h <= 2200 and w * h <= 2_100_000,
                "校正图需在 3600×2200 和 210 万像素内", width=w, height=h)
        return result

    def shape(self) -> tuple[int, int]:
        return max(2, ceil(self.time.length * self.pixels_per_second)), max(2, ceil(self.amplitude.length * self.pixels_per_mm))

    def serial(self) -> dict:
        return {"time": self.time.serial(), "amplitude": self.amplitude.serial(),
                "pixels_per_second": self.pixels_per_second, "pixels_per_mm": self.pixels_per_mm}


def rectify(scan: Image.Image, config: Rectify, scale: PlateScale,
            annotations: list[dict]) -> tuple[dict, Image.Image]:
    width, height = config.shape()
    seconds = np.linspace(config.time.start, config.time.stop, width)
    amplitude = np.linspace(config.amplitude.stop, config.amplitude.start, height)
    x, y, in_cal = physical_grid(scale, seconds, amplitude)
    source, covered = rgb_arrays(scan)
    eligible = covered & ~uncovered_mask(scan, annotations)
    source_coordinates = np.stack([y, x])
    observed = map_coordinates(eligible.astype(np.float32), source_coordinates,
                              order=1, prefilter=False, mode="constant", cval=0) >= 0.9999
    observed &= in_cal[None, :]
    resampled = np.stack([map_coordinates(source[:, :, ch], source_coordinates, order=1, prefilter=False,
                                          mode="constant", cval=0) for ch in range(3)], axis=-1)
    picture = raster_artifact(scan, resampled, observed)
    probe = []
    for value in (0, width // 2, width - 1):
        for row in (0, height - 1):
            probe.append({
                "output": {"x": value, "y": row}, "original": {"x": float(x[row, value]), "y": float(y[row, value])},
                "seconds": float(seconds[value]), "mm": float(amplitude[row]), "observed": bool(observed[row, value]),
            })
    return {
        "settings": config.serial(), "probes": probe,
        "summary": {
            "observed_fraction": round(float(observed.mean()), 7), "image_width": width, "image_height": height,
            "actual_seconds_per_column": config.time.length / (width - 1),
            "actual_mm_per_row": config.amplitude.length / (height - 1), "unusable_columns": int((~observed.any(axis=0)).sum()),
        },
    }, picture
