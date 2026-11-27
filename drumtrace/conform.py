from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .digitize import luminance, patch_rgb, rgb_arrays, raster_artifact
from .errors import require
from .marks import EXCLUDED, failures_in_region, uncovered_mask
from .scale import PlateScale
from .values import Box, Point, integer, obj, optional_real


def sample_point(image: Image.Image, point: Point, radius: int, marks: list[dict],
                 scale: PlateScale | None = None) -> dict:
    box, rgb, valid = patch_rgb(image, point, radius)
    blocked = uncovered_mask(image, marks)
    unavailable = blocked[box.top:box.bottom, box.left:box.right]
    observed = valid & ~unavailable
    physical = scale.to_physical(point) if scale else None
    center = (int(point.y) - box.top, int(point.x) - box.left)
    point_valid = bool(observed[center])
    enc = {
        "source": point.serial(), "radius": radius, "box": box.serial(),
        "clock": physical, "observed": int(observed.sum()), "pixels": int(observed.size),
        "support": "observed" if point_valid else "no_source",
        "pixel_rgb": rgb[center].tolist() if point_valid else None,
        "paper_condition": failures_in_region(box, marks, blocked),
    }
    if not observed.any():
        return {**enc, "mean_rgb": None, "chroma": None, "luminance_range": None}
    values = rgb[observed].astype(np.float32)
    gray = luminance(rgb)[observed]
    return {
        **enc, "mean_rgb": np.around(values.mean(axis=0), 3).tolist(),
        "chroma": float(round(np.median(np.ptp(values, axis=1)), 3)),
        "luminance_range": np.around(np.quantile(gray, [0.05, 0.5, 0.95]), 6).tolist(),
    }


@dataclass(frozen=True)
class Audit:
    area: Box
    low_clip: float
    high_clip: float
    min_dark: float
    grid_size: int

    @classmethod
    def read(cls, body: Any, width: int, height: int) -> Audit:
        value = obj(body, "扫描质检")
        result = cls(
            Box.read(value.get("area"), width, height, minimum=8),
            optional_real(value.get("low_clip"), "黑饱和阈值", 0.025, 0, 0.4),
            optional_real(value.get("high_clip"), "白饱和阈值", 0.975, 0.6, 1),
            optional_real(value.get("min_dark"), "最低局部明暗差", 0.15, 0, 1),
            integer(value.get("grid_size", 4), "质检分格", 2, 12),
        )
        require(result.area.width >= result.grid_size and result.area.height >= result.grid_size,
                "质检区太小，不能锐分各格")
        return result

    def serial(self) -> dict:
        return {
            "area": self.area.serial(), "low_clip": self.low_clip, "high_clip": self.high_clip,
            "min_dark": self.min_dark, "grid_size": self.grid_size,
        }


def _zone_metrics(gray: np.ndarray, valid: np.ndarray, config: Audit) -> dict:
    good = gray[valid]
    coverage = len(good) / gray.size
    states = []
    if coverage < 0.95:
        states.append("incomplete")
    if not len(good):
        return {
            "observed_fraction": 0, "black_clip": None, "white_clip": None, "spread": None,
            "median": None, "statuses": ["uncovered"],
        }
    clipped_dark = float((good < config.low_clip).mean())
    clipped_light = float((good > config.high_clip).mean())
    q05, q50, q95 = np.quantile(good, [0.05, 0.50, 0.95])
    spread = q95 - q05
    if spread < config.min_dark:
        states.append("flat")
    if clipped_dark > 0.025:
        states.append("dark_clip")
    if clipped_light > 0.15:
        states.append("light_clip")
    return {
        "observed_fraction": round(coverage, 6), "black_clip": round(clipped_dark, 6),
        "white_clip": round(clipped_light, 6), "spread": round(float(spread), 6),
        "median": round(float(q50), 6), "statuses": states or ["ok"],
    }


def audit(image: Image.Image, marks: list[dict], config: Audit) -> dict:
    box = config.area
    raster = image.crop(box.rect())
    rgb, covered = rgb_arrays(raster)
    gray = luminance(rgb)
    missing = uncovered_mask(image, marks)[box.top:box.bottom, box.left:box.right]
    valid = covered & ~missing
    edges_x = np.linspace(0, box.width, config.grid_size + 1, dtype=int)
    edges_y = np.linspace(0, box.height, config.grid_size + 1, dtype=int)
    subregions = []
    for row in range(config.grid_size):
        for column in range(config.grid_size):
            x, x_end = int(edges_x[column]), int(edges_x[column + 1])
            y, y_end = int(edges_y[row]), int(edges_y[row + 1])
            region = Box(box.left + x, box.top + y, box.left + x_end, box.top + y_end)
            metrics = _zone_metrics(gray[y:y_end, x:x_end], valid[y:y_end, x:x_end], config)
            subregions.append({"row": row + 1, "column": column + 1, "region": region.serial(), **metrics})
    histogram = np.histogram(gray[valid], bins=24, range=(0, 1))[0]
    return {
        "config": config.serial(), "cells": subregions, "global": _zone_metrics(gray, valid, config),
        "histogram": histogram.tolist(),
        "watch_cells": sum(cell["statuses"] != ["ok"] for cell in subregions),
        "source_restrictions": [mark["id"] for mark in marks if mark["kind"] in EXCLUDED],
    }


def audit_overlay(image: Image.Image, report: dict) -> Image.Image:
    crop = Box(**report["config"]["area"])
    raster = image.crop(crop.rect()).convert("RGBA")
    overlay = Image.new("RGBA", raster.size)
    brush = ImageDraw.Draw(overlay)
    for cell in report["cells"]:
        box = Box(**cell["region"])
        coordinates = (box.left - crop.left, box.top - crop.top, box.right - crop.left, box.bottom - crop.top)
        if "uncovered" in cell["statuses"] or "incomplete" in cell["statuses"]:
            color = (183, 65, 53, 200)
        elif cell["statuses"] == ["ok"]:
            color = (35, 138, 105, 190)
        else:
            color = (223, 144, 51, 205)
        brush.rectangle(coordinates, fill=(*color[:3], 45), outline=color, width=2)
    return Image.alpha_composite(raster, overlay)


def density_view(image: Image.Image, marks: list[dict], config: Audit) -> Image.Image:
    focus = config.area
    original = image.crop(focus.rect())
    rgb, valid = rgb_arrays(original)
    gray = luminance(rgb)
    faded = 230 * gray[:, :, None] + 10
    mapped = np.repeat(faded, 3, axis=2)
    mapped[gray <= config.low_clip] = [105, 56, 154]
    mapped[gray >= config.high_clip] = [230, 153, 62]
    original_mask = ~uncovered_mask(image, marks)[focus.top:focus.bottom, focus.left:focus.right]
    return raster_artifact(original, mapped, valid & original_mask)
